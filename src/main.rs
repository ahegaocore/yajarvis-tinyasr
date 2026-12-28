//! Плагин «TinyASR» для YaJarvis: локальное распознавание речи
//! на самой колонке (библиотека dkaraush/tinyasr, INT4-модель en/ru/uk).
//!
//! Модель НЕ лежит в ZIP и НЕ пишется на диск колонки: при первом
//! запуске качается gzip с GitHub Pages автора,
//! потоково распаковывается в /tmp (tmpfs, RAM), проверяется по размеру
//! и sha256, грузится в процесс — и файл из /tmp сразу удаляется.
//! Остаётся только загруженная модель в RAM процесса. После перезапуска
//! плагина/колонки модель качается заново. Повтор скачивания после
//! ошибки — не чаще раза в 10 минут, одна строка в лог, без спама:
//! пока модели нет, stt.transcribe отдаёт пустой текст.
//!
//! Ядро шлёт готовый WAV 16 кГц одним RPC stt.transcribe (таймаут 45 с),
//! ответ {text}. Распознавание — Transcription (full-context pass).

use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MODEL_URL: &str = "https://dkaraush.github.io/tinyasr/models/en-ru-uk.tzf.gz";
const VAD_URL: &str = "https://dkaraush.github.io/tinyasr/models/silero_vad.onnx.gz";
// Распакованные файлы (проверено 2026-12-28 по официальному источнику).
const MODEL_SIZE: u64 = 38_257_705;
const MODEL_SHA256: &str = "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69";
const VAD_SIZE: u64 = 2_204_103;
const VAD_SHA256: &str = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31";
const RETRY_AFTER: Duration = Duration::from_secs(600);

#[derive(Clone)]
struct Settings {
    lang: String,
    beam: usize,
    threads: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { lang: "ru".into(), beam: 2, threads: 4 }
    }
}

impl Settings {
    fn from_map(m: &Map<String, Value>) -> Self {
        let get = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
        let lang = get("language");
        let beam = get("beam");
        let threads = get("threads");
        Settings {
            lang: if lang.contains("uk") || lang.contains("Украин") {
                "uk".into()
            } else if lang.contains("en") || lang.contains("Англ") {
                "en".into()
            } else {
                "ru".into()
            },
            beam: if beam.starts_with('1') { 1 } else if beam.starts_with('4') { 4 } else { 2 },
            threads: threads.chars().next().and_then(|c| c.to_digit(10)).unwrap_or(4) as usize,
        }
    }
}

struct Engine {
    models: Mutex<Option<Arc<tinyasr_lib::Models>>>,
    last_fail: Mutex<Option<Instant>>,
    load_lock: Mutex<()>,
}

impl Engine {
    fn new() -> Self {
        Engine { models: Mutex::new(None), last_fail: Mutex::new(None), load_lock: Mutex::new(()) }
    }

    fn ready(&self) -> bool {
        self.models.lock().unwrap().is_some()
    }

    /// Загрузить модель, если ещё нет. Блокирующий вызов (сеть+диск tmpfs).
    fn ensure(&self, threads: usize) -> Result<Arc<tinyasr_lib::Models>, String> {
        if let Some(m) = self.models.lock().unwrap().clone() {
            return Ok(m);
        }
        let _guard = self.load_lock.lock().unwrap();
        if let Some(m) = self.models.lock().unwrap().clone() {
            return Ok(m);
        }
        if let Some(t) = *self.last_fail.lock().unwrap() {
            if t.elapsed() < RETRY_AFTER {
                return Err("модель ещё не загружена, повтор скачивания позже".into());
            }
        }
        match download_and_load(threads) {
            Ok(models) => {
                let arc = Arc::new(models);
                *self.models.lock().unwrap() = Some(arc.clone());
                *self.last_fail.lock().unwrap() = None;
                Ok(arc)
            }
            Err(e) => {
                *self.last_fail.lock().unwrap() = Some(Instant::now());
                eprintln!("[tinyasr] model unavailable: {e}");
                Err(e)
            }
        }
    }
}

fn tmp_dir() -> PathBuf {
    // /tmp на колонке — tmpfs (RAM). Модель на постоянный диск не пишем.
    let dir = PathBuf::from("/tmp/tinyasr-plugin");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Скачать gzip потоково, распаковать в tmpfs, проверить размер и sha256
/// распакованного файла. Gzip-файл на диске/tmpfs не сохраняется.
fn system_root_certs() -> Option<ureq::tls::RootCerts> {
    // Системный CA-бандл как запасной вариант: за TLS-прокси с локальным
    // корнем webpki-набор сертификат не примет. На колонке обычно работает
    // первый вариант (webpki), этот — только повтор при ошибке TLS.
    let paths = [
        std::env::var("SSL_CERT_FILE").unwrap_or_default(),
        "/etc/ssl/certs/ca-certificates.crt".into(),
        "/etc/ssl/cert.pem".into(),
    ];
    for path in paths {
        if path.is_empty() {
            continue;
        }
        if let Ok(pem) = std::fs::read(&path) {
            let certs: Vec<ureq::tls::Certificate<'static>> = ureq::tls::parse_pem(&pem)
                .filter_map(|item| match item {
                    Ok(ureq::tls::PemItem::Certificate(cert)) => Some(cert.to_owned()),
                    _ => None,
                })
                .collect();
            if !certs.is_empty() {
                return Some(ureq::tls::RootCerts::new_with_certs(&certs));
            }
        }
    }
    None
}

fn fetch_gz(url: &str, dst: &Path, size: u64, sha256: &str) -> Result<(), String> {
    let part = dst.with_extension("part");
    let call = |roots: Option<ureq::tls::RootCerts>| {
        let mut config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(240)));
        if let Some(roots) = roots {
            config = config.tls_config(
                ureq::tls::TlsConfig::builder().root_certs(roots).build(),
            );
        }
        config.build().new_agent().get(url).call()
    };
    let resp = match call(None) {
        Ok(resp) => resp,
        Err(first) => match system_root_certs() {
            Some(roots) => call(Some(roots))
                .map_err(|e| format!("скачивание {url}: {first}; с системными корнями: {e}"))?,
            None => return Err(format!("скачивание {url}: {first}")),
        },
    };
    let mut gz = flate2::read::GzDecoder::new(resp.into_body().into_reader());
    let mut file = std::fs::File::create(&part).map_err(|e| format!("tmpfs: {e}"))?;
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = gz.read(&mut buf).map_err(|e| format!("распаковка {url}: {e}"))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > size {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{url}: файл больше ожидаемого ({total} > {size})"));
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n]).map_err(|e| format!("tmpfs: {e}"))?;
    }
    drop(file);
    let digest = format!("{:x}", hasher.finalize());
    if total != size || digest != sha256 {
        let _ = std::fs::remove_file(&part);
        return Err(format!("{url}: размер/хэш не сошлись ({total} байт, sha256 {digest})"));
    }
    std::fs::rename(&part, dst).map_err(|e| format!("tmpfs: {e}"))
}

fn download_and_load(threads: usize) -> Result<tinyasr_lib::Models, String> {
    let dir = tmp_dir();
    let model_path = dir.join("en-ru-uk.tzf");
    let vad_path = dir.join("silero_vad.onnx");
    let started = Instant::now();
    fetch_gz(MODEL_URL, &model_path, MODEL_SIZE, MODEL_SHA256)?;
    if let Err(e) = fetch_gz(VAD_URL, &vad_path, VAD_SIZE, VAD_SHA256) {
        let _ = std::fs::remove_file(&model_path);
        return Err(e);
    }
    eprintln!(
        "[tinyasr] model downloaded to tmpfs in {:.1} s, loading",
        started.elapsed().as_secs_f32()
    );
    let loaded = tinyasr_lib::Models::load_file(&model_path, &vad_path)
        .map_err(|e| format!("загрузка модели: {e}"));
    // Файлы из tmpfs удаляем в любом случае: в RAM остаётся только
    // загруженная модель процесса, без двойного счёта tmpfs+процесс.
    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&vad_path);
    let mut models = loaded?;
    models.set_threads(threads.clamp(1, 4));
    eprintln!(
        "[tinyasr] model loaded, langs={:?}, threads={}, tmpfs files removed",
        models.langs(),
        threads.clamp(1, 4)
    );
    Ok(models)
}

/// Base64 -> байты (без внешней зависимости).
fn b64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        if chunk.len() < 2 {
            return None;
        }
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        let mut acc: u32 = 0;
        for i in 0..4 {
            let v = if i < chunk.len() && chunk[i] != b'=' { val(chunk[i])? } else { 0 };
            acc = (acc << 6) | v;
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    Some(out)
}

/// WAV PCM16 mono (ядро шлёт 16 кГц) -> f32 [-1,1] 16 кГц.
/// Чужая частота — линейный ресемпл, стерео — среднее каналов.
fn wav_to_f32_16k(wav: &[u8]) -> Option<Vec<f32>> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        // Не WAV: считаем сырым PCM16 mono 16 кГц.
        return Some(pcm16_to_f32(wav));
    }
    let mut rate = 16000u32;
    let mut channels = 1usize;
    let mut bits = 16u16;
    let mut data: &[u8] = &[];
    let mut pos = 12usize;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body = &wav[pos + 8..(pos + 8 + size).min(wav.len())];
        match id {
            b"fmt " if body.len() >= 16 => {
                channels = u16::from_le_bytes(body[2..4].try_into().ok()?) as usize;
                rate = u32::from_le_bytes(body[4..8].try_into().ok()?);
                bits = u16::from_le_bytes(body[14..16].try_into().ok()?);
            }
            b"data" => data = body,
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    if bits != 16 || channels == 0 || data.is_empty() {
        return None;
    }
    let frames = data.len() / (2 * channels);
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0f32;
        for c in 0..channels {
            let i = (f * channels + c) * 2;
            sum += i16::from_le_bytes([data[i], data[i + 1]]) as f32 / 32768.0;
        }
        mono.push(sum / channels as f32);
    }
    if rate == 16000 || rate == 0 {
        return Some(mono);
    }
    let ratio = rate as f64 / 16000.0;
    let out_len = (mono.len() as f64 / ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 * ratio;
        let j = src as usize;
        let frac = (src - j as f64) as f32;
        let a = mono.get(j).copied().unwrap_or(0.0);
        let b = mono.get(j + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    Some(out)
}

fn pcm16_to_f32(pcm: &[u8]) -> Vec<f32> {
    pcm.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

fn recognize(models: &tinyasr_lib::Models, pcm: &[f32], lang: &str, beam: usize) -> Result<String, String> {
    let mut tr = tinyasr_lib::Transcription::new(models, lang, beam)?;
    tr.push(pcm);
    tr.finish();
    let mut text = String::new();
    for words in tr.by_ref() {
        for w in words {
            if !text.is_empty() && !w.join {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
    }
    Ok(text.trim().to_string())
}

struct TinyAsrPlugin {
    settings: Arc<Mutex<Settings>>,
    engine: Arc<Engine>,
}

impl Plugin for TinyAsrPlugin {
    fn configure(&self, settings: Map<String, Value>) {
        *self.settings.lock().unwrap() = Settings::from_map(&settings);
        eprintln!("[tinyasr] configure");
    }

    fn request(&self, method: &str, params: Value) -> Response<'_> {
        match method {
            "stt.transcribe" => {
                let engine = self.engine.clone();
                let settings = self.settings.lock().unwrap().clone();
                Box::pin(async move {
                    let audio_b64 = params["audio_b64"].as_str().unwrap_or("").to_string();
                    let started = Instant::now();
                    let result = tokio::task::spawn_blocking(move || -> Result<String, String> {
                        let wav = b64_decode(&audio_b64).ok_or("base64 не декодируется")?;
                        let pcm = wav_to_f32_16k(&wav).ok_or("WAV не читается")?;
                        let secs = pcm.len() as f32 / 16000.0;
                        // Тишина/обрывок: модель не дёргаем.
                        let rms = (pcm.iter().map(|x| x * x).sum::<f32>() / pcm.len().max(1) as f32).sqrt();
                        if secs < 0.25 || rms < 0.0005 {
                            eprintln!("[tinyasr] silence/short secs={secs:.2} rms={rms:.5}, skip");
                            return Ok(String::new());
                        }
                        let models = engine.ensure(settings.threads)?;
                        let text = recognize(&models, &pcm, &settings.lang, settings.beam)?;
                        eprintln!(
                            "[tinyasr] stt secs={secs:.2} beam={} text={text:?}",
                            settings.beam
                        );
                        Ok(text)
                    })
                    .await;
                    match result {
                        Ok(Ok(text)) => {
                            eprintln!("[tinyasr] stt.transcribe {} ms", started.elapsed().as_millis());
                            Ok(json!({"text": text}))
                        }
                        Ok(Err(e)) => {
                            // Модели нет — пустой текст без спама в ядро,
                            // причина одной строкой уже в логе ensure.
                            eprintln!("[tinyasr] stt.transcribe empty: {e}");
                            Ok(json!({"text": ""}))
                        }
                        Err(e) => {
                            eprintln!("[tinyasr] stt task failed: {e}");
                            Ok(json!({"text": ""}))
                        }
                    }
                })
            }
            "panel.action" => {
                let engine = self.engine.clone();
                let settings = self.settings.lock().unwrap().clone();
                Box::pin(async move {
                    let action = params["action"].as_str().unwrap_or("").to_string();
                    let msg = tokio::task::spawn_blocking(move || match action.as_str() {
                        "check" => {
                            if engine.ready() {
                                "Модель TinyASR загружена в память колонки и готова. Выберите TinyASR на шаге «1. Распознавание (STT)» в профиле ассистента → «Свой пайплайн».".to_string()
                            } else {
                                match engine.ensure(settings.threads) {
                                    Ok(_) => "Модель TinyASR скачана в память колонки и готова.".to_string(),
                                    Err(e) => format!("Модель пока недоступна: {e}. Повтор скачивания — не чаще раза в 10 минут."),
                                }
                            }
                        }
                        "how-to" => "TinyASR — локальное распознавание на колонке, без облака и ключа. Модель (около 35 МБ) при первом запуске скачивается в оперативную память, на диск колонки не пишется; после перезагрузки скачается заново. Включите: профиль ассистента → «Свой пайплайн (STT → LLM → TTS)» → шаг 1 (STT) — TinyASR.".to_string(),
                        _ => "Неизвестное действие.".to_string(),
                    })
                    .await
                    .unwrap_or_else(|_| "Внутренняя ошибка плагина.".to_string());
                    Ok(json!({"message": msg}))
                })
            }
            "command" => Box::pin(async move { Ok(Value::Null) }),
            "voice.command" => Box::pin(async move { Ok(json!({"status": "declined"})) }),
            other => {
                eprintln!("[tinyasr] unknown method {other}");
                Box::pin(async move { Ok(Value::Null) })
            }
        }
    }
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> std::io::Result<()> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    eprintln!("[tinyasr] starting (local stt provider for custom pipeline)");
    process::serve_rpc(|init, _host| {
        let settings = Settings::from_map(&init.settings);
        let engine = Arc::new(Engine::new());
        // Скачивание и загрузка модели — в фоне: init ядра ждёт 5 с.
        let bg = engine.clone();
        let threads = settings.threads;
        std::thread::spawn(move || {
            let _ = bg.ensure(threads);
        });
        Ok(Box::new(TinyAsrPlugin {
            settings: Arc::new(Mutex::new(settings)),
            engine,
        }))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b64_and_wav() {
        // "RIFF" в base64 и обратно.
        assert_eq!(b64_decode("UklGRg==").unwrap(), b"RIFF");
        assert!(b64_decode("!!!").is_none());
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&36u32.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&16384i16.to_le_bytes());
        wav.extend_from_slice(&(-16384i16).to_le_bytes());
        let pcm = wav_to_f32_16k(&wav).unwrap();
        assert_eq!(pcm, vec![0.5, -0.5]);
    }

    #[test]
    fn settings_parse() {
        let mut m = Map::new();
        m.insert("language".into(), json!("Украинский (uk)"));
        m.insert("beam".into(), json!("1 — жадный, самый быстрый"));
        m.insert("threads".into(), json!("4 потока"));
        let s = Settings::from_map(&m);
        assert_eq!(s.lang, "uk");
        assert_eq!(s.beam, 1);
        assert_eq!(s.threads, 4);
    }
}
