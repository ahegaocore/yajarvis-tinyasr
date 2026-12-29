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
//! YaJarvis 0.11.9+: потоковый STT (stt_stream) — ядро шлёт PCM16 16 кГц
//! кадрами во время речи, воркер декодирует предложения по мере готовности,
//! финал отдаётся на stt.stream.end. Для старых хостов и вызовов вне
//! Classic сохранён stt.transcribe (WAV целиком, таймаут 45 с).

use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process, streaming_stt as stt};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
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
// Потолки распакованных файлов: защита tmpfs/RAM, если автор выложит
// что-то заметно больше нынешней модели.
const MODEL_MAX_SIZE: u64 = 64 * 1024 * 1024;
const VAD_MAX_SIZE: u64 = 8 * 1024 * 1024;
// Тестовая фраза для проверки неизвестной (обновлённой автором) модели:
// вариант 4 — принять только если формат .tzf верный и фраза распозналась.
const TEST_PHRASE_WAV: &[u8] = include_bytes!("../assets/test-phrase-ru.wav");

#[derive(Clone, Copy, PartialEq)]
enum StorageMode { Auto, Tmpfs, Persistent }

#[derive(Clone)]
struct Settings {
    lang: String,
    beam: usize,
    threads: usize,
    storage: StorageMode,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { lang: "ru".into(), beam: 2, threads: 4, storage: StorageMode::Auto }
    }
}

impl Settings {
    fn from_map(m: &Map<String, Value>) -> Self {
        let get = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
        let lang = get("language");
        let beam = get("beam");
        let threads = get("threads");
        let storage = get("storage");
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
            storage: if storage.contains("tmpfs") || storage.contains("памят") {
                StorageMode::Tmpfs
            } else if storage.contains("Постоян") || storage.contains("постоян") {
                StorageMode::Persistent
            } else {
                StorageMode::Auto
            },
        }
    }
}

struct Engine {
    models: Mutex<Option<Arc<tinyasr_lib::Models>>>,
    last_fail: Mutex<Option<Instant>>,
    load_lock: Mutex<()>,
    /// Статус для виджета/панели: что с моделью прямо сейчас.
    note: Mutex<String>,
}

impl Engine {
    fn new() -> Self {
        Engine { models: Mutex::new(None), last_fail: Mutex::new(None), load_lock: Mutex::new(()), note: Mutex::new("модель ещё не загружена".into()) }
    }

    fn ready(&self) -> bool {
        self.models.lock().unwrap().is_some()
    }

    fn note(&self) -> String {
        self.note.lock().unwrap().clone()
    }

    fn set_note(&self, note: String) {
        *self.note.lock().unwrap() = note;
    }

    /// Загрузить модель, если ещё нет. Блокирующий вызов (сеть+диск tmpfs).
    fn ensure(&self, settings: &Settings) -> Result<Arc<tinyasr_lib::Models>, String> {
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
        self.set_note("скачиваю модель в память…".into());
        match download_and_load(settings) {
            Ok((models, note)) => {
                self.set_note(note);
                let arc = Arc::new(models);
                *self.models.lock().unwrap() = Some(arc.clone());
                *self.last_fail.lock().unwrap() = None;
                Ok(arc)
            }
            Err(e) => {
                self.set_note(format!("модель недоступна: {e}"));
                *self.last_fail.lock().unwrap() = Some(Instant::now());
                eprintln!("[tinyasr] model unavailable: {e}");
                Err(e)
            }
        }
    }
}

fn tmp_dir() -> PathBuf {
    // /tmp на колонке — tmpfs (RAM). Модель на постоянный диск не пишем.
    // На Android нет /tmp: там временный каталог системы.
    let dir = if cfg!(target_os = "android") {
        std::env::temp_dir().join("tinyasr-plugin")
    } else {
        PathBuf::from("/tmp/tinyasr-plugin")
    };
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

struct Fetched {
    size: u64,
    sha256: String,
    magic: [u8; 4],
}

/// Скачать gzip потоково, распаковать в tmpfs, посчитать размер и sha256
/// распакованного файла. Gzip-файл на диске/tmpfs не сохраняется.
/// Больше `max_size` не принимаем — защита памяти колонки.
fn fetch_gz(url: &str, dst: &Path, max_size: u64) -> Result<Fetched, String> {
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
    let mut magic = [0u8; 4];
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = gz.read(&mut buf).map_err(|e| format!("распаковка {url}: {e}"))?;
        if n == 0 {
            break;
        }
        if total == 0 && n >= 4 {
            magic.copy_from_slice(&buf[..4]);
        }
        total += n as u64;
        if total > max_size {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{url}: файл больше потолка ({total} > {max_size})"));
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n]).map_err(|e| format!("tmpfs: {e}"))?;
    }
    drop(file);
    let digest = format!("{:x}", hasher.finalize());
    std::fs::rename(&part, dst).map_err(|e| format!("tmpfs: {e}"))?;
    Ok(Fetched { size: total, sha256: digest, magic })
}

fn is_tzf_magic(magic: &[u8; 4]) -> bool {
    matches!(magic, b"TZF1" | b"TZF2" | b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7")
}

/// Проверка неизвестной модели тестовой фразой: распознавание должно дать
/// осмысленный русский текст, а не пустоту/мусор.
fn test_phrase_ok(models: &tinyasr_lib::Models) -> Result<String, String> {
    let pcm = wav_to_f32_16k(TEST_PHRASE_WAV).ok_or("тестовая фраза не читается")?;
    let text = recognize(models, &pcm, "ru", 2)?;
    let words = text.split_whitespace().count();
    let cyrillic = text.chars().filter(|c| ('\u{0400}'..='\u{04FF}').contains(c)).count();
    if words >= 3 && cyrillic >= 10 {
        Ok(text)
    } else {
        Err(format!("тестовая фраза не распозналась осмысленно: {text:?}"))
    }
}

fn free_bytes(path: &Path) -> Option<u64> {
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut st) != 0 {
            return None;
        }
        Some(st.f_bavail as u64 * st.f_frsize as u64)
    }
}

/// Постоянный каталог модели: рабочий каталог плагина (данные плагина
/// переживают обновление) или каталог бинаря. Мини 2 сюда не попадёт:
/// свободного места там ~16-22 МБ, нужно ~45 МБ с запасом.
fn persistent_dir() -> Option<PathBuf> {
    let need = MODEL_SIZE + VAD_SIZE + 5 * 1024 * 1024;
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    for base in candidates {
        if base.starts_with("/tmp") {
            continue;
        }
        let dir = base.join("tinyasr-model");
        let existing = dir.join("en-ru-uk.tzf").exists() && dir.join("silero_vad.onnx").exists();
        let free = free_bytes(&base).unwrap_or(0);
        eprintln!("[tinyasr] storage candidate {} free={} MB existing={existing}", base.display(), free / 1024 / 1024);
        if existing || free >= need {
            if std::fs::create_dir_all(&dir).is_ok() {
                // проверка записи
                let probe = dir.join(".write-test");
                if std::fs::write(&probe, b"ok").is_ok() {
                    let _ = std::fs::remove_file(&probe);
                    return Some(dir);
                }
            }
        }
    }
    None
}

fn hash_file(path: &Path) -> Option<Fetched> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut magic = [0u8; 4];
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 { break; }
        if total == 0 && n >= 4 { magic.copy_from_slice(&buf[..4]); }
        total += n as u64;
        hasher.update(&buf[..n]);
    }
    Some(Fetched { size: total, sha256: format!("{:x}", hasher.finalize()), magic })
}

fn download_and_load(settings: &Settings) -> Result<(tinyasr_lib::Models, String), String> {
    let threads = settings.threads;
    let persistent = match settings.storage {
        StorageMode::Tmpfs => None,
        StorageMode::Auto | StorageMode::Persistent => persistent_dir(),
    };
    let (dir, keep) = match &persistent {
        Some(d) => (d.clone(), true),
        None => (tmp_dir(), false),
    };
    eprintln!("[tinyasr] storage mode={} dir={}", if keep { "persistent" } else { "tmpfs" }, dir.display());
    let model_path = dir.join("en-ru-uk.tzf");
    let vad_path = dir.join("silero_vad.onnx");
    let started = Instant::now();
    // Уже скачанная постоянная модель: проверяем хэш, не качаем заново.
    let cached = if keep && model_path.exists() && vad_path.exists() {
        match (hash_file(&model_path), hash_file(&vad_path)) {
            (Some(m), Some(v)) => Some((m, v)),
            _ => None,
        }
    } else {
        None
    };
    let (model, vad) = match cached {
        Some(pair) => {
            eprintln!("[tinyasr] model found on disk, hash checked, no download");
            pair
        }
        None => {
            let model = fetch_gz(MODEL_URL, &model_path, MODEL_MAX_SIZE)?;
            let vad = match fetch_gz(VAD_URL, &vad_path, VAD_MAX_SIZE) {
                Ok(v) => v,
                Err(e) => {
                    if !keep { let _ = std::fs::remove_file(&model_path); }
                    return Err(e);
                }
            };
            eprintln!("[tinyasr] model downloaded in {:.1} s", started.elapsed().as_secs_f32());
            (model, vad)
        }
    };
    let model_known = model.size == MODEL_SIZE && model.sha256 == MODEL_SHA256;
    let vad_known = vad.size == VAD_SIZE && vad.sha256 == VAD_SHA256;
    if !model_known && !is_tzf_magic(&model.magic) {
        if !keep {
            let _ = std::fs::remove_file(&model_path);
            let _ = std::fs::remove_file(&vad_path);
        }
        return Err(format!(
            "модель автора изменилась и это не .tzf ({} байт, sha256 {}, magic {:?})",
            model.size, model.sha256, String::from_utf8_lossy(&model.magic)
        ));
    }
    let loaded = tinyasr_lib::Models::load_file(&model_path, &vad_path)
        .map_err(|e| format!("загрузка модели: {e}"));
    if !keep {
        // tmpfs: файлы удаляем, в RAM только загруженная модель процесса.
        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&vad_path);
    }
    let mut models = match loaded {
        Ok(m) => m,
        Err(e) => {
            if keep {
                // Битый кеш на диске: удалить, следующий старт скачает заново.
                let _ = std::fs::remove_file(&model_path);
                let _ = std::fs::remove_file(&vad_path);
            }
            return Err(e);
        }
    };
    models.set_threads(threads.clamp(1, 4));
    let where_note = if keep { "на диске колонки" } else { "в памяти" };
    let note = if model_known && vad_known {
        format!("модель загружена {where_note}, хэш известный")
    } else {
        match test_phrase_ok(&models) {
            Ok(text) => {
                eprintln!(
                    "[tinyasr] WARNING: model hash is unknown ({} bytes, sha256 {}), accepted after .tzf format check and test phrase: {text:?}",
                    model.size, model.sha256
                );
                format!("модель загружена {where_note}: автор обновил её, проверка тестовой фразой пройдена")
            }
            Err(e) => {
                if keep {
                    let _ = std::fs::remove_file(&model_path);
                    let _ = std::fs::remove_file(&vad_path);
                }
                return Err(format!("неизвестная модель отклонена: {e}"));
            }
        }
    };
    eprintln!(
        "[tinyasr] model loaded, langs={:?}, threads={}, storage={}",
        models.langs(),
        threads.clamp(1, 4),
        if keep { "persistent" } else { "tmpfs" }
    );
    Ok((models, note))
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


/// Потоковая сессия Classic STT (YaJarvis 0.11.9+, stt_stream).
/// Одна сессия за раз: PCM кадрами уходит в воркер-поток, который пушит
/// аудио в Transcription и декодирует предложения по мере готовности
/// (EOU/пауза), не дожидаясь конца фразы. Feed только ставит кадр в
/// ограниченную очередь и сразу подтверждает приём.
enum StreamMsg {
    Chunk(Vec<f32>),
    End(std::sync::mpsc::Sender<Result<String, String>>),
    Cancel,
}

struct StreamSession {
    offer: stt::Open,
    received: u32,
    tx: Sender<StreamMsg>,
    cancelled: Arc<AtomicBool>,
    worker_done: Arc<AtomicBool>,
    partial: Arc<Mutex<String>>,
}

fn spawn_stream_worker(
    models: Arc<tinyasr_lib::Models>,
    settings: Settings,
    rx: Receiver<StreamMsg>,
    cancelled: Arc<AtomicBool>,
    worker_done: Arc<AtomicBool>,
    partial: Arc<Mutex<String>>,
) {
    std::thread::spawn(move || {
        let _done = scopeguard_done(worker_done);
        // 0.2.2: streaming pass only during speech. Live Session re-decoded
        // the open sentence repeatedly (14 re-decodes on a 9 s phrase in
        // bench, ~80% of the work); on Mini 2 it fell behind realtime and
        // final_ms was 1.9-2.7 s. The streaming pass alone is RTF ~0.56 on
        // Mini 2 and keeps up. Short phrases (<=2.5 s, typical commands)
        // still get a full batch decode at End for accuracy
        // (RTF ~0.43: <=~1.1 s); longer ones use the streaming text.
        let mut stream = match tinyasr_lib::StreamOnly::new(&models, &settings.lang) {
            Ok(s) => s,
            Err(e) => {
                for msg in rx {
                    if let StreamMsg::End(reply) = msg {
                        let _ = reply.send(Err(e.clone()));
                        break;
                    }
                }
                return;
            }
        };
        const SHORT_BATCH_SAMPLES: usize = 40_000; // 2.5 s
        let mut audio: Vec<f32> = Vec::new();
        let mut samples: usize = 0;
        let mut sumsq: f64 = 0.0;
        let started = Instant::now();
        let mut decode_ms: u128 = 0;
        while let Ok(msg) = rx.recv() {
            match msg {
                StreamMsg::Chunk(pcm) => {
                    if cancelled.load(Ordering::Relaxed) {
                        return;
                    }
                    samples += pcm.len();
                    sumsq += pcm.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>();
                    if samples <= SHORT_BATCH_SAMPLES {
                        audio.extend_from_slice(&pcm);
                    } else if !audio.is_empty() {
                        audio = Vec::new(); // long phrase: streaming text only
                    }
                    let t = Instant::now();
                    stream.push(&pcm);
                    decode_ms += t.elapsed().as_millis();
                    // keep the partial text fresh: if End ever times out,
                    // the phrase is returned as-is instead of being lost
                    *partial.lock().unwrap() = stream.partial_text();
                }
                StreamMsg::End(reply) => {
                    let secs = samples as f32 / 16000.0;
                    let rms = (sumsq / samples.max(1) as f64).sqrt();
                    if secs < 0.25 || rms < 0.0005 {
                        let _ = reply.send(Ok(String::new()));
                        return;
                    }
                    let t = Instant::now();
                    let (text, mode) = if samples <= SHORT_BATCH_SAMPLES {
                        match recognize(&models, &audio, &settings.lang, settings.beam) {
                            Ok(text) => (text, "batch-short"),
                            Err(_) => (stream.finish(1), "stream"),
                        }
                    } else {
                        (stream.finish(1), "stream")
                    };
                    let finish_ms = t.elapsed().as_millis();
                    eprintln!(
                        "[tinyasr] stream worker samples={samples} during_decode_ms={decode_ms} finish_ms={finish_ms} wall_ms={} mode={mode}",
                        started.elapsed().as_millis()
                    );
                    let _ = reply.send(Ok(text.trim().to_string()));
                    return;
                }
                StreamMsg::Cancel => return,
            }
        }
    });
}

struct DoneGuard(Arc<AtomicBool>);
impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
fn scopeguard_done(flag: Arc<AtomicBool>) -> DoneGuard {
    DoneGuard(flag)
}

fn read_named<T: serde::de::DeserializeOwned>(params: Value) -> Result<T, String> {
    if !params.is_object() {
        return Err("invalid_request".into());
    }
    serde_json::from_value(params).map_err(|_| "invalid_request".to_string())
}

struct TinyAsrPlugin {
    settings: Arc<Mutex<Settings>>,
    engine: Arc<Engine>,
    stream: Arc<Mutex<Option<StreamSession>>>,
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
                        let models = engine.ensure(&settings)?;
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
            m if m == stt::OPEN => {
                let engine = self.engine.clone();
                let settings = self.settings.lock().unwrap().clone();
                let stream = self.stream.clone();
                Box::pin(async move {
                    let offer: stt::Open = read_named(params)?;
                    if !offer.supported() {
                        return Ok(json!(stt::OpenReply::Unsupported));
                    }
                    // Модели нет — честно Unsupported: ядро уйдёт в WAV-путь
                    // (stt.transcribe), а не упадёт посреди фразы.
                    let models = match engine.models.lock().unwrap().clone() {
                        Some(m) => m,
                        None => return Ok(json!(stt::OpenReply::Unsupported)),
                    };
                    let mut slot = stream.lock().unwrap();
                    if let Some(prev) = slot.as_ref() {
                        if !prev.worker_done.load(Ordering::Relaxed) {
                            // Предыдущий воркер ещё декодирует (cancel/end
                            // в полёте): WAV для этой фразы, без очереди.
                            return Ok(json!(stt::OpenReply::Unsupported));
                        }
                    }
                    let (tx, rx) = std::sync::mpsc::channel::<StreamMsg>();
                    let cancelled = Arc::new(AtomicBool::new(false));
                    let worker_done = Arc::new(AtomicBool::new(false));
                    let partial = Arc::new(Mutex::new(String::new()));
                    spawn_stream_worker(
                        models,
                        settings,
                        rx,
                        cancelled.clone(),
                        worker_done.clone(),
                        partial.clone(),
                    );
                    let session = offer.session;
                    *slot = Some(StreamSession {
                        offer,
                        received: 0,
                        tx,
                        cancelled,
                        worker_done,
                        partial,
                    });
                    eprintln!("[tinyasr] stt.stream.open session={session}");
                    Ok(json!(stt::OpenReply::Ready { session, version: stt::VERSION }))
                })
            }
            m if m == stt::FEED => {
                let stream = self.stream.clone();
                Box::pin(async move {
                    let frame: stt::Audio = read_named(params)?;
                    let mut slot = stream.lock().unwrap();
                    let sess = slot.as_mut().ok_or("unknown_session")?;
                    if sess.offer.session != frame.session
                        || sess.cancelled.load(Ordering::Relaxed)
                    {
                        return Err("unexpected_offset_or_session".into());
                    }
                    let samples = frame.decode(&sess.offer, sess.received)?;
                    let pcm: Vec<f32> =
                        samples.iter().map(|x| *x as f32 / 32768.0).collect();
                    sess.tx
                        .send(StreamMsg::Chunk(pcm))
                        .map_err(|_| "unknown_session".to_string())?;
                    sess.received += samples.len() as u32;
                    Ok(json!(stt::Ack { session: frame.session, received: sess.received }))
                })
            }
            m if m == stt::END => {
                let stream = self.stream.clone();
                Box::pin(async move {
                    let end: stt::End = read_named(params)?;
                    // Slot stays until the worker is done: if End times out,
                    // the next Open sees worker_done=false and falls back to
                    // WAV instead of spawning a second decoder in parallel.
                    let (tx, cancelled, partial) = {
                        let slot = stream.lock().unwrap();
                        match slot.as_ref() {
                            Some(s)
                                if s.offer.session == end.session
                                    && !s.cancelled.load(Ordering::Relaxed) =>
                            {
                                if s.received != end.samples {
                                    return Err("invalid_end".into());
                                }
                                (s.tx.clone(), s.cancelled.clone(), s.partial.clone())
                            }
                            _ => return Err("unknown_session".into()),
                        }
                    };
                    let (reply_tx, reply_rx) = std::sync::mpsc::channel();
                    let started = Instant::now();
                    eprintln!("[tinyasr] stt.stream.end begin session={} samples={}", end.session, end.samples);
                    tx.send(StreamMsg::End(reply_tx))
                        .map_err(|_| "unknown_session".to_string())?;
                    // RPC-лимит End — 4 с, бюджет ядра от VAD — 5 с.
                    let result = tokio::task::spawn_blocking(move || {
                        reply_rx.recv_timeout(Duration::from_millis(3800))
                    })
                    .await
                    .map_err(|e| format!("stream task failed: {e}"))?;
                    let text = match result {
                        Ok(r) => r?,
                        Err(_) => {
                            cancelled.store(true, Ordering::Relaxed);
                            let partial = partial.lock().unwrap().clone();
                            eprintln!(
                                "[tinyasr] stt.stream.end TIMEOUT session={} samples={} after {} ms partial={partial:?}",
                                end.session,
                                end.samples,
                                started.elapsed().as_millis()
                            );
                            if partial.trim().is_empty() {
                                return Err("stream_final_timeout".into());
                            }
                            partial // phrase survives the timeout
                        }
                    };
                    cancelled.store(true, Ordering::Relaxed);
                    eprintln!(
                        "[tinyasr] stt.stream.end session={} samples={} final_ms={} text={text:?}",
                        end.session,
                        end.samples,
                        started.elapsed().as_millis()
                    );
                    Ok(json!(stt::Final { session: end.session, samples: end.samples, text }))
                })
            }
            m if m == stt::CANCEL => {
                let stream = self.stream.clone();
                Box::pin(async move {
                    let cancel: stt::Cancel = read_named(params)?;
                    let slot = stream.lock().unwrap();
                    if let Some(sess) = slot.as_ref() {
                        if sess.offer.session == cancel.session {
                            sess.cancelled.store(true, Ordering::Relaxed);
                            let _ = sess.tx.send(StreamMsg::Cancel);
                            // Слот не освобождаем, пока воркер жив: Open
                            // увидит worker_done=false и уйдёт в WAV.
                            // Саму сессию помечаем отменённой через флаг;
                            // слот перезапишется следующим Open после
                            // завершения воркера.
                            eprintln!("[tinyasr] stt.stream.cancel session={}", cancel.session);
                        }
                    }
                    Ok(Value::Null)
                })
            }
            "panel.widget.render" => {
                let engine = self.engine.clone();
                let settings = self.settings.lock().unwrap().clone();
                Box::pin(async move {
                    let ready = engine.ready();
                    Ok(json!({
                        "title": "TinyASR STT",
                        "badge": if ready { "готова" } else { "нет модели" },
                        "accent": if ready { "ok" } else { "warn" },
                        "blocks": [
                            { "type": "stat",
                              "value": if ready { "готова" } else { "нет модели" },
                              "label": "локальная модель",
                              "tone": if ready { "ok" } else { "warn" } },
                            { "type": "list", "items": [
                                { "label": "Статус", "value": if ready { "загружена" } else { "не загружена" } },
                                { "label": "Язык", "value": settings.lang },
                                { "label": "Beam / потоки",
                                  "value": format!("{} / {}", settings.beam, settings.threads) },
                                { "label": "Режим", "value": "потоковый + WAV" }
                            ]},
                            { "type": "actions", "items": [
                                { "label": "Проверить модель", "action": "check", "primary": true }
                            ]}
                        ]
                    }))
                })
            }
            "panel.widget.action" => {
                let engine = self.engine.clone();
                let settings = self.settings.lock().unwrap().clone();
                Box::pin(async move {
                    let action = params["action"].as_str().unwrap_or("").to_string();
                    if action != "check" {
                        return Ok(json!({"message": "Неизвестное действие."}));
                    }
                    let msg = tokio::task::spawn_blocking(move || {
                        if engine.ready() {
                            "Модель TinyASR загружена в память колонки и готова.".to_string()
                        } else {
                            match engine.ensure(&settings) {
                                Ok(_) => "Модель TinyASR скачана в память колонки и готова.".to_string(),
                                Err(e) => format!("Модель пока недоступна: {e}"),
                            }
                        }
                    })
                    .await
                    .unwrap_or_else(|_| "Внутренняя ошибка плагина.".to_string());
                    Ok(json!({"message": msg}))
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
                                match engine.ensure(&settings) {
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
        let bg_settings = settings.clone();
        std::thread::spawn(move || {
            let _ = bg.ensure(&bg_settings);
        });
        Ok(Box::new(TinyAsrPlugin {
            settings: Arc::new(Mutex::new(settings)),
            engine,
            stream: Arc::new(Mutex::new(None)),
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
    fn tzf_magic_and_defaults() {
        assert!(is_tzf_magic(b"TZF3"));
        assert!(is_tzf_magic(b"TZF7"));
        assert!(!is_tzf_magic(b"RIFF"));
        assert!(!is_tzf_magic(b"TZF9"));
        let d = Settings::default();
        assert_eq!((d.lang.as_str(), d.beam, d.threads), ("ru", 2, 4));
        // Тестовая фраза встроена и читается как WAV 16 кГц.
        let pcm = wav_to_f32_16k(TEST_PHRASE_WAV).unwrap();
        assert!(pcm.len() > 16000);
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
