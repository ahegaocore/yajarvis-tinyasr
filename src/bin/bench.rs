//! Тест на ВМ: bench <model.tzf> <vad.onnx> <wav> [lang] [beam] [threads] [repeats]
//! Печатает текст, время загрузки/распознавания и RSS процесса.

use std::time::Instant;

fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<f64>().ok())
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(-1.0)
}

fn wav_pcm16_mono(path: &str) -> Vec<f32> {
    let wav = std::fs::read(path).expect("read wav");
    assert_eq!(&wav[0..4], b"RIFF");
    let mut rate = 0u32;
    let mut channels = 1usize;
    let mut data: &[u8] = &[];
    let mut pos = 12usize;
    while pos + 8 <= wav.len() {
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wav[pos + 8..(pos + 8 + size).min(wav.len())];
        match &wav[pos..pos + 4] {
            b"fmt " => {
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap()) as usize;
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            }
            b"data" => data = body,
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    assert_eq!(rate, 16000, "нужен WAV 16 кГц");
    let frames = data.len() / (2 * channels);
    (0..frames)
        .map(|f| {
            (0..channels)
                .map(|c| {
                    let i = (f * channels + c) * 2;
                    i16::from_le_bytes([data[i], data[i + 1]]) as f32 / 32768.0
                })
                .sum::<f32>()
                / channels as f32
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model, vad, wav) = (&args[1], &args[2], &args[3]);
    let lang = args.get(4).map(|s| s.as_str()).unwrap_or("ru");
    let beam: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
    let threads: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(3);
    let repeats: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(3);

    let pcm = wav_pcm16_mono(wav);
    let secs = pcm.len() as f32 / 16000.0;
    println!("audio: {secs:.2} s, lang={lang} beam={beam} threads={threads}, rss start {:.1} MB", rss_mb());

    let t = Instant::now();
    let mut models = tinyasr_lib::Models::load_file(model, vad).expect("load model");
    models.set_threads(threads);
    println!("load: {} ms, langs={:?}, rss {:.1} MB", t.elapsed().as_millis(), models.langs(), rss_mb());

    for i in 0..repeats {
        let t = Instant::now();
        let mut tr = tinyasr_lib::Transcription::new(&models, lang, beam).expect("transcription");
        tr.push(&pcm);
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
        let ms = t.elapsed().as_millis();
        println!(
            "run {}: {} ms (RTF {:.3}), rss {:.1} MB, text: {}",
            i + 1,
            ms,
            ms as f32 / 1000.0 / secs,
            rss_mb(),
            text.trim()
        );
    }
}
