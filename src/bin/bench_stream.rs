//! bench_stream <model.tzf> <vad.onnx> <wav> [lang] [beam] [threads]
//! Сравнивает: batch Transcription, chunked Transcription (как воркер 0.2.0),
//! live Session по кадрам 320 мс. Печатает работу во время речи и финал после End.

use std::time::Instant;

fn wav_pcm(path: &str) -> Vec<f32> {
    let wav = std::fs::read(path).expect("read wav");
    let mut data: &[u8] = &[];
    let mut pos = 12usize;
    while pos + 8 <= wav.len() {
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &wav[pos..pos + 4] == b"data" {
            data = &wav[pos + 8..(pos + 8 + size).min(wav.len())];
        }
        pos += 8 + size + (size % 2);
    }
    data.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect()
}

fn join(words: &[tinyasr_lib::Word], text: &mut String) {
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let lang = a.get(4).map(|s| s.as_str()).unwrap_or("ru");
    let beam: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(2);
    let threads: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);
    let pcm = wav_pcm(&a[3]);
    let secs = pcm.len() as f32 / 16000.0;
    let mut models = tinyasr_lib::Models::load_file(&a[1], &a[2]).expect("load");
    models.set_threads(threads);
    println!("audio {secs:.2}s beam={beam} threads={threads}");

    for run in 0..2 {
        // batch
        let t = Instant::now();
        let mut tr = tinyasr_lib::Transcription::new(&models, lang, beam).unwrap();
        tr.push(&pcm);
        tr.finish();
        let mut text = String::new();
        for w in tr.by_ref() {
            join(&w, &mut text);
        }
        println!("run{run} batch        final={}ms text={text:?}", t.elapsed().as_millis());

        // chunked Transcription (0.2.0 worker)
        let mut tr = tinyasr_lib::Transcription::new(&models, lang, beam).unwrap();
        let mut text = String::new();
        let t = Instant::now();
        for chunk in pcm.chunks(5120) {
            tr.push(chunk);
            while let Some(w) = tr.next() {
                join(&w, &mut text);
            }
        }
        let during = t.elapsed().as_millis();
        let t = Instant::now();
        tr.finish();
        while let Some(w) = tr.next() {
            join(&w, &mut text);
        }
        println!("run{run} chunked-tr   during={during}ms final={}ms text={text:?}", t.elapsed().as_millis());

        // live Session
        let opt = tinyasr_lib::Options { beam, low_cpu: true, ..Default::default() };
        let mut s = tinyasr_lib::Session::new(&models, lang, opt).unwrap();
        let mut text = String::new();
        let mut partial = String::new();
        let t = Instant::now();
        for chunk in pcm.chunks(5120) {
            for e in s.push(chunk) {
                match e {
                    tinyasr_lib::Event::Commit(w) => join(&w, &mut text),
                    tinyasr_lib::Event::Partial { open, tail } => {
                        partial.clear();
                        join(&open, &mut partial);
                        join(&tail, &mut partial);
                    }
                    _ => {}
                }
            }
        }
        let during = t.elapsed().as_millis();
        let t = Instant::now();
        for e in s.finish() {
            if let tinyasr_lib::Event::Commit(w) = e {
                join(&w, &mut text);
            }
        }
        println!("run{run} session      during={during}ms final={}ms partial={partial:?} text={text:?}", t.elapsed().as_millis());
    }
}
