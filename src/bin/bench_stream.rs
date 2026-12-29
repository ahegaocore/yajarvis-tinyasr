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

        // variants with per-chunk work recording + simulated realtime lag on Mini (work xSCALE)
        const SCALE: f64 = 10.0;
        let sim = |works: &[f64], fin: f64| -> f64 {
            let mut t = 0.0f64; // worker clock, ms
            for (i, w) in works.iter().enumerate() {
                let arrival = (i + 1) as f64 * 320.0;
                t = t.max(arrival) + w * SCALE;
            }
            (t + fin * SCALE - secs as f64 * 1000.0).max(0.0)
        };
        for (name, stream_pass) in [("sess-nostream", false), ("sess-stream", true)] {
            let opt = tinyasr_lib::Options { beam, low_cpu: true, stream_pass, ..Default::default() };
            let mut s = tinyasr_lib::Session::new(&models, lang, opt).unwrap();
            let mut text = String::new();
            let mut works = Vec::new();
            for chunk in pcm.chunks(5120) {
                let t = Instant::now();
                for e in s.push(chunk) {
                    if let tinyasr_lib::Event::Commit(w) = e { join(&w, &mut text); }
                }
                works.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let t = Instant::now();
            for e in s.finish() {
                if let tinyasr_lib::Event::Commit(w) = e { join(&w, &mut text); }
            }
            let fin = t.elapsed().as_secs_f64() * 1000.0;
            println!("run{run} {name:14} during={:.0}ms final={fin:.0}ms sim_final_mini={:.0}ms stats={:?} text={text:?}", works.iter().sum::<f64>(), sim(&works, fin), s.stats());
        }
        for cap in [2.0f32, 2.5, 3.0, 4.0] {
            let mut tr = tinyasr_lib::Transcription::new(&models, lang, beam).unwrap();
            tr.set_cap_secs(cap);
            let mut text = String::new();
            let mut works = Vec::new();
            for chunk in pcm.chunks(5120) {
                let t = Instant::now();
                tr.push(chunk);
                while let Some(w) = tr.next() { join(&w, &mut text); }
                works.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let t = Instant::now();
            tr.finish();
            while let Some(w) = tr.next() { join(&w, &mut text); }
            let fin = t.elapsed().as_secs_f64() * 1000.0;
            println!("run{run} tr-cap{cap:<8} during={:.0}ms final={fin:.0}ms sim_final_mini={:.0}ms text={text:?}", works.iter().sum::<f64>(), sim(&works, fin));
        }
        // simulated Mini: fake clock scaled x10 so gap throttling engages like on A53
        for (name, stream_pass, min_s, cap_s) in [
            ("sim-cur", true, 0.0f32, 0.0f32),
            ("sim-nostream", false, 0.0, 0.0),
            ("sim-m1.6c2.5", false, 1.6, 2.5),
            ("sim-m2c2.5", false, 2.0, 2.5),
            ("sim-m1.2c2.2", false, 1.2, 2.2),
            ("sim-m2c3", false, 2.0, 3.0),
            ("sim-m1.6c3", false, 1.6, 3.0),
            ("sim-m2.4c2.5", false, 2.4, 2.5),
            ("sim-pauseonly", true, 999.0, 3.0),
            ("sim-pauseonly-ns", false, 999.0, 3.0),
        ] {
            use std::cell::Cell;
            use std::rc::Rc;
            let base = Rc::new(Cell::new(0.0f64));
            let start = Rc::new(Cell::new(Instant::now()));
            let (b2, s2) = (base.clone(), start.clone());
            let clock = move || b2.get() + SCALE / 1000.0 * s2.get().elapsed().as_secs_f64() * 1000.0 / 1000.0 * 1000.0 / 1000.0 + (SCALE - 1.0) * 0.0 + s2.get().elapsed().as_secs_f64() * (SCALE - 1.0);
            let opt = tinyasr_lib::Options { beam, low_cpu: true, stream_pass, redecode_min_secs: min_s, open_cap_secs: cap_s, clock: Some(Box::new(clock)), ..Default::default() };
            let mut s = tinyasr_lib::Session::new(&models, lang, opt).unwrap();
            let mut text = String::new();
            let mut works = Vec::new();
            for (i, chunk) in pcm.chunks(5120).enumerate() {
                base.set(base.get().max((i + 1) as f64 * 0.32));
                start.set(Instant::now());
                let t = Instant::now();
                for e in s.push(chunk) {
                    if let tinyasr_lib::Event::Commit(w) = e { join(&w, &mut text); }
                }
                let el = t.elapsed().as_secs_f64();
                works.push(el * 1000.0);
                base.set(base.get() + el * SCALE);
            }
            start.set(Instant::now());
            let t = Instant::now();
            for e in s.finish() {
                if let tinyasr_lib::Event::Commit(w) = e { join(&w, &mut text); }
            }
            let fin = t.elapsed().as_secs_f64() * 1000.0;
            println!("run{run} {name:14} during={:.0}ms final={fin:.0}ms sim_final_mini={:.0}ms stats={:?} text={text:?}", works.iter().sum::<f64>(), sim(&works, fin), s.stats());
        }
        for beam_fin in [1usize, 2] {
            let mut so = tinyasr_lib::StreamOnly::new(&models, lang).unwrap();
            let mut works = Vec::new();
            for chunk in pcm.chunks(5120) {
                let t = Instant::now();
                so.push(chunk);
                works.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let t = Instant::now();
            let text = so.finish(beam_fin);
            let fin = t.elapsed().as_secs_f64() * 1000.0;
            println!("run{run} streamonly-b{beam_fin} during={:.0}ms final={fin:.0}ms sim_final_mini={:.0}ms text={text:?}", works.iter().sum::<f64>(), sim(&works, fin));
        }
        // segmented full decode prototype: decode [start-ctx, seg_end], freeze words ending <= seg_end-right
        for (seg_s, ctx_s, right_s) in [(2.0f32,1.0f32,0.6f32),(1.6,0.8,0.6),(1.2,0.6,0.5),(1.6,0.8,0.4),(2.4,1.0,0.8)] {
            let seg = (seg_s*16000.0) as usize; let ctx = (ctx_s*16000.0) as usize; let right = (right_s*16000.0) as usize;
            let mut start = 0usize; let mut text = String::new(); let mut works: Vec<f64> = Vec::new();
            // simulate chunk arrivals: segment decode triggered when audio reaches seg_end, work recorded at that chunk
            let mut next_end = seg;
            let mut fin = 0.0f64;
            let decode = |models: &tinyasr_lib::Models, a: usize, b: usize, text: &mut String, keep_until: usize, start: usize| {
                let mut tr = tinyasr_lib::Transcription::new(models, lang, beam).unwrap();
                tr.push(&pcm[a..b]); tr.finish();
                for w in tr.by_ref() {
                    for word in w {
                        let abs_end = a + (word.end*16000.0) as usize;
                        let abs_start = a + (word.start*16000.0) as usize;
                        if abs_end <= keep_until && abs_start >= start.saturating_sub(1600) {
                            join(std::slice::from_ref(&word), text);
                        }
                    }
                }
            };
            for (i, _chunk) in pcm.chunks(5120).enumerate() {
                let arrived = ((i+1)*5120).min(pcm.len());
                let mut w = 0.0;
                while next_end <= arrived && next_end < pcm.len() {
                    let t = Instant::now();
                    let a = start.saturating_sub(ctx);
                    let keep_until = next_end - right;
                    decode(&models, a, next_end, &mut text, keep_until, start);
                    w += t.elapsed().as_secs_f64()*1000.0;
                    start = keep_until;
                    next_end = start + seg;
                }
                works.push(w);
            }
            let t = Instant::now();
            let a = start.saturating_sub(ctx);
            decode(&models, a, pcm.len(), &mut text, usize::MAX, start);
            fin = t.elapsed().as_secs_f64()*1000.0;
            println!("run{run} seg{seg_s}/ctx{ctx_s}/r{right_s} during={:.0}ms final={fin:.0}ms sim_final_mini={:.0}ms text={text:?}", works.iter().sum::<f64>(), sim(&works, fin));
        }
    }
}
