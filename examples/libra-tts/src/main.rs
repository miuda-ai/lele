//! Libra-TTS (0.3B multilingual LLM-TTS) end-to-end:
//!   text -> prompt -> talker AR loop (code0) -> residual predictor (codes 1..15)
//!   -> chunked codec decoder (23 carried states) -> 24 kHz WAV.
//! Mirrors the 93-line ONNX reference loop (`onnx_backend.py`).
//!
//!   libra-tts "Hello from Libra."            # voice nina, en, seed 42
//!   libra-tts "你好世界" --lang zh --voice omar --seed 7
mod frontend;
mod libradecoder;
mod librapredictor;
mod libratalker;
mod prompt;
mod sampling;

use lele::tensor::TensorView;
use prompt::{build_prompt, Tokenizer};
use sampling::{first_code, residual_code, sample, Sampling};

const CHUNK: usize = 8; // decoder frames per call
fn chunk_size() -> usize {
    std::env::var("LELE_LIBRA_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK)
}

fn zeros(shape: &[usize]) -> TensorView<'static> {
    TensorView::from_owned(vec![0.0f32; shape.iter().product()], shape.to_vec())
}

fn main() {
    let t0 = std::time::Instant::now();
    let mut args = std::env::args().skip(1);
    let text = args.next().unwrap_or_else(|| "Hello from Libra.".to_string());
    let mut seed = 42u32;
    let mut voice_id = 3062i64; // nina
    let mut lang_id = 2050i64; // en
    let mut max_frames = 1200usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().and_then(|v| v.parse().ok()).unwrap_or(42),
            "--voice" => {
                let v = args.next().unwrap_or_default();
                voice_id = match v.as_str() {
                    "sofia" => 3063,
                    "aliya" => 3064,
                    "omar" => 3067,
                    "jon" => 3068,
                    "bob" => 3069,
                    "maya" => 3070,
                    "sam" => 3071,
                    _ => 3062,
                };
            }
            "--lang" => {
                let l = args.next().unwrap_or_default();
                lang_id = match l.as_str() {
                    "de" => 2053,
                    "fr" => 2061,
                    "es" => 2054,
                    "it" => 2070,
                    "pt" => 2071,
                    "ru" => 2069,
                    "ja" => 2058,
                    "ko" => 2064,
                    "zh" => 2055,
                    "hi" => 2051,
                    _ => 2050,
                };
            }
            "--max-frames" => max_frames = args.next().and_then(|v| v.parse().ok()).unwrap_or(1200),
            other => eprintln!("ignored arg: {other}"),
        }
    }
    let dir = "models/libra-tts";

    let cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json"),
    )
    .expect("config");
    let tok = Tokenizer::new(&format!("{dir}/tokenizer.json"), &cfg["tokens"]);
    let codec_ids = &cfg["codec_ids"];
    let eos = codec_ids["eos"].as_u64().unwrap_or(2150) as usize;
    let num_groups = cfg["num_code_groups"].as_u64().unwrap_or(16) as usize;
    let suppressed = (
        cfg["suppressed_code0"][0].as_u64().unwrap_or(2048) as usize,
        cfg["suppressed_code0"][1].as_u64().unwrap_or(3072) as usize,
    );
    let s = Sampling::default();

    let _ = (&tok, &cfg);
    // ---- weights: one shared blob for all three graphs -------------------
    let blob = std::fs::read("examples/libra-tts/src/libra_weights.bin")
        .or_else(|_| std::fs::read("src/libra_weights.bin"))
        .expect("libra_weights.bin (run a build with the models present)");
    let talker_w = &blob[..];
    let talker = libratalker::LibraTalker::new(talker_w);
    let predictor = librapredictor::LibraPredictor::new(talker_w);
    let decoder = libradecoder::LibraDecoder::new(talker_w);
    println!(
        "✓ weights loaded: {:.0} MB in {:.1}s",
        blob.len() as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );

    let prompt = build_prompt(&tok.encode(&text), voice_id, lang_id, None, codec_ids, &tok);
    let (p, c) = (prompt.text_ids.len(), prompt.codec_ids.len());
    // Env-gated prompt dump for ORT parity (LELE_LIBRA_DUMP_PROMPT=path).
    if let Ok(dump_path) = std::env::var("LELE_LIBRA_DUMP_PROMPT") {
        let mut b = Vec::new();
        b.extend_from_slice(&(p as u64).to_le_bytes());
        for v in &prompt.text_ids { b.extend_from_slice(&v.to_le_bytes()); }
        for v in &prompt.text_mask { b.extend_from_slice(&v.to_le_bytes()); }
        b.extend_from_slice(&(c as u64).to_le_bytes());
        for v in &prompt.codec_ids { b.extend_from_slice(&v.to_le_bytes()); }
        for v in &prompt.codec_mask { b.extend_from_slice(&v.to_le_bytes()); }
        std::fs::write(&dump_path, &b).expect("write prompt");
        println!("dumped prompt to {dump_path}");
    }
    let mut talk_ws = libratalker::LibraTalkerWorkspace::new();
    let mut pred_ws = librapredictor::LibraPredictorWorkspace::new();
    let mut dec_ws = libradecoder::LibraDecoderWorkspace::new();

    // ---- prefill: prompt through the talker (no codes yet) ---------------
    let empty_kv_t = TensorView::from_owned(Vec::new(), vec![14, 1, 8, 0, 128]);
    let (mut h, mut logits, mut k, mut v) = talker.forward_with_workspace(
        &mut talk_ws,
        TensorView::from_owned(prompt.text_ids.clone(), vec![1, p]),
        TensorView::from_owned(prompt.text_mask.clone(), vec![1, p]),
        TensorView::from_owned(prompt.codec_ids.clone(), vec![1, c]),
        TensorView::from_owned(prompt.codec_mask.clone(), vec![1, c]),
        TensorView::from_owned(Vec::<i64>::new(), vec![1, 0, num_groups]),
        empty_kv_t.clone(),
        empty_kv_t,
    );
    let (mut h, mut logits, mut k, mut v) =
        (h.to_owned(), logits.to_owned(), k.to_owned(), v.to_owned());
    println!("✓ prefill done (h {} logits {})", h.shape.len(), logits.shape.len());
    if let Ok(p) = std::env::var("LELE_LIBRA_DUMP_PREFILL") {
        let mut b = Vec::new();
        b.extend_from_slice(&(h.data.len() as u64).to_le_bytes());
        for x in h.data.iter() { b.extend_from_slice(&x.to_le_bytes()); }
        for x in logits.data.iter() { b.extend_from_slice(&x.to_le_bytes()); }
        std::fs::write(&p, &b).expect("write prefill");
        println!("dumped prefill h/logits to {p}");
    }

    // ---- AR loop: code0 from the talker, residuals from the predictor ----
    let gen_start = std::time::Instant::now();
    let mut seen = vec![false; cfg["talker"]["vocab"].as_u64().unwrap_or(3072) as usize];
    let mut frames: Vec<i64> = Vec::new();
    let mut n_frames = 0usize;
    for f in 0..max_frames {
        let processed = first_code(&logits.data, &seen, f, &s, eos, suppressed);
        let c0 = sample(&processed, seed, f as u32, 0);
        if c0 == eos {
            break;
        }
        seen[c0] = true;
        let mut codes = vec![c0 as i64];
        let mut code = c0 as i64;
        let empty_kv_p = TensorView::from_owned(Vec::new(), vec![5, 1, 8, 0, 128]);
        let (_lg, mut pk, mut pv) = predictor.forward_with_workspace(
            &mut pred_ws,
            h.clone(),
            TensorView::from_owned(vec![code], vec![1]),
            empty_kv_p.clone(),
            empty_kv_p,
        );
        let (mut pk, mut pv) = (pk.to_owned(), pv.to_owned());
        for g in 1..num_groups {
            let (lg, nk, nv) = predictor.forward_with_workspace(
                &mut pred_ws,
                h.clone(),
                TensorView::from_owned(vec![code], vec![1]),
                pk.clone(),
                pv.clone(),
            );
            pk = nk.to_owned();
            pv = nv.to_owned();
            code = residual_code(lg.data.as_ref(), &s) as i64;
            codes.push(code);
        }
        frames.extend_from_slice(&codes);
        n_frames += 1;
        if f + 1 < max_frames {
            let (nh, nlg, nk, nv) = talker.forward_with_workspace(
                &mut talk_ws,
                TensorView::from_owned(Vec::<i64>::new(), vec![1, 0]),
                TensorView::from_owned(Vec::<f32>::new(), vec![1, 0]),
                TensorView::from_owned(Vec::<i64>::new(), vec![1, 0]),
                TensorView::from_owned(Vec::<f32>::new(), vec![1, 0]),
                TensorView::from_owned(codes.clone(), vec![1, 1, num_groups as usize]),
                k.clone(),
                v.clone(),
            );
            h = nh.to_owned();
            logits = nlg.to_owned();
            k = nk.to_owned();
            v = nv.to_owned();
        }
    }
    let gen_time = gen_start.elapsed().as_secs_f64();
    println!(
        "✓ {} frames ({}) in {:.2}s ({:.0} ms/frame)",
        n_frames,
        if n_frames == max_frames { "max" } else { "EOS" },
        gen_time,
        gen_time * 1000.0 / n_frames.max(1) as f64
    );
    if n_frames == 0 {
        println!("no frames generated");
        return;
    }

    // ---- codec decode: CHUNK frames per call, 23 carried states ---------
    let mut wav: Vec<f32> = Vec::with_capacity(n_frames * 1920);
    let dec_start = std::time::Instant::now();
    let mut st_pre = zeros(&[1, 2, 512]);
    let mut st_k = zeros(&[8, 1, 16, 71, 64]);
    let mut st_v = zeros(&[8, 1, 16, 71, 64]);
    let mut st_up0 = zeros(&[1, 6, 1024]);
    let mut st_up1 = zeros(&[1, 6, 1024]);
    let mut st_conv0 = zeros(&[1, 6, 1024]);
    let mut st_prev = [
        zeros(&[1, 1, 1536]),
        zeros(&[1, 1, 768]),
        zeros(&[1, 1, 384]),
        zeros(&[1, 1, 192]),
    ];
    let mut st_res = [
        [zeros(&[1, 6, 768]), zeros(&[1, 18, 768]), zeros(&[1, 54, 768])],
        [zeros(&[1, 6, 384]), zeros(&[1, 18, 384]), zeros(&[1, 54, 384])],
        [zeros(&[1, 6, 192]), zeros(&[1, 18, 192]), zeros(&[1, 54, 192])],
        [zeros(&[1, 6, 96]), zeros(&[1, 18, 96]), zeros(&[1, 54, 96])],
    ];
    let mut st_out = zeros(&[1, 6, 96]);

    let chunk = chunk_size();
    for start in (0..n_frames).step_by(chunk) {
        let len = chunk.min(n_frames - start);
        let mut codes = vec![0i64; len * num_groups];
        for i in 0..len {
            let src = &frames[start * num_groups..(start + len) * num_groups];
            codes[i * num_groups..(i + 1) * num_groups]
                .copy_from_slice(&src[i * num_groups..(i + 1) * num_groups]);
        }
        let (wave, n_pre, n_k, n_v, n_up0, n_up1, n_conv0, n_p0, n_p1, n_p2, n_p3, r00, r01, r02, r10, r11, r12, r20, r21, r22, r30, r31, r32, n_out) =
            decoder.forward_with_workspace(
                &mut dec_ws,
                TensorView::from_owned(codes, vec![1, len, num_groups]),
                TensorView::from_owned(vec![start as i64], vec![1]),
                st_pre.clone(),
                st_k.clone(),
                st_v.clone(),
                st_up0.clone(),
                st_up1.clone(),
                st_conv0.clone(),
                st_prev[0].clone(),
                st_prev[1].clone(),
                st_prev[2].clone(),
                st_prev[3].clone(),
                st_res[0][0].clone(),
                st_res[0][1].clone(),
                st_res[0][2].clone(),
                st_res[1][0].clone(),
                st_res[1][1].clone(),
                st_res[1][2].clone(),
                st_res[2][0].clone(),
                st_res[2][1].clone(),
                st_res[2][2].clone(),
                st_res[3][0].clone(),
                st_res[3][1].clone(),
                st_res[3][2].clone(),
                st_out.clone(),
            );
        let take = len * 1920;
        wav.extend_from_slice(&wave.data[..take.min(wave.data.len())]);
        st_pre = n_pre.to_owned();
        st_k = n_k.to_owned();
        st_v = n_v.to_owned();
        st_up0 = n_up0.to_owned();
        st_up1 = n_up1.to_owned();
        st_conv0 = n_conv0.to_owned();
        st_prev = [n_p0.to_owned(), n_p1.to_owned(), n_p2.to_owned(), n_p3.to_owned()];
        st_res[0] = [r00.to_owned(), r01.to_owned(), r02.to_owned()];
        st_res[1] = [r10.to_owned(), r11.to_owned(), r12.to_owned()];
        st_res[2] = [r20.to_owned(), r21.to_owned(), r22.to_owned()];
        st_res[3] = [r30.to_owned(), r31.to_owned(), r32.to_owned()];
        st_out = n_out.to_owned();
    }
    let dec_time = dec_start.elapsed().as_secs_f64();

    // ---- stats + WAV -----------------------------------------------------
    let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len().max(1) as f32).sqrt();
    let peak = wav.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let audio_s = n_frames as f64 * 1920.0 / 24000.0;
    let total = t0.elapsed().as_secs_f64();
    println!(
        "AUDIO n={} rms={:.4} peak={:.4} first5={:?}",
        wav.len(),
        rms,
        peak,
        &wav[..5.min(wav.len())]
    );
    println!(
        "RTF generate {:.4} | decode {:.4} | e2e {:.4} (audio {:.2}s, {:.0} MB weights, load {:.1}s)",
        gen_time / audio_s,
        dec_time / audio_s,
        total / audio_s,
        audio_s,
        blob.len() as f64 / 1e6,
        t0.elapsed().as_secs_f64() - gen_start.elapsed().as_secs_f64() - dec_start.elapsed().as_secs_f64(),
    );

    let sr = 24000u32;
    let mut w = Vec::with_capacity(wav.len() * 2 + 44);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&((wav.len() * 2 + 36) as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&sr.to_le_bytes());
    w.extend_from_slice(&(sr * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&((wav.len() * 2) as u32).to_le_bytes());
    for &sm in &wav {
        w.extend_from_slice(&((sm.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    let out = std::env::var("LELE_LIBRA_WAV").unwrap_or_else(|_| "/tmp/libra_output.wav".into());
    std::fs::write(&out, &w).expect("write wav");
    println!("wrote {out} ({} samples, {} Hz)", wav.len(), sr);
    // Env-gated codes dump for ORT parity checks (LELE_LIBRA_DUMP_CODES=path).
    if let Ok(p) = std::env::var("LELE_LIBRA_DUMP_CODES") {
        let mut b = Vec::with_capacity(8 + frames.len() * 2);
        b.extend_from_slice(&(n_frames as u64).to_le_bytes());
        for v in &frames {
            b.extend_from_slice(&(*v as i16).to_le_bytes());
        }
        std::fs::write(&p, &b).expect("write codes");
        println!("dumped codes to {p}");
    }
}
