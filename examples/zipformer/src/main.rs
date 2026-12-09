// zipformer ASR: streaming transducer (encoder/decoder/joiner) and offline
// CTC, on top of lele's AOT-generated classes and the kaldi fbank frontend.
//
//   zipformer <wav>                       # streaming transducer (f32)
//   zipformer <wav> --int8                # int8 variants
//   zipformer <wav> --flavor nonstreaming # the k2fsa-zipformer-bilingual-zh-en-t model
//   zipformer <wav> --flavor ctc          # offline CTC model
mod audio;
mod zipformerdecoder;
mod zipformerencoder;
mod zipformerjoiner;

mod zipformerctc;
use audio::WavReader;
use lele::features::{KaldiFbank, KaldiFbankConfig};
use lele::tensor::{IntoLogits, TensorView};
use std::time::Instant;

/// Everything that differs between the two streaming transducer exports.
struct StreamingSpec {
    /// Frames per encoder chunk: the fixed `T` of the graph's `x`.
    chunk_frames: usize,
    /// Feature frames decoded per chunk (metadata `decode_chunk_len`); the
    /// encoder emits `decode_chunk_len / 4` subsampled frames per chunk.
    decode_chunk: usize,
    /// Rows of the per-layer caches (`num_encoder_layers` metadata), e.g.
    /// `[2, 4, 3, 2, 4]`.
    stacks: [usize; 5],
    /// Per-layer attention cache lengths (`left_context_len` metadata).
    left_context: [usize; 5],
    enc_dim: usize,
    attn_dim: usize,
    conv_cache: usize,
    context_size: usize,
    vocab_size: usize,
}

const STREAMING_2023: StreamingSpec = StreamingSpec {
    chunk_frames: 39,
    decode_chunk: 32,
    stacks: [2, 4, 3, 2, 4],
    left_context: [64, 32, 16, 8, 32],
    enc_dim: 384,
    attn_dim: 192,
    conv_cache: 30,
    context_size: 2,
    vocab_size: 6254,
};

const NONSTREAMING_T: StreamingSpec = StreamingSpec {
    chunk_frames: 71,
    decode_chunk: 64,
    stacks: [2, 2, 2, 2, 2],
    left_context: [128, 64, 32, 16, 64],
    enc_dim: 256,
    attn_dim: 192,
    conv_cache: 30,
    context_size: 2,
    vocab_size: 6254,
};

/// The `tokens.txt` of the k2 exports: one `<token> <id>` per line.
fn load_tokens(path: &str) -> Vec<String> {
    let text = std::fs::read_to_string(path).expect("tokens.txt");
    let mut tokens = vec![String::new()];
    for line in text.lines() {
        let (tok, id) = line
            .rsplit_once(' ')
            .unwrap_or_else(|| panic!("bad tokens.txt line: {line}"));
        let id: usize = id.parse().expect("bad token id");
        if tokens.len() <= id {
            tokens.resize(id + 1, String::new());
        }
        tokens[id] = tok.to_string();
    }
    tokens
}

/// The 35 encoder cache tensors of one chunk transition. `lens` holds the
/// five int64 `cached_len` tensors, `rest` the thirty float ones, in the
/// layer-major order the generated `forward` takes them: avg, key, val,
/// val2, conv1, conv2 — six per layer... five groups of five: avg×5, key×5,
/// val×5, val2×5, conv1×5, conv2×5.
struct States {
    lens: Vec<TensorView<'static, i64>>,
    rest: Vec<TensorView<'static>>,
}

/// All zeros, as sherpa-onnx's `GetEncoderInitStates` does.
fn init_states(spec: &StreamingSpec) -> States {
    let mut lens = Vec::with_capacity(5);
    let mut rest = Vec::with_capacity(30);
    for i in 0..5 {
        let rows = spec.stacks[i];
        lens.push(TensorView::from_owned(vec![0i64; rows], vec![rows, 1]));
    }
    // avg, then key, val, val2 — the last two at half the attention dim.
    for i in 0..5 {
        rest.push(TensorView::from_owned(
            vec![0.0f32; spec.stacks[i] * spec.enc_dim],
            vec![spec.stacks[i], 1, spec.enc_dim],
        ));
    }
    for key in 0..3 {
        for i in 0..5 {
            let (rows, lc) = (spec.stacks[i], spec.left_context[i]);
            let dim = if key == 0 {
                spec.attn_dim
            } else {
                spec.attn_dim / 2
            };
            rest.push(TensorView::from_owned(
                vec![0.0f32; rows * lc * dim],
                vec![rows, lc, 1, dim],
            ));
        }
    }
    // conv1, conv2.
    for _conv in 0..2 {
        for i in 0..5 {
            let rows = spec.stacks[i];
            rest.push(TensorView::from_owned(
                vec![0.0f32; rows * spec.enc_dim * spec.conv_cache],
                vec![rows, 1, spec.enc_dim, spec.conv_cache],
            ));
        }
    }
    States { lens, rest }
}

/// The generated weights blob: `src/<name>_weights.bin` under the workspace
/// root, or under the example dir when run from there.
fn read_weights(name: &str) -> Vec<u8> {
    std::fs::read(format!("examples/zipformer/src/{name}_weights.bin"))
        .or_else(|_| std::fs::read(format!("src/{name}_weights.bin")))
        .expect("weights blob (build the example with the model present)")
}

fn run_streaming(spec: &StreamingSpec, wav: &str, dir: &str, int8: bool) -> String {
    let encoder_weights = read_weights("zipformerencoder");
    let decoder_weights = read_weights("zipformerdecoder");
    let joiner_weights = read_weights("zipformerjoiner");
    let encoder = zipformerencoder::ZipformerEncoder::new(&encoder_weights);
    let decoder = zipformerdecoder::ZipformerDecoder::new(&decoder_weights);
    let joiner = zipformerjoiner::ZipformerJoiner::new(&joiner_weights);
    let mut enc_ws = zipformerencoder::ZipformerEncoderWorkspace::new();
    let mut dec_ws = zipformerdecoder::ZipformerDecoderWorkspace::new();
    let mut join_ws = zipformerjoiner::ZipformerJoinerWorkspace::new();

    let tokens = load_tokens(&format!("{dir}/tokens.txt"));
    let (mut pcm, sample_rate) = WavReader::load(wav).expect("wav");
    assert_eq!(sample_rate, 16000, "the model expects 16 kHz audio");
    // sherpa-onnx's streaming usage pads 0.66 s of silence so the final real
    // frames land in a full chunk; the leftover silence itself stays undecoded.
    pcm.resize(pcm.len() + 16000 * 66 / 100, 0.0);

    let fbank_start = Instant::now();
    let feats = KaldiFbank::new(KaldiFbankConfig::default()).compute(&pcm);
    let frames = feats.size(0);
    println!(
        "features: {} frames ({:?}), {:.1} ms",
        frames,
        feats.shape,
        fbank_start.elapsed().as_secs_f64() * 1000.0
    );

    let chunk = spec.chunk_frames;
    let shift = spec.decode_chunk;
    let blank: i64 = 0;
    let mut states = init_states(spec);
    let mut context: Vec<i64> = vec![blank; spec.context_size];
    // The stateless decoder only sees the last two emitted tokens, so its
    // output is reusable until a token fires (sherpa-onnx caches it the same
    // way); measured ~1% on these wavs — the decoder only ever gathers two
    // embedding rows and one 512x512 linear per call.
    let mut cached_context: Option<(Vec<i64>, TensorView<'static>)> = None;
    let mut emitted: Vec<usize> = Vec::new();
    let mut processed = 0usize;

    // Env-gated dump of the FIRST chunk's encoder input for ORT layer parity.
    let dump_x: Option<String> = std::env::var("LELE_ZIP_DUMP_X").ok();
    {
        let chunk0_w = spec.chunk_frames;
        let mut x0 = Vec::with_capacity(chunk0_w * 80);
        for f in 0..chunk0_w {
            let src = 0 + f;
            x0.extend_from_slice(&feats.data[src * 80..src * 80 + 80]);
        }
        if let Some(p) = &dump_x {
            let mut b = Vec::new();
            b.extend_from_slice(&(1u32).to_le_bytes());
            b.extend_from_slice(&(chunk0_w as u32).to_le_bytes());
            b.extend_from_slice(&(80u32).to_le_bytes());
            for v in &x0 { b.extend_from_slice(&v.to_le_bytes()); }
            std::fs::write(p, &b).expect("write x");
            println!("dumped chunk-0 encoder input to {p}");
        }
    }

    let enc_start = Instant::now();
    let mut chunks = 0usize;
    // sherpa-onnx's `IsReady` + `ChunkShift`: a chunk of `chunk` frames starts
    // at `processed` only while more than a full chunk remains, and the next
    // chunk advances by the decode length, re-reading the last `chunk - shift`
    // frames with the fresh left context.
    while processed + chunk < frames {
        let mut x = Vec::with_capacity(chunk * 80);
        for f in 0..chunk {
            let src = processed + f;
            x.extend_from_slice(&feats.data[src * 80..src * 80 + 80]);
        }
        let x = TensorView::from_owned(x, vec![1, chunk, 80]);

        let (encoder_out, new_states) = encoder_forward(&encoder, &mut enc_ws, x, &mut states);
        chunks += 1;
        states = new_states;
        if chunks <= 12 {
            let lens: Vec<i64> = states
                .lens
                .iter()
                .map(|t| *t.data.first().unwrap_or(&-1))
                .collect();
            println!("chunk {chunks}: cached_len = {lens:?}");
        }

        let out_frames = encoder_out.size(1);
        let dim = encoder_out.size(2);
        for t in 0..out_frames {
            // Greedy transducer search: emit tokens until the joiner says
            // blank, updating the stateless decoder's two-token context.
            loop {
                let decoder_out = if cached_context
                        .as_ref()
                        .is_some_and(|(c, _)| *c == context)
                {
                    TensorView::new(
                        cached_context.as_ref().unwrap().1.data.as_ref(),
                        cached_context.as_ref().unwrap().1.shape.as_ref(),
                    )
                } else {
                    let y = TensorView::from_owned(context.clone(), vec![1, spec.context_size]);
                    let out = decoder.forward_with_workspace(&mut dec_ws, y);
                    cached_context = Some((context.clone(), out.to_owned()));
                    TensorView::new(
                        &cached_context.as_ref().unwrap().1.data,
                        &cached_context.as_ref().unwrap().1.shape,
                    )
                };
                let frame_shape = [1usize, dim];
                let enc_frame = TensorView::new(
                    &encoder_out.data[t * dim..t * dim + dim],
                    &frame_shape,
                );
                let logits = joiner
                    .forward_with_workspace(&mut join_ws, enc_frame, decoder_out)
                    .into_logits();
                let best = argmax(&logits);
                if best == blank as usize {
                    break;
                }
                emitted.push(best);
                context.remove(0);
                context.push(best as i64);
            }
        }
        processed += shift;
    }
    let enc_elapsed = enc_start.elapsed();
    let audio_sec = pcm.len() as f64 / 16000.0;
    println!(
        "{} chunks, encoder+decode {:?} (RTF {:.4})",
        chunks,
        enc_elapsed,
        enc_elapsed.as_secs_f64() / audio_sec
    );

    emitted
        .iter()
        .map(|&id| tokens[id].as_str())
        .collect::<Vec<_>>()
        .join("")
        .replace('▁', " ")
}

/// Calls the generated encoder, passing the 35 cached tensors in order and
/// taking back the 35 updated ones as owned tensors for the next chunk.
fn encoder_forward<'w>(
    encoder: &zipformerencoder::ZipformerEncoder,
    ws: &'w mut zipformerencoder::ZipformerEncoderWorkspace,
    x: TensorView<'w>,
    states: &mut States,
) -> (TensorView<'w>, States) {
    let (l, r) = (&states.lens, &states.rest);
    let out = encoder.forward_with_workspace(
        ws, x,
        l[0].clone(), l[1].clone(), l[2].clone(), l[3].clone(), l[4].clone(),
        r[0].clone(), r[1].clone(), r[2].clone(), r[3].clone(), r[4].clone(),
        r[5].clone(), r[6].clone(), r[7].clone(), r[8].clone(), r[9].clone(),
        r[10].clone(), r[11].clone(), r[12].clone(), r[13].clone(), r[14].clone(),
        r[15].clone(), r[16].clone(), r[17].clone(), r[18].clone(), r[19].clone(),
        r[20].clone(), r[21].clone(), r[22].clone(), r[23].clone(), r[24].clone(),
        r[25].clone(), r[26].clone(), r[27].clone(), r[28].clone(), r[29].clone(),
    );
    let (enc_out, n0, n1, n2, n3, n4, a0, a1, a2, a3, a4, k0, k1, k2, k3, k4, v0, v1, v2, v3, v4, w0, w1, w2, w3, w4, c0, c1, c2, c3, c4, d0, d1, d2, d3, d4) = out;
    if std::env::var("LELE_ZIP_DBG").is_ok() {
        let s: f32 = enc_out.data.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mean = enc_out.data.iter().sum::<f32>() / enc_out.data.len() as f32;
        eprintln!(
            "[dbg] enc_out n={} sum_sq={:.4} mean={:.5} first5={:?}",
            enc_out.data.len(),
            s,
            mean,
            &enc_out.data[..enc_out.data.len().min(5)]
        );
    }

    let states = States {
        lens: vec![n0.to_owned(), n1.to_owned(), n2.to_owned(), n3.to_owned(), n4.to_owned()],
        rest: vec![
            a0.to_owned(), a1.to_owned(), a2.to_owned(), a3.to_owned(), a4.to_owned(),
            k0.to_owned(), k1.to_owned(), k2.to_owned(), k3.to_owned(), k4.to_owned(),
            v0.to_owned(), v1.to_owned(), v2.to_owned(), v3.to_owned(), v4.to_owned(),
            w0.to_owned(), w1.to_owned(), w2.to_owned(), w3.to_owned(), w4.to_owned(),
            c0.to_owned(), c1.to_owned(), c2.to_owned(), c3.to_owned(), c4.to_owned(),
            d0.to_owned(), d1.to_owned(), d2.to_owned(), d3.to_owned(), d4.to_owned(),
        ],
    };
    (enc_out, states)
}

fn argmax(logits: &TensorView) -> usize {
    let (mut best, mut best_v) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.data.iter().enumerate() {
        if v > best_v {
            best = i;
            best_v = v;
        }
    }
    best
}

fn run_ctc(wav: &str, dir: &str) -> String {
    let weights = read_weights("zipformerctc");
    let model = zipformerctc::ZipformerCtc::new(&weights);
    let mut ws = zipformerctc::ZipformerCtcWorkspace::new();
    let tokens = load_tokens(&format!("{dir}/tokens.txt"));
    let (pcm, sample_rate) = WavReader::load(wav).expect("wav");
    assert_eq!(sample_rate, 16000, "the model expects 16 kHz audio");

    let feats = KaldiFbank::new(KaldiFbankConfig::default()).compute(&pcm);
    let frames = feats.size(0);
    let x = TensorView::from_owned(feats.data.to_vec(), vec![1, frames, 80]);
    let x_lens = TensorView::from_owned(vec![frames as i64], vec![1]);

    let start = Instant::now();
    let logits = model
        .forward_with_workspace(&mut ws, x, x_lens)
        .into_logits();
    let out_frames = logits.size(0);
    let vocab = logits.size(1);

    let blank: usize = 0;
    let mut text = String::new();
    let mut prev = blank;
    let shape = [vocab];
    for t in 0..out_frames {
        let row = TensorView::new(&logits.data[t * vocab..t * vocab + vocab], &shape);
        let best = argmax(&row);
        if best != blank && best != prev {
            text.push_str(&tokens[best]);
        }
        prev = best;
    }
    println!(
        "ctc: {} out frames, {:?}",
        out_frames,
        start.elapsed()
    );
    text
}

fn main() {
    let mut args = std::env::args().skip(1);
    let wav = args.next().unwrap_or_else(|| {
        eprintln!("usage: zipformer <wav> [--flavor streaming|nonstreaming|ctc] [--int8] [--dir DIR]");
        std::process::exit(1);
    });
    let mut flavor = "streaming".to_string();
    let mut int8 = false;
    let mut dir = None;
    let mut it = args;
    while let Some(a) = it.next() {
        match a.as_str() {
            "--flavor" => flavor = it.next().expect("--flavor VALUE"),
            "--int8" => int8 = true,
            "--dir" => dir = Some(it.next().expect("--dir DIR")),
            other => panic!("unknown arg {other}"),
        }
    }
    let dir = dir.unwrap_or_else(|| match flavor.as_str() {
        "ctc" => "models/zipformer/ctc".to_string(),
        other => format!("models/zipformer/{other}"),
    });

    let start = Instant::now();
    // LELE_BENCH_REPEAT=N runs the whole recognition N times so profiles
    // capture the steady-state model phase instead of startup.
    let repeat: usize = std::env::var("LELE_BENCH_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut text = String::new();
    for _ in 0..repeat {
        text = if flavor == "ctc" {
        run_ctc(&wav, &dir)
    } else {
        let spec = match flavor.as_str() {
            "nonstreaming" => &NONSTREAMING_T,
            _ => &STREAMING_2023,
        };
        run_streaming(spec, &wav, &dir, int8)
        };
    }
    println!("\n=== transcript ===\n{text}");
    println!("\ntotal {:?} (including weights loading)", start.elapsed());
}
