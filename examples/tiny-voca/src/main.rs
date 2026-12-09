mod g2p;
mod oov;
mod tinyvoca;

use lele::tensor::TensorView;

fn main() {
    let weights = std::fs::read("examples/tiny-voca/src/tinyvoca_weights.bin")
        .or_else(|_| std::fs::read("src/tinyvoca_weights.bin"))
        .expect("weights");
    let model = tinyvoca::TinyVoca::new(&weights);
    let mut ws = tinyvoca::TinyVocaWorkspace::new();

    // Text -> phonemes via the lexicon G2P (dizione data format), padded to
    // the compiled 64 tokens: <bos> <sp>-separated phones . <eos>
    let g2p = g2p::G2p::load("models/tiny-voca/phonemizer/lexicon.tsv");
    let text = std::env::args()
        .skip(1)
        .next()
        .unwrap_or_else(|| "Hello world.".to_string());
    let (mut ids, mut stress_levels) = g2p.phonemize(&text);
    println!(
        "G2P: {:?} -> {} phones",
        text,
        ids.len().saturating_sub(2)
    );
    ids.truncate(64);
    stress_levels.truncate(64);
    let tokens: Vec<i64> = ids
        .into_iter()
        .chain(std::iter::repeat(0))
        .take(64)
        .collect();
    let stress: Vec<i64> = stress_levels
        .into_iter()
        .chain(std::iter::repeat(0))
        .take(64)
        .collect();
    let voice = TensorView::from_owned(vec![0i64], vec![1]); // F2
    let speed = TensorView::from_owned(vec![1.0f32], vec![1]);
    let pitch_shift = TensorView::from_owned(vec![0.0f32], vec![1]);
    let pitch_range = TensorView::from_owned(vec![1.0f32], vec![1]);

    let audio = model.forward_with_workspace(
        &mut ws,
        TensorView::from_owned(tokens, vec![1, 64]),
        TensorView::from_owned(stress, vec![1, 64]),
        voice,
        speed,
        pitch_shift,
        pitch_range,
    );
    let a = audio.0;
    let durations = audio.1;
    let n = a.data.len();
    let rms = (a.data.iter().map(|v| v * v).sum::<f32>() / n.max(1) as f32).sqrt();
    let peak = a.data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!(
        "AUDIO n={n} rms={rms:.6} peak={peak:.6} first5={:?}",
        &a.data[..5.min(n)]
    );
    println!(
        "DUR {:?}",
        durations.data.iter().collect::<Vec<_>>()
    );
    // Write 24 kHz mono WAV
    let sr = 24000u32;
    let mut wav = Vec::with_capacity(a.data.len() * 2 + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((a.data.len() * 2 + 36) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&((a.data.len() * 2) as u32).to_le_bytes());
    for &s in a.data.iter() {
        wav.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write("/tmp/tinyvoca_output.wav", &wav).expect("write wav");
    println!("wrote /tmp/tinyvoca_output.wav ({} samples, {} Hz)", a.data.len(), sr);
    // write raw f32 for cross-checks
    let bytes: Vec<u8> = a.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write("/tmp/tinyvoca-lele.bin", &bytes).ok();
}
