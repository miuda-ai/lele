// Compiles the three Libra-TTS graphs into one shared weights blob.
// Shapes stay dynamic: the talker's prompt length, frame count and KV-cache
// extent all vary per run.
use lele_build::{
    compile_model, should_force_regenerate, should_skip_codegen, write_model_code,
    write_shared_weights, SharedWeights,
};
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LELE_FORCE_REGEN");
    if should_skip_codegen() {
        return;
    }
    let force = should_force_regenerate();
    let candidates = ["../../models/libra-tts/onnx", "models/libra-tts/onnx"];
    let dir = candidates
        .iter()
        .find(|p| Path::new(p).join("talker.onnx").exists())
        .expect("libra-tts onnx graphs not found");
    let dir = Path::new(dir).to_path_buf();
    let out = Path::new("src");

    // Talker -> predictor -> decoder chained over one blob: identical tensors
    // (embeddings etc.) are stored once, each graph appends only its own.
    let blob = out.join("libra_weights.bin");
    if !force && blob.exists() && out.join("libratalker.rs").exists() {
        return;
    }
    let talker = compile_model(dir.join("talker.onnx"), "LibraTalker", None).expect("compile talker");
    println!("cargo:warning=LibraTalker: {} KB code, {} MB weights", talker.code.len() / 1024, talker.weights.len() / (1024 * 1024));
    let predictor = compile_model(
        dir.join("predictor.onnx"),
        "LibraPredictor",
        Some(SharedWeights::from_result(&talker)),
    )
    .expect("compile predictor");
    println!("cargo:warning=LibraPredictor: {} KB code, {} MB blob", predictor.code.len() / 1024, predictor.weights.len() / (1024 * 1024));
    let decoder = compile_model(
        dir.join("decoder.onnx"),
        "LibraDecoder",
        Some(SharedWeights::from_result(&predictor)),
    )
    .expect("compile decoder");
    println!("cargo:warning=LibraDecoder: {} KB code, {} MB blob", decoder.code.len() / 1024, decoder.weights.len() / (1024 * 1024));

    write_model_code(out, "LibraTalker", &talker.code).expect("write talker code");
    write_model_code(out, "LibraPredictor", &predictor.code).expect("write predictor code");
    write_model_code(out, "LibraDecoder", &decoder.code).expect("write decoder code");
    let path = write_shared_weights(&blob, &decoder.weights).expect("write weights");
    println!(
        "cargo:warning=libra weights: {} ({:.0} MB) serving Talker + Predictor + Decoder",
        path.display(),
        decoder.weights.len() as f64 / 1e6
    );
}
