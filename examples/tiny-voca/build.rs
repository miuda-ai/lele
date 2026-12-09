// Compiles tiny-voca/onnx/model.onnx with tokens pinned to [1, 64].
use lele_build::{generate_model_code_specialized, should_force_regenerate, should_skip_codegen};
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LELE_FORCE_REGEN");
    if should_skip_codegen() {
        return;
    }
    let rs = Path::new("src/tinyvoca.rs");
    if !should_force_regenerate() && rs.exists() {
        return;
    }
    let candidates = ["../../models/tiny-voca/onnx/model.onnx", "models/tiny-voca/onnx/model.onnx"];
    let model = candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .expect("tiny-voca model.onnx not found");
    match generate_model_code_specialized(
        model,
        "TinyVoca",
        Path::new("src"),
        &[],
        &[("tokens".into(), vec![1, 64]), ("stress".into(), vec![1, 64])],
        None, // tiny model: int8 gain is negligible; W8 has a codegen issue (scale/zp bare names)
    ) {
        Ok(()) => println!("cargo:warning=tiny-voca generated"),
        Err(e) => panic!("tiny-voca codegen failed: {e}"),
    }
}
