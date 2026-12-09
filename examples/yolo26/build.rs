// Yolo26n int8 detection graph. Pinning the 1x3x640x640 input lets the
// allocator reserve every workspace buffer up front — growing ~2 GB of
// scratch Vecs page-by-page dominated the runtime (~50% of wall time in
// kernel page-zeroing).
use lele_build::{fetch_from_hf_hub, generate_model_code_specialized, should_force_regenerate};
use std::path::Path;

fn main() -> lele_build::Result {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LELE_FORCE_REGEN");
    let force = should_force_regenerate();
    let dest = Path::new("yolo26.onnx");
    if !dest.exists() {
        fetch_from_hf_hub("onnx-community/yolo26n-ONNX", "onnx/model.onnx", Some("main"), dest)?;
    }
    let rs = Path::new("src/yolo26.rs");
    if !force && rs.exists() {
        return Ok(());
    }
    generate_model_code_specialized(
        dest,
        "Yolo26",
        Path::new("src"),
        &[],
        &[("pixel_values".to_string(), vec![1, 3, 640, 640])],
        None,
    )
}
