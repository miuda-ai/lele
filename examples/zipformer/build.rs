// Generates the zipformer classes from local ONNX files.
//
// The models live under `models/zipformer/<flavor>/` at the workspace root,
// overridable with `LELE_ZIPFORMER_MODELS`:
//
//   flavor       files                                   mode
//   streaming    sherpa-onnx-streaming-zipformer-zh-en   streaming transducer
//   nonstreaming k2fsa-zipformer-bilingual-zh-en-t       streaming transducer
//   ctc          sherpa-onnx-zipformer-ctc-zh            offline CTC
//
// `LELE_ZIPFORMER_INT8=1` compiles the `.int8.onnx` variants (the ctc repo
// ships f32 only). Missing files generate stubs with the same signatures, so
// the crate still builds without the models.
use lele_build::{generate_model_code_specialized, should_force_regenerate, should_skip_codegen};
use std::path::{Path, PathBuf};

fn model_file(class: &str, flavor: &str, int8: bool) -> String {
    if class == "ZipformerCtc" {
        return "model.onnx".to_string();
    }
    let kind = match class {
        "ZipformerEncoder" => "encoder",
        "ZipformerDecoder" => "decoder",
        _ => "joiner",
    };
    let suffix = if int8 { ".int8.onnx" } else { ".onnx" };
    format!("{kind}-epoch-99-avg-1{suffix}")
}

/// The classes the given flavor needs.
fn classes_for(flavor: &str) -> &'static [&'static str] {
    match flavor {
        "ctc" => &["ZipformerCtc"],
        _ => &["ZipformerEncoder", "ZipformerDecoder", "ZipformerJoiner"],
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LELE_ZIPFORMER_MODELS");
    println!("cargo:rerun-if-env-changed=LELE_ZIPFORMER_FLAVOR");
    println!("cargo:rerun-if-env-changed=LELE_ZIPFORMER_INT8");
    println!("cargo:rerun-if-env-changed=LELE_CHUNK_SIZE");
    println!("cargo:rerun-if-env-changed=LELE_PIN_SHAPES");
    println!("cargo:rerun-if-env-changed=LELE_W8");
    if should_skip_codegen() {
        println!("cargo:warning=Skipping model code generation (LELE_SKIP_MODEL_GEN=1)");
        return;
    }
    let force = should_force_regenerate();

    let root = std::env::var("LELE_ZIPFORMER_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../../models/zipformer"));
    let int8 = std::env::var("LELE_ZIPFORMER_INT8").ok().as_deref() == Some("1");
    let flavor = std::env::var("LELE_ZIPFORMER_FLAVOR").unwrap_or_else(|_| "streaming".into());
    let sub = match flavor.as_str() {
        "streaming" | "nonstreaming" | "ctc" => flavor.as_str(),
        other => panic!("unknown LELE_ZIPFORMER_FLAVOR {other}"),
    };
    let out_dir = Path::new("src");
    let all_classes = ["ZipformerEncoder", "ZipformerDecoder", "ZipformerJoiner", "ZipformerCtc"];
    let needed: &[&str] = classes_for(&flavor);

    // Exact input shapes the streaming flavors run with (chunk geometry is
    // fixed by the export): pinning them turns every Shape-derived chain
    // into compile-time constants and reserves the buffers statically.
    let chunk_frames = match flavor.as_str() {
        "nonstreaming" => 71usize,
        _ => 39usize,
    };
    let pins: &[(&str, Vec<usize>)] = match flavor.as_str() {
        "ctc" => &[("x", vec![1, 1, 80]), ("x_lens", vec![1])], // T stays dynamic
        _ => &[
            ("x", vec![1, chunk_frames, 80]),
            ("y", vec![1, 2]),
            ("encoder_out", vec![1, 512]),
            ("decoder_out", vec![1, 512]),
        ],
    };

    for class in all_classes.iter() {
        let rs_path = out_dir.join(format!("{}.rs", class.to_lowercase()));
        if !force && rs_path.exists() {
            continue;
        }
        if !needed.contains(class) {
            write_stub(class, &rs_path, &format!("not used by flavor {flavor}"));
            continue;
        }        let model_path = root.join(sub).join(model_file(class, &flavor, int8));
        if !model_path.exists() {
            println!(
                "cargo:warning={:?} not found; generating stub for {}",
                model_path, class
            );
            write_stub(class, &rs_path, &model_path.display().to_string());
            continue;
        }
        println!("cargo:warning=Generating {} from {:?}", class, model_path);
        let pin_enabled = std::env::var("LELE_PIN_SHAPES").ok().as_deref() != Some("0");
        // Dynamic W8 (runtime activation quantization) is opt-in via LELE_W8=1.
        // It must compile with LELE_NO_QFUSE=1: the fused "Quantized Linear"
        // pattern's qgemm tile path still mis-computes rows 1.. of a 16-row
        // activation block (row 0 is exact; per-layer checksums vs the W8
        // graph in ORT show it), while the unfused DynamicQuantizeLinear ->
        // MatMulInteger -> dequant chain is bit-verified against ORT and is
        // still 1.5x faster than f32 (RTF 0.060 vs 0.091, transcripts match
        // sherpa-onnx). AOT int8 also exists via LELE_ZIPFORMER_INT8=1.
        let w8 = std::env::var("LELE_W8").ok().as_deref() == Some("1");
        // build scripts run single-threaded before codegen, so this is sound.
        if w8 && std::env::var("LELE_NO_QFUSE").is_err() {
            // build scripts run single-threaded before codegen, so this is sound.
            #[allow(unsafe_op_in_unsafe_fn)]
            unsafe {
                std::env::set_var("LELE_NO_QFUSE", "1");
            }
        }
        let class_pins: Vec<(String, Vec<usize>)> = if pin_enabled {
            pins.iter()
                .filter(|(input, _)| graph_has_input(&model_path, *input))
                .map(|(n, s)| (n.to_string(), s.clone()))
                .collect()
        } else {
            Vec::new()
        };
        match generate_model_code_specialized(&model_path, class, out_dir, &[], &class_pins, if w8 { Some(32768) } else { None }) {
            Ok(()) => {}
            Err(e) => {
                println!("cargo:warning=Code generation for {} failed: {}", class, e);
                write_stub(class, &rs_path, &e.to_string());
            }
        }
    }
}

/// Whether the graph declares an input with this name (pins for inputs the
/// graph does not have are skipped rather than fatal).
fn graph_has_input(model_path: &Path, input: &str) -> bool {
    let file = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    match input {
        "x" | "x_lens" => true,
        "y" => file.starts_with("decoder"),
        "encoder_out" | "decoder_out" => file.starts_with("joiner"),
        _ => false,
    }
}

/// A stub carrying the same `new` / `forward` signatures as the generated
/// code, so the crate compiles without the model files (the stub panics on
/// any use).
fn write_stub(class: &str, rs_path: &Path, why: &str) {
    use std::fmt::Write;
    let mut code = String::new();
    let _ = write!(
        code,
        "// Stub: {why}\n#[allow(dead_code)]\npub struct {class}Workspace {{ _p: () }}\n\
         impl {class}Workspace {{ pub fn new() -> Self {{ Self {{ _p: () }} }} }}\n\
         #[allow(dead_code, non_snake_case)]\npub struct {class}<'a> {{ _d: &'a [u8] }}\n\
         impl<'a> {class}<'a> {{\n    pub fn new(d: &'a [u8]) -> Self {{ Self {{ _d: d }} }}\n"
        );
    let _ = write!(code, "{}", stub_forward(class));
    let _ = write!(code, "}}\n");
    std::fs::write(rs_path, code).expect("write stub");
    let bin = rs_path.with_file_name(format!(
        "{}_weights.bin",
        rs_path.file_stem().unwrap().to_string_lossy()
    ));
    std::fs::write(bin, b"").ok();
}

fn stub_forward(class: &str) -> &'static str {
    match class {
        "ZipformerEncoder" => {
            r#"    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_workspace<'w>(
        &self, _ws: &'w mut ZipformerEncoderWorkspace, x: lele::tensor::TensorView<'w>,
        l0: lele::tensor::TensorView<'w, i64>, l1: lele::tensor::TensorView<'w, i64>,
        l2: lele::tensor::TensorView<'w, i64>, l3: lele::tensor::TensorView<'w, i64>,
        l4: lele::tensor::TensorView<'w, i64>,
        a0: lele::tensor::TensorView<'w>, a1: lele::tensor::TensorView<'w>,
        a2: lele::tensor::TensorView<'w>, a3: lele::tensor::TensorView<'w>,
        a4: lele::tensor::TensorView<'w>,
        k0: lele::tensor::TensorView<'w>, k1: lele::tensor::TensorView<'w>,
        k2: lele::tensor::TensorView<'w>, k3: lele::tensor::TensorView<'w>,
        k4: lele::tensor::TensorView<'w>,
        v0: lele::tensor::TensorView<'w>, v1: lele::tensor::TensorView<'w>,
        v2: lele::tensor::TensorView<'w>, v3: lele::tensor::TensorView<'w>,
        v4: lele::tensor::TensorView<'w>,
        w0: lele::tensor::TensorView<'w>, w1: lele::tensor::TensorView<'w>,
        w2: lele::tensor::TensorView<'w>, w3: lele::tensor::TensorView<'w>,
        w4: lele::tensor::TensorView<'w>,
        c0: lele::tensor::TensorView<'w>, c1: lele::tensor::TensorView<'w>,
        c2: lele::tensor::TensorView<'w>, c3: lele::tensor::TensorView<'w>,
        c4: lele::tensor::TensorView<'w>,
        d0: lele::tensor::TensorView<'w>, d1: lele::tensor::TensorView<'w>,
        d2: lele::tensor::TensorView<'w>, d3: lele::tensor::TensorView<'w>,
        d4: lele::tensor::TensorView<'w>,
    ) -> (lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w, i64>,
          lele::tensor::TensorView<'w, i64>, lele::tensor::TensorView<'w, i64>,
          lele::tensor::TensorView<'w, i64>, lele::tensor::TensorView<'w, i64>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>,
          lele::tensor::TensorView<'w>, lele::tensor::TensorView<'w>) {
        panic!("zipformer encoder stub: model not compiled")
    }
"#
        }
        "ZipformerDecoder" => r#"    pub fn forward_with_workspace<'w>(
        &self, _ws: &'w mut ZipformerDecoderWorkspace, y: lele::tensor::TensorView<'w, i64>,
    ) -> lele::tensor::TensorView<'w> {
        panic!("zipformer decoder stub: model not compiled")
    }
"#,
        "ZipformerJoiner" => r#"    pub fn forward_with_workspace<'w>(
        &self, _ws: &'w mut ZipformerJoinerWorkspace,
        encoder_out: lele::tensor::TensorView<'w>, decoder_out: lele::tensor::TensorView<'w>,
    ) -> lele::tensor::TensorView<'w> {
        panic!("zipformer joiner stub: model not compiled")
    }
"#,
        _ => r#"    pub fn forward_with_workspace<'w>(
        &self, _ws: &'w mut ZipformerCtcWorkspace, x: lele::tensor::TensorView<'w>,
        x_lens: lele::tensor::TensorView<'w, i64>,
    ) -> lele::tensor::TensorView<'w> {
        panic!("zipformer ctc stub: model not compiled")
    }
"#,
    }
}
