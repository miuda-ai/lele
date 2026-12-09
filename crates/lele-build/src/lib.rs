use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// What a build script fails with.
///
/// `Debug` prints the message alone, so a `main` that returns this reports
/// `Error: <message>` rather than a quoted string or a struct dump.
pub struct Error(pub String);

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

impl From<toml::de::Error> for Error {
    fn from(e: toml::de::Error) -> Self {
        Error(e.to_string())
    }
}

impl From<ureq::Error> for Error {
    fn from(e: ureq::Error) -> Self {
        Error(e.to_string())
    }
}

impl From<Box<dyn std::error::Error>> for Error {
    fn from(e: Box<dyn std::error::Error>) -> Self {
        Error(e.to_string())
    }
}

impl From<lele::model::ModelError> for Error {
    fn from(e: lele::model::ModelError) -> Self {
        Error(e.to_string())
    }
}







pub type Result<T = (), E = Error> = std::result::Result<T, E>;

pub mod config {
    use serde::{Deserialize, Serialize};
    use std::path::Path;

    #[derive(Debug, Deserialize, Serialize)]
    pub struct ModelConfig {
        pub model: ModelSource,
        pub codegen: CodeGenConfig,
    }

    #[derive(Debug, Deserialize, Serialize)]
    #[serde(tag = "source")]
    pub enum ModelSource {
        #[serde(rename = "hf-hub")]
        HuggingFaceHub {
            repo: String,
            #[serde(default)]
            revision: Option<String>,
            files: Vec<HfFileSpec>,
        },
        #[serde(rename = "url")]
        Url { files: Vec<UrlFileSpec> },
        #[serde(rename = "local")]
        Local {
            #[serde(default)]
            files: Vec<FileSpec>,
        },
    }

    #[derive(Debug, Deserialize, Serialize, Clone)]
    pub struct FileSpec {
        pub path: String,
        #[serde(default)]
        pub dest: Option<String>,
    }

    #[derive(Debug, Deserialize, Serialize, Clone)]
    pub struct HfFileSpec {
        pub file: String,
        #[serde(default)]
        pub dest: Option<String>,
    }

    #[derive(Debug, Deserialize, Serialize, Clone)]
    pub struct UrlFileSpec {
        pub url: String,
        pub dest: String,
    }

    #[derive(Debug, Deserialize, Serialize)]
    pub struct CodeGenConfig {
        pub class_name: String,
        #[serde(default)]
        pub model_file: Option<String>,
        #[serde(default)]
        pub custom_methods: Vec<String>,
    }

    impl ModelConfig {
        pub fn load(path: impl AsRef<Path>) -> super::Result<Self> {
            let content = std::fs::read_to_string(path)?;
            Ok(toml::from_str(&content)?)
        }
    }
}

/// Download model from Hugging Face Hub using HF_ENDPOINT (mirror) and caching.
pub fn download_from_hf_hub(
    repo: &str,
    file: &str,
    revision: Option<&str>,
    cache_dir: Option<&Path>,
) -> Result<PathBuf> {
    let base =
        std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".to_string());
    if std::env::var("HF_ENDPOINT").is_ok() {
        println!("cargo:warning=Using HF mirror: {}", base);
    }

    let base = base.trim_end_matches('/');
    let rev = revision.unwrap_or("main");
    let url = format!("{}/{}/resolve/{}/{}", base, repo, rev, file);

    let cache_root = cache_dir
        .map(|p| p.to_path_buf())
        .unwrap_or_else(get_model_cache_dir);
    let cache_path = cache_root.join(repo).join(rev).join(file);

    if cache_path.exists() {
        return Ok(cache_path);
    }

    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }

    download_from_url(&url, &cache_path)
}

/// Download file from URL
pub fn download_from_url(url: &str, dest: &Path) -> Result<PathBuf> {
    println!("cargo:warning=Downloading from URL: {}", url);

    let config = ureq::config::Config::builder()
        .timeout_global(Some(std::time::Duration::from_secs(1200)))
        .build();
    let agent = ureq::Agent::new_with_config(config);
    let response = agent.get(url).call()?;

    println!("cargo:warning=Response status: {}", response.status());
    if !response.status().is_success() {
        return Err(Error(format!("Download failed with status: {}", response.status())));
    }

    let content_len = response
        .headers()
        .get("content-length")
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    if let Some(len) = content_len {
        println!("cargo:warning=Downloading {} bytes...", len);
    }

    let mut file = File::create(dest)?;
    let mut reader = response.into_body().into_reader();
    std::io::copy(&mut reader, &mut file)?;

    println!("cargo:warning=Downloaded to: {}", dest.display());
    Ok(dest.to_path_buf())
}

/// Get model cache directory
pub fn get_model_cache_dir() -> PathBuf {
    if let Ok(cache_dir) = std::env::var("LELE_MODEL_CACHE") {
        PathBuf::from(cache_dir)
    } else {
        let target_dir = std::env::var("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
                PathBuf::from(manifest_dir).join("../../target")
            });
        target_dir.join("lele_cache/models")
    }
}

/// Generate Rust code and binary weights from ONNX model
pub fn generate_model_code(
    model_path: impl AsRef<Path>,
    class_name: &str,
    output_dir: impl AsRef<Path>,
) -> Result<()> {
    generate_model_code_with_methods(model_path, class_name, output_dir, &[])
}

/// [`generate_model_code`] with custom methods emitted into the class.
pub fn generate_model_code_with_methods(
    model_path: impl AsRef<Path>,
    class_name: &str,
    output_dir: impl AsRef<Path>,
    custom_methods: &[String],
) -> Result<()> {
    generate_model_code_specialized(
        model_path,
        class_name,
        output_dir,
        custom_methods,
        &[],
        None,
    )
}

/// Like [`generate_model_code`], but pins inputs to exact static shapes
/// (name → shape): their `dim_param`s become concrete, Shape-derived chains
/// fold at compile time, and the generated `forward` asserts the shape.
pub fn generate_model_code_specialized(
    model_path: impl AsRef<Path>,
    class_name: &str,
    output_dir: impl AsRef<Path>,
    _custom_methods: &[String],
    input_shapes: &[(String, Vec<usize>)],
    weight_quantize_min_elements: Option<usize>,
) -> Result<()> {
    use lele::compiler::Compiler;
    use lele::model::OnnxModel;

    let model = OnnxModel::load(model_path.as_ref())?;
    let graph = model.graph().ok_or_else(|| Error("Missing graph in ONNX model".to_string()))?;

    // Only pin inputs the graph actually declares: a pin for an absent input
    // is a caller convenience (one shared pin list for a model family), not
    // an error.
    let declared: Vec<String> = graph
        .input
        .iter()
        .map(|i| i.name.clone())
        .collect();
    let mut compiler = Compiler::new()
        .with_name(class_name)
        .with_default_optimizations();
    for (name, shape) in input_shapes {
        if declared.contains(name) {
            compiler = compiler.with_input_shape(name, shape);
        }
    }
    if let Some(min_elements) = weight_quantize_min_elements {
        compiler = compiler.with_weight_quantize(min_elements);
    }

    let result = compiler.compile(graph).map_err(|e| Error(e.to_string()))?;

    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)?;

    // Write weights binary
    let weights_filename = format!("{}_weights.bin", class_name.to_lowercase());
    let bin_path = output_dir.join(&weights_filename);
    let mut bin_file = std::io::BufWriter::new(File::create(&bin_path)?);
    bin_file.write_all(&result.weights)?;
    bin_file.flush()?;

    // Write generated Rust code
    let rs_filename = format!("{}.rs", class_name.to_lowercase());
    let rs_path = output_dir.join(&rs_filename);
    let mut rs_file = std::io::BufWriter::new(File::create(&rs_path)?);
    rs_file.write_all(result.code.as_bytes())?;
    rs_file.flush()?;

    Ok(())
}

/// Generate a stub implementation when model download or generation fails
pub fn generate_stub(
    class_name: &str,
    output_dir: impl AsRef<Path>,
    error_msg: &str,
) -> Result<()> {
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)?;

    let rs_filename = format!("{}.rs", class_name.to_lowercase());
    let rs_path = output_dir.join(&rs_filename);

    let stub_code = format!(
        r#"// Auto-generated stub (model generation failed)
// Error: {}

#[allow(dead_code)]
pub struct {}<'a> {{
    _marker: std::marker::PhantomData<&'a ()>,
}}

#[allow(dead_code)]
impl<'a> {}<'a> {{
    pub fn new(_weights: &'a [u8]) -> Self {{
        panic!("Model is not available: {}")
    }}
}}
"#,
        error_msg, class_name, class_name, error_msg
    );

    fs::write(rs_path, stub_code)?;

    // Create empty weights file
    let weights_filename = format!("{}_weights.bin", class_name.to_lowercase());
    let bin_path = output_dir.join(&weights_filename);
    fs::write(bin_path, &[])?;

    Ok(())
}

/// Check if code generation should be skipped
pub fn should_skip_codegen() -> bool {
    println!("cargo:rerun-if-env-changed=LELE_SKIP_MODEL_GEN");
    std::env::var("LELE_SKIP_MODEL_GEN")
        .map(|v| v == "1" || v.to_lowercase() == "true")
        .unwrap_or(false)
}

/// Check if code should be forcefully regenerated
pub fn should_force_regenerate() -> bool {
    println!("cargo:rerun-if-env-changed=LELE_FORCE_REGENERATE");
    println!("cargo:rerun-if-env-changed=LELE_FORCE_REGEN");
    std::env::var("LELE_FORCE_REGENERATE")
        .or_else(|_| std::env::var("LELE_FORCE_REGEN"))
        .map(|v| v == "1" || v.to_lowercase() == "true")
        .unwrap_or(false)
}

/// Check if generated files already exist and are up to date
pub fn need_regenerate(
    class_name: &str,
    output_dir: impl AsRef<Path>,
    model_config_path: impl AsRef<Path>,
) -> bool {
    need_regenerate_with_model(class_name, output_dir, model_config_path, None)
}

/// Check if generated files already exist and are up to date, with optional model file path
pub fn need_regenerate_with_model(
    class_name: &str,
    output_dir: impl AsRef<Path>,
    model_config_path: impl AsRef<Path>,
    model_file_path: Option<&Path>,
) -> bool {
    if should_force_regenerate() {
        return true;
    }

    let output_dir = output_dir.as_ref();
    let rs_filename = format!("{}.rs", class_name.to_lowercase());
    let weights_filename = format!("{}_weights.bin", class_name.to_lowercase());

    let rs_path = output_dir.join(&rs_filename);
    let bin_path = output_dir.join(&weights_filename);

    println!(
        "cargo:warning=Checking if regeneration needed for {}",
        class_name
    );
    println!(
        "cargo:warning=rs_path: {:?} (exists: {}) abs: {:?}",
        rs_path,
        rs_path.exists(),
        fs::canonicalize(&rs_path).ok()
    );
    println!(
        "cargo:warning=bin_path: {:?} (exists: {}) abs: {:?}",
        bin_path,
        bin_path.exists(),
        fs::canonicalize(&bin_path).ok()
    );

    if !rs_path.exists() || !bin_path.exists() {
        println!("cargo:warning=File(s) missing, need regenerate");
        return true;
    }

    let rs_meta = match fs::metadata(&rs_path).and_then(|m| m.modified()) {
        Ok(t) => t,
        Err(_) => return true,
    };

    // Emit cargo:rerun-if-changed and check modification time for all source files
    let sources: Vec<&Path> = if let Some(mfp) = model_file_path {
        vec![model_config_path.as_ref(), mfp]
    } else {
        vec![model_config_path.as_ref()]
    };
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
        if let Ok(src_time) = fs::metadata(src).and_then(|m| m.modified()) {
            if src_time > rs_meta {
                println!("cargo:warning=Source file {:?} is newer than generated code, need regenerate", src);
                return true;
            }
        }
    }

    false
}

// ------------------------------------------------------------------------------------------------
// Compatibility API for the newer example build scripts (build_model /
// build_models / fetch_from_hf_hub), on top of the primitives above.

/// Fetches every file of a model source into the current directory (hf-hub
/// files go through the on-disk cache; existing files are left alone).
pub fn fetch_model_files(source: &config::ModelSource, dest: &Path) -> Result<()> {
    match source {
        config::ModelSource::HuggingFaceHub { repo, revision, files } => {
            for f in files {
                let dest_path = Path::new(f.dest.as_deref().unwrap_or(f.file.as_str()));
                if dest_path.exists() {
                    continue;
                }
                if let Some(parent) = dest_path.parent() {
                    fs::create_dir_all(parent).map_err(|e| Error(format!("mkdir: {e}")))?;
                }
                let cached = download_from_hf_hub(repo, &f.file, revision.as_deref(), Some(&get_model_cache_dir()))
                    ?;
                fs::copy(&cached, dest_path)
                    .map_err(|e| Error(format!("copy {} → {}: {e}", cached.display(), dest_path.display())))?;
            }
        }
        config::ModelSource::Url { files } => {
            for f in files {
                let dest_path = Path::new(&f.dest);
                if dest_path.exists() {
                    continue;
                }
                if let Some(parent) = dest_path.parent() {
                    fs::create_dir_all(parent).map_err(|e| Error(format!("mkdir: {e}")))?;
                }
                download_from_url(&f.url, dest_path)?;
            }
        }
        config::ModelSource::Local { files } => {
            for f in files {
                if !Path::new(&f.path).exists() {
                    return Err(Error(format!("local model file {} not found", f.path)));
                }
            }
        }
    }
    Ok(())
}

fn fetch_for_codegen(
    source: &config::ModelSource,
    model_toml_dir: &Path,
    model_file: &str,
    class_name: &str,
    output_dir: &Path,
) -> Result<()> {
    match source {
        config::ModelSource::Local { files } => {
            for f in files {
                if !Path::new(&f.path).exists() {
                    generate_stub(class_name, output_dir, &format!("model file {} not found", f.path))?;
                    return Ok(());
                }
            }
        }
        other => fetch_model_files(other, model_toml_dir)?,
    }
    if !Path::new(model_file).exists() {
        generate_stub(class_name, output_dir, &format!("model file {model_file} not found"))?;
    }
    Ok(())
}

/// Builds one model from a `model.toml`: fetches its files and compiles
/// `codegen.model_file` into `codegen.class_name`.
pub fn build_model(model_toml: &str, output_dir: &str) -> Result<()> {
    println!("cargo:rerun-if-changed={}", model_toml);
    println!("cargo:rerun-if-env-changed=LELE_FORCE_REGEN");
    let config = config::ModelConfig::load(model_toml)?;
    let model_file = config
        .codegen
        .model_file
        .clone()
        .unwrap_or_else(|| "model.onnx".to_string());
    let dir = Path::new(model_toml).parent().unwrap_or(Path::new("."));
    fetch_for_codegen(&config.model, dir, &model_file, &config.codegen.class_name, Path::new(output_dir))?;
    if !Path::new(&model_file).exists() {
        return Ok(()); // stub already written
    }
    generate_model_code_with_methods(
        Path::new(&model_file),
        &config.codegen.class_name,
        Path::new(output_dir),
        &config.codegen.custom_methods,
    )
    .map_err(|e| Error(e.to_string()))
}

/// Fetches the `[model]` section once, then compiles several classes, one
/// per `(model_file, class_name)` pair.
pub fn build_models(model_toml: &str, output_dir: &str, models: &[(&str, &str)]) -> Result<()> {
    let config = config::ModelConfig::load(model_toml)?;
    let dir = Path::new(model_toml).parent().unwrap_or(Path::new("."));
    fetch_model_files(&config.model, dir)?;
    for (file, class) in models {
        if !Path::new(file).exists() {
            generate_stub(class, Path::new(output_dir), &format!("model file {file} not found"))?;
            continue;
        }
        generate_model_code_with_methods(
            Path::new(file),
            class,
            Path::new(output_dir),
            &config.codegen.custom_methods,
        )
        ?;
    }
    Ok(())
}

/// Downloads one file from a Hugging Face repo to `dest` (through the cache).
pub fn fetch_from_hf_hub(
    repo: &str,
    file: &str,
    revision: Option<&str>,
    dest: impl AsRef<Path>,
) -> Result<()> {
    let dest = dest.as_ref();
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| Error(format!("mkdir: {e}")))?;
    }
    let cached = download_from_hf_hub(repo, file, revision, Some(&get_model_cache_dir()))
        ?;
    if cached != dest.to_path_buf() {
        fs::copy(&cached, dest).map_err(|e| Error(format!("copy failed: {e}")))?;
    }
    Ok(())
}

/// A compiled model: generated code plus its weights blob and content index.
pub struct CompiledModel {
    pub code: String,
    pub weights: Vec<u8>,
    pub content_hashes: std::collections::HashMap<u64, (usize, usize)>,
}

/// Weight-sharing handle: seeds a second compilation with a first model's
/// blob so identical tensors reuse bytes.
pub struct SharedWeights {
    pub blob: Vec<u8>,
    pub content_hashes: std::collections::HashMap<u64, (usize, usize)>,
}

impl SharedWeights {
    pub fn from_result(result: &CompiledModel) -> Self {
        Self {
            blob: result.weights.clone(),
            content_hashes: result.content_hashes.clone(),
        }
    }
}

/// Compiles `model_path` into `class_name`, optionally appending to a shared
/// weights blob. Returns the code and the (possibly extended) blob.
pub fn compile_model(
    model_path: impl AsRef<Path>,
    class_name: &str,
    shared: Option<SharedWeights>,
) -> Result<CompiledModel> {
    compile_model_with(model_path, class_name, shared, None)
}

/// [`compile_model`] with compile-time weight quantization of large matmuls.
pub fn compile_model_with(
    model_path: impl AsRef<Path>,
    class_name: &str,
    shared: Option<SharedWeights>,
    weight_quantize_min_elements: Option<usize>,
) -> Result<CompiledModel> {
    use lele::compiler::Compiler;
    use lele::model::OnnxModel;

    let model = OnnxModel::load(model_path.as_ref()).map_err(|e| Error(e.to_string()))?;
    let graph = model.graph().ok_or_else(|| Error("Missing graph in ONNX model".to_string()))?;

    let mut compiler = Compiler::new()
        .with_name(class_name)
        .with_default_optimizations();
    if let Some(min_elements) = weight_quantize_min_elements {
        compiler = compiler.with_weight_quantize(min_elements);
    }
    if let Some(sw) = shared {
        compiler = compiler.with_shared_weights(lele::compiler::SharedWeights {
            blob: sw.blob,
            content_hashes: sw.content_hashes,
        });
    }

    let result = compiler.compile(graph).map_err(|e| Error(e.to_string()))?;
    Ok(CompiledModel {
        code: result.code,
        weights: result.weights,
        content_hashes: result.content_hashes,
    })
}

/// Writes generated code to `<output_dir>/<class_name lowercased>.rs`.
pub fn write_model_code(
    output_dir: impl AsRef<Path>,
    class_name: &str,
    code: &str,
) -> Result<()> {
    let path = output_dir.as_ref().join(format!("{}.rs", class_name.to_lowercase()));
    fs::write(&path, code).map_err(|e| Error(format!("write {}: {e}", path.display())))
}

/// Writes a shared weights blob and returns its path.
pub fn write_shared_weights(
    path: impl AsRef<Path>,
    weights: &[u8],
) -> Result<std::path::PathBuf> {
    fs::write(path.as_ref(), weights).map_err(|e| Error(format!("write: {e}")))?;
    Ok(path.as_ref().to_path_buf())
}
