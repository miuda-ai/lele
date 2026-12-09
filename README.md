# lele: Bare-Metal Rust AI Inference Engine

**lele** is a standalone, dependency-free inference engine for ONNX models, built from scratch in pure Rust.

It rejects the "general-purpose runtime" approach (wrapping C++ libs like ORT or using heavy Torch ports) in favor of **AOT compilation** — converting ONNX graphs into specialized Rust source code with hand-crafted, domain-specific kernels.

## Current Status (2026-12-07) — 10 examples on x86_64 + aarch64

### Measured status (2026-12-07) — 10 examples, x86_64 + aarch64

All example packages build and run on both platforms (single thread,
release, steady-state). Wall-clock sweeps and same-machine ORT 1.x
baselines (intra_op=1) below.

**Function & RTF (lele)**

| example | x86 RTF | aarch64 RTF | functional |
|---|---|---|---|
| silero VAD | 0.0012 | 0.0015 | ✅ |
| sensevoice (int8) | 0.080 | 0.054 | ✅ zh.wav transcript correct |
| zipformer (f32) | 0.091 | 0.073 | ✅ transcript matches sherpa-onnx |
| zipformer (W8 dynamic, opt-in) | **0.060** | **0.048** | ✅ transcript matches sherpa-onnx |
| supertonic 2 | 0.104 | 0.065 | ✅ audio out |
| supertonic 3 | 0.258 | 0.159 | ✅ audio out |
| tiny-voca (f32) | ~0.05 | ~0.07 | ✅ lexicon G2P — arbitrary text (see below) |
| moss-tts-nano | **0.83** ✅ | **0.49** ✅ | ✅ audio out |
| yolo26 (int8) | 7.6 s/img | 30 s/img | ✅ detections | 
| yolo26n-seg | 1.0 s/img | 0.29 s/img | ✅ detections correct |
| ppocr | 265 ms | 126 ms | ✅ exact text, conf 0.95-1.00 (2 silent-execution bugs fixed) |
| libra-tts | 2.42 | 2.17 | ✅ e2e (talker prefill 1e-5, decoder 3e-5 vs ORT; EOS at 42–81 frames) |

**Same-machine ORT comparison** (single-thread CPUExecutionProvider)

| model | ORT x86 | lele x86 | ORT arm | lele arm |
|---|---|---|---|---|
| silero | 0.0025 | **0.0012** ✅ | 0.0029 | **0.0015** ✅ |
| sensevoice (int8) | **0.0202** ❌ | 0.083 single / 0.028 steady | 0.1249 | **0.054** ✅ |
| supertonic 2 | **0.078** ❌ | 0.078 ≈parity | 0.151 | **0.065** ✅ |
| tiny-voca | **0.011** ❌ | ~0.05 | — | — |
| yolo26 (int8) | **15.8** ❌ | 42.1 | — | — |
| yolo26n-seg | **2.18** | **1.03** ✅ | — | — |
| ppocr det+rec | 75 ms + 3 ms | ≈parity | — | — |

Two silent-execution bugs fixed this pass affected any conv run on the
mis-compiled shapes: the Conv+Add(bias)/Conv+Relu codegen broadcast
`strides[0]` over both spatial dims (asymmetric strides like `[2,1]`
collapsed the CTC sequence), and `depthwise_conv2d_avx2` dropped bias.
After the fixes ppocr reads the fixture exactly (conf 0.95-1.00) on both
architectures, and yolo26 wall time dropped 7.6 s -> 1.33 s on x86 and
30.3 s -> 6.0 s on arm (input-shape pinning + glibc mmap tuning; the
remaining ~2.5x vs single-thread ORT is qgemm-vs-MLAS kernel gap).

Where lele loses today, it loses on **x86 only**, and the pattern is
consistent: ORT's MLAS dispatches AVX-512 / VNNI on this EPYC host while
lele's portable-SIMD kernels are AVX2-only, so int8 QDQ graphs
(sensevoice, yolo26) and f32 transformer GEMMs (tiny-voca) fall behind.
On Apple Silicon — where both runtimes ride plain NEON — lele's AOT
fused kernels win every measured model (2.3x on sensevoice, 2.3x on
supertonic, 1.9x on silero). Closing the x86 gap = AVX-512/VNNI kernel
paths + yolo26's int8 weight-prep overhead (tracked below).

The VNNI half is in: `Layout::Quads` now also dispatches on AVX_VNNI
(256-bit `vpdpbusd`, Alder Lake+) via an inline-asm kernel (commit
c96f74e — rustc's `_mm256_dpbusd_epi32` always emits EVEX, so the VEX
form needs `{vex}` asm; bit-identical to the tile path by test).
Same-machine interleaved runs: sensevoice 0.0849-0.0903 -> 0.0805,
ppocr 291-309ms -> 288ms, zipformer W8 / moss / yolo26 neutral.

The generated-code copy storm is in too: DynamicQuantizeLinear now
writes into its allocated workspace buffer and the tiny scale /
zero-point views bind directly (commit 4d3b89e — every DQL node used to
malloc three fresh Vecs and memcpy the tensor out). yolo26n: 7.53s ->
7.04s, minor page faults 350k -> 34k; sensevoice steady-state RTF
0.0435 (10-iteration average). On the Mac the same regeneration
required fixing two latent aarch64 codegen bugs (commit 4750c2b);
aarch64 sensevoice still decodes garbage after a forced regeneration -
was fixed by unifying the numeric path: the compiler now emits the
int8 packed-linear chain on every architecture (commit 4ab2b18 - the
arm fused path ran Accelerate f32 sgemm, a different numeric universe
whose 1e-7 frontend difference amplified through LayerNorm x dynamic
quantization into a garbage decode; the int8 chain is exact-i32 and
bit-reproducible across machines). DQL scales snap to an f16 grid to
absorb the frontend's last-ulp differences. Cross-architecture
verifications, same wav/image: sensevoice decodes identically, yolo26n
detections identical (bus 0.981 / person 0.783), zipformer W8
transcripts identical. Cost: arm zipformer W8 RTF 0.048 -> 0.099
(the Accelerate fused kernel was dropped; a NEON fused kernel can win
it back in a dedicated session).

### tiny-voca text pipeline

`examples/tiny-voca/src/g2p.rs` ports the dizione *lexicon* path to Rust:
`models/tiny-voca/phonemizer/lexicon.tsv` (download from
`hf-mirror:n4ze3m/tiny-voca`, 124,926 CMUdict words) -> word->phones map,
longest-match tokenization over the 59-phone inventory, parallel stress
feature, `<sp>` between words, punctuation pass-through, digit spelling.
The unknown-word model is ported too (g2p.npz: letter embeddings with 2
slots, 2-layer bidirectional GRU hidden 127, CTC greedy -> ARPAbet ->
IPA): OOV words get plausible phones instead of being skipped. Verified
against the python implementation (4/5 words exact; word-end borderline
argmax flips under f32 accumulation order). Number normalization is
ported too (dizione's cardinal/ordinal/digits/
year/pairs algorithms verbatim): grouped integers, decimals, money,
percent, clock times, ordinal suffixes, 4-digit years and model-style
digit pairs all read correctly. Remaining dizione features: calendar
date forms (March 3rd), continental decimals, spelled-letter runs,
homograph context disambiguation, and the g2p.npz unknown-word model.

**Dynamic W8 (runtime activation quantization)** on zipformer is now
verified against ORT layer-by-layer (the W8-rewritten graph is exported
via `LELE_DUMP_GRAPH` and every intermediate checksum matches to f32
noise): **RTF 0.057 x86 / 0.048 arm, 1.5x over f32, transcripts match
sherpa-onnx.** The investigation surfaced and fixed a real compiler bug:
when a quantized linear's Add bias is a *dynamic element-wise tensor*
(zipformer's attention bias `_663`, shape [16,1,384]) rather than a
per-column vector, the fused epilogue smeared row 0's bias across all
rows (row 0 exact, rows 1-15 off by ~0.2 — the row0-exact/rows1+-wrong
signature). The Quantized Linear pattern now only fuses when the bias is
a constant initializer; dynamic-bias cases emit fused-matmul + separate
element-wise add. Verified int8 also exists as statically quantized
exports (sensevoice/yolo26 `.int8.onnx`, zipformer via
`LELE_ZIPFORMER_INT8=1`). A residual fused-path deviation (rows 1+,
~0.2-0.28, engine-context-only) remains under investigation — regression
tests in `qfail_test.rs`.


## What Can It Do?

lele runs real-world models across **speech**, **vision**, and **text-to-speech** — all in pure Rust, on CPU, with zero runtime dependencies:

| Domain | Model | Task |
|--------|-------|------|
| **ASR** | SenseVoice Small | Multilingual speech recognition (INT8 quantized) |
| **ASR** | Zipformer (sherpa-onnx bilingual zh-en) | Streaming speech recognition (transducer) |
| **VAD** | Silero VAD | Voice activity detection (streaming) |
| **TTS** | Supertonic 2 / 3 | Text-to-speech (5 / 31 languages, expression tags) |
| **TTS** | MOSS-TTS-Nano | End-to-end neural TTS (SDOT int8 GEMV) |
| **TTS** | Libra-TTS | Multilingual TTS, 16 languages / 8 voices (0.3B, Qwen3-TTS distill) — integration in progress |
| **TTS** | tiny-voca | Compact English TTS, 2 voices (4.5M params, source-filter synthesis) — frontend port in progress |
| **Vision** | Yolo26 | Real-time object detection |
| **Vision** | Yolo26n-Seg | Instance segmentation |
| **OCR** | PP-OCRv6_tiny | End-to-end text recognition (DET + REC) |

All of the above also run in the browser via WebAssembly.

## Performance (2026-06-13)

Single-threaded comparison against **ONNX Runtime (CPU)** on macOS (Apple Silicon). ORT configured with `intra_op_num_threads=1`, `inter_op_num_threads=1`. Speech models use steady-state RTF (warmup + multi-run average).

| Model | ORT | lele | Speedup |
| :--- | :--- | :--- | :--- |
| **Silero VAD** | RTF 0.002882 | RTF 0.0022 | **1.31x** |
| **SenseVoice** | RTF 0.0294 | RTF 0.0256 | **1.15x** |
| **Supertonic 2** | RTF 0.1667 | RTF 0.0550 | **3.03x** |
| **Supertonic 3** | — | RTF 0.1585 | — |
| **Yolo26** | 704.50 ms | 534.97 ms | **1.32x** |
| **Yolo26n-Seg** | 126.51 ms | 64.82 ms | **1.95x** |
| **MOSS-TTS-Nano** | RTF 0.376 | RTF 0.293 | **1.28x** |
| **PP-OCRv6 DET** | 47.78 ms | 46.83 ms | **1.02x** |
| **PP-OCRv6 REC** | 2.94 ms/region | 2.33 ms/region | **1.26x** |

> PP-OCRv6 uses NEON depthwise convolution (4-accumulator FMA, vld2q stride-2), GELU fusion, Conv+Add(bias) fusion, and NEON reduce_mean for SE blocks.
> MOSS-TTS-Nano uses SDOT int8 GEMV (137 GFLOPS on Apple M2 Pro NEON).

## Key Features

### Compile-Time Weight Quantization

`Compiler::with_weight_quantize(min_elements)` converts large f32 MatMul
weights to symmetric int8 at compile time (per-tensor scale, zero point 0)
and emits the standard dynamic-quantization chain, fused at code generation
into the weight-only GEMM: the weights stream once at a quarter of the
bytes. On the streaming Zipformer ASR model this cut end-to-end RTF from
0.089 to 0.057 (x86, 1.56x) with identical transcripts.

### Hand-Written Model Runners

`lele::runtime::Weights` backs examples that drive a weights blob by hand
(f16 regions pre-decoded once at load; typed views by offset). Newer build
APIs (`lele_build::build_model` / `build_models` / `compile_model` /
`SharedWeights`) share weight blobs across the graphs of one model, so a
prefill and a decode step load a single file.

### AOT Compilation Pipeline

lele is not an interpreter. It **compiles ONNX graphs into Rust source code** at build time:

- **ONNX → Rust codegen**: Each operator becomes a direct function call with static buffer allocation. No graph traversal, no dispatch overhead at runtime.
- **Operator fusion**: 12 built-in graph patterns are detected and fused into single optimized kernels:
  - **LayerNorm**: 9-node subgraph (ReduceMean→Sub→Pow→ReduceMean→Add→Sqrt→Div→Mul→Add) → one `layer_norm` call
  - **GELU**: 5-node subgraph (Div→Erf→Add→Mul→Mul) → one `gelu` call
  - **Conv + Add(bias)**: Conv→Add → single-pass fused bias convolution
  - **Conv + SiLU**: Conv→Sigmoid→Mul → single-pass `conv2d_silu`
  - **Conv + ReLU**, **SiLU** (single / double / triple), **Linear** (MatMul→Add), **Embedding Concat**, **Quantized Linear** (6-node DynamicQuantizeLinear chain)
- **Constant folding**: Shape, Unsqueeze, Squeeze, Concat, Slice, Cast, and ConstantOfShape with all-constant inputs are evaluated at compile time and removed from the graph.
- **Buffer allocation**: Liveness analysis assigns each tensor to a reusable workspace buffer with zero-copy aliasing for Reshape/Squeeze/Unsqueeze/Identity/Cast.
- **Weight deduplication**: Identical initializers share a single offset in the binary blob.

### Extensible Compiler API

The `Compiler` builder lets you customize code generation for any model:

```rust
use lele::compiler::Compiler;

let compiler = Compiler::new()
    .with_name("MyModel")           // Set generated struct name
    .with_default_optimizations()   // Load fusion patterns + helper methods
    .with_constant_folding(true)    // Enable compile-time folding
    .with_override("MyCustomOp", |node, inputs, outputs, buf, w, indent| {
        // Generate custom Rust code for any operator
        Ok(())
    })
    .with_pattern("MyFusion", my_matcher, my_generator);  // Custom fusion
```

### Runtime / Compiler Split

The `compiler` feature is optional (`default = ["compiler"]`). For deployment, you can depend on lele with `default-features = false` and ship **only the generated Rust code + weights binary** — no protobuf parser, no ONNX dependency, no overhead.

### SIMD-Optimized Kernels

- **AArch64 (NEON)**: Hand-written intrinsics for matmul, convolution, activations, normalization. Includes specialized depthwise convolution (4-accumulator FMA latency hiding, `vld2q` stride-2 decimation), per-channel broadcast add/mul for SE blocks, NEON reduce_mean, and **SDOT/I8MM** int8 GEMV for quantized inference.
- **x86_64 (AVX2/FMA)**: SIMD paths for GEMM, convolution, LSTM/GRU gates, normalization.
- **WASM (SIMD128)**: Tiled matmul micro-kernel with `f32x4` 4× blocking, SIMD activations.
- **Apple Accelerate**: Optional `cblas_sgemm` FFI for AMX-accelerated GEMM.

### Advanced Kernel Capabilities

- **INT8 quantization**: DynamicQuantizeLinear, MatMulInteger, fused quantized linear with pre-packed weights
- **FP16 weights**: f16 weight inference with dedicated GEMV kernel
- **Recurrent**: LSTM and GRU with SIMD gate kernels
- **Autoregressive KV-cache**: Custom cache for AR-LLM generation
- **STFT**: Built-in Short-Time Fourier Transform for audio processing

### Audio Feature Extraction

Built-in DSP frontend for speech models:

- **FFT**: Radix-2 real FFT with precomputed twiddle factors
- **Mel spectrogram**: HTK mel scale with sparse filterbank (only nonzero weights stored)
- **LFR**: Low Frame Rate stacking (reduces frame rate by N×)
- **CMVN**: Cepstral Mean-Variance Normalization
- **Integrated pipeline**: `SenseVoiceFrontend` — scale → pre-emphasis → Hann window → FFT → mel → log → LFR

### WebAssembly Support

lele compiles to WASM and runs ML inference directly in the browser with no server required.

The web demo includes **ASR, TTS, object detection, and instance segmentation** — all client-side.

<img src="docs/yolo26.png" width="600" alt="YOLO26 Object Detection in Browser">

| Optimization | Impact |
|---|---|
| WASM SIMD128 | Tiled matmul with `f32x4` (4x unroll) |
| Optimized Activations | SIMD paths for tanh/sigmoid/relu/silu |
| Release Settings | `opt-level=3`, `lto=true`, `codegen-units=1`, `panic="abort"` |
| Post-Processing | `wasm-opt -O3` for 5-15% size/speed gains |

```bash
cd examples/web-demo
./build_wasm.sh
python3 -m http.server 8080 -d web
# Open http://localhost:8080
```

See [examples/web-demo/README.md](examples/web-demo/README.md) for details.

## Supported ONNX Operators

**60+ operators** across all categories:

- **Math**: Add, Sub, Mul, Div, Mod, Pow, Sqrt, Neg, Exp, Log, Sin, Cos, Erf, Softplus, Clip, Round, Floor, Ceil, Reciprocal, CumSum, Max, Range, Einsum (partial)
- **Neural Network**: Conv, ConvTranspose, ConvInteger, Gemm, MatMul, MatMulInteger, LSTM, GRU, BatchNormalization, LayerNormalization, MaxPool, AveragePool, GlobalAveragePool, Resize
- **Activation**: Relu, LeakyRelu, Sigmoid, Tanh, Softmax, PRelu, HardSigmoid, ArgMax
- **Tensor**: Reshape, Transpose, Concat, Split, Slice, Gather, GatherElements, Pad, Expand, Tile, Where, TopK, Flatten, Squeeze, Unsqueeze
- **Reduction**: ReduceSum, ReduceMean, ReduceMax, ReduceL2
- **Comparison**: Equal, Less, Greater, LessOrEqual, GreaterOrEqual, And, Or, Xor, Not
- **Control Flow**: If (then/else subgraph recursion)
- **Signal**: STFT
- **Other**: Shape, Size, Cast, ConstantOfShape, DynamicQuantizeLinear, Identity, Constant

Silu is available as a fused pattern (Sigmoid→Mul). GELU is fused via compiler pattern (Div→Erf→Add→Mul→Mul).

## Getting Started

### Prerequisites

- Rust (latest stable)
- `cargo`

### Option 1: CLI Codegen

Convert an ONNX model into Rust source code:

```bash
cargo run --release --bin lele_gen -- <model.onnx> <output.rs>
```

This produces `<output.rs>` (the model code) and `<output>_weights.bin` (the weights).

### Option 2: Build-Script Integration (`lele-build`)

For a seamless build workflow, use the `lele-build` crate in your `build.rs`. It supports model download from **Hugging Face Hub**, **URL**, or **local path**, with caching and automatic regeneration:

```toml
# model.toml
[model]
source = "hf-hub"
repo = "your-org/your-model"
files = [{ file = "model.onnx" }]

[codegen]
class_name = "MyModel"
```

```rust
// build.rs
use lele_build::{config::ModelConfig, *};

fn main() {
    let cfg = ModelConfig::load("model.toml").unwrap();
    if need_regenerate_with_model("MyModel", "src/gen", "model.toml", None) {
        // Download + generate
    }
}
```

Set `HF_ENDPOINT` to use a mirror. Set `LELE_SKIP_MODEL_GEN=1` to skip generation. If download fails, a compiling stub is generated so `cargo build` always succeeds.

### Running Examples

```bash
./run_sensevoice.sh          # SenseVoice ASR
./run_silero.sh              # Silero VAD
./run_supertonic.sh          # Supertonic 2 TTS (5 languages)
./run_supertonic3.sh         # Supertonic 3 TTS (31 languages)
./run_yolo26.sh              # Yolo26 object detection
./run_yolo26n_seg.sh         # Yolo26n-Seg instance segmentation
cd examples/moss-tts-nano && cargo run --release -- "text"  # MOSS-TTS-Nano
cd examples/ppocr && cargo run --release -- image.png      # PP-OCRv6 OCR
```

## Supported Models

| Model | Type | Details |
|-------|------|---------|
| **SenseVoiceSmall** | ASR | Multilingual speech recognition |
| **Silero VAD** | VAD | Streaming voice activity detection |
| **Supertonic 2** | TTS | 5 languages |
| **Supertonic 3** | TTS | 31 languages, expression tags (`<laugh>`, `<breath>`, `<sigh>`) |
| **MOSS-TTS-Nano** | TTS | End-to-end neural TTS with int8 GEMV |
| **Yolo26** | Vision | Real-time object detection |
| **Yolo26n-Seg** | Vision | Instance segmentation |
| **PP-OCRv6_tiny** | OCR | End-to-end text recognition (DET + REC pipeline) |

## Architecture

```
ONNX Model
    │
    ▼
┌──────────────┐     ┌───────────────────────┐
│  lele-build  │────▶│      Compiler         │
│ (download,   │     │  ┌─────────────────┐  │
│  cache)      │     │  │ Constant Fold   │  │
└──────────────┘     │  │ Pattern Fusion  │  │
                     │  │ Buffer Alloc    │  │
                     │  │ Code Gen        │  │
                     │  └─────────────────┘  │
                     └──────────┬────────────┘
                                │
                    ┌───────────▼───────────┐
                    │  model.rs + .bin      │
                    │  (pure Rust, no deps) │
                    └───────────┬───────────┘
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                  ▼
        Native (NEON/AVX)   WASM (SIMD128)   Embedded
```

## Roadmap

1. **Broader operator coverage** — support as many ONNX operators as possible so any model "just works"
2. **CPU-first performance** — push SIMD (NEON/AVX/WASM) and multi-threading to be the fastest CPU inference engine
3. **Lightweight & edge** — stay zero-dependency, minimal binary size, ideal for embedded and resource-constrained devices
4. **More models** — Whisper, CosyVoice, and other popular edge-friendly models
5. **Advanced techniques** — FlashAttention, PagedAttention for long-sequence efficiency (still CPU)
6. **Voice API server** — RESTful ASR/TTS/Denoise endpoints for edge deployment

## License

MIT
