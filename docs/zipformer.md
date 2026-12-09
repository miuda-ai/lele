# zipformer 支持（2026-12-06/07）

sherpa-onnx / k2 zipformer ASR 在 lele 上的支持：流式 transducer（已验证）+
离线 CTC（编译器问题待解）。前端 = `src/features/kaldi_fbank.rs`（与
kaldi-native-fbank 黄金特征逐 bin 对拍通过）。

## 已完成

- **Kaldi fbank 前端**（`src/features/kaldi_fbank.rs`）：povey 窗、
  snip_edges=false 居中取帧 + 边缘反射（knf 语义：`-1→0`，边样本重复）、
  去直流、kaldi 逆序预加重（用原始前样本）、mel 域 HTK 权重
  （20~7600Hz，257 bin）、log(max(x, FLT_EPSILON))、输入不乘 32768。
  黄金特征来自 mini 上 knf 1.23.3（sherpa-onnx 同款参数），
  `fixtures/zipformer/*` + `scripts/zipformer_golden_features.py`。
  对拍：loud bin（>-13dB）max diff ≤ 2.7e-4，静音 floor 区 0。
- **流式 transducer**（`examples/zipformer/`）：sherpa-onnx-streaming-
  zipformer-bilingual-zh-en-2023-02-20（f32 优先）。chunk=39 帧（decode
  32、重叠 7）、每 chunk 8 输出帧、35 个缓存张量零初始化（[2,4,3,2,4]
  rows / left_context 64,32,16,8,32 / enc 384 / attn 192 / conv 30）、
  stateless decoder（context_size=2）、blank=0、尾部补 0.66s 静音、
  `IsReady` 式 `processed+39 < frames` 判据。
  对拍（vs sherpa-onnx 2.0.3 同模型）：
  - 1.wav 逐字一致
  - 0.wav 仅一个 BPE 切分差（LIBRAR vs LIBR，贪心近 tie，f32 编码器
    lele vs ORT maxdiff 2.9e-6）
- **aarch64（Apple M2 Pro, mini 192.168.3.211）**：编译通过、转写与
  x86 一致。性能（f32，0.wav/1.wav）：
  - lele：RTF 0.0735/0.0706（单线程，含 fbank 与解码循环）
  - sherpa-onnx (ORT) 1 线程：RTF 0.0640/0.0648（不含 fbank 计时）
  - sherpa-onnx (ORT) 默认线程：RTF 0.0474/0.0473
  - 差距 ~13%（lele 计时窗口更大），同一数量级。
- **静态维度特化**（`Compiler::with_input_shape` + lele-build
  `generate_model_code_specialized`）：zipformer example 把 `x` 钉在
  `[1, chunk, 80]`、decoder `y` `[1,2]`、joiner 输入 `[1,512]`；生成代码
  带 shape 断言。效果：每 chunk 629 个运行时 shape/gather/cumsum 调用
  折叠为常量（shape 264→0、gather 365→0、cum_sum 15→0），workspace
  静态预留。**性能中性**（x86：0.0884 vs 0.0885；M2：0.0725 vs 0.0722
  ——被折叠的都是便宜的 i64 链），但它是权重预 pack / M 特化 kernel /
  AOT 量化的前置条件。`LELE_PIN_SHAPES=0` 可关。
- 编译器修复（都由 zipformer 图触发）：
  1. `ops/tensor.rs` + `kernels/manipulation.rs`：opset 13 无 split 输入/
     属性的 `Split` 曾生成 `&[0,0]`（运行时断言失败）；现在生成全零并
     在 kernel 内按运行时形状等分（首 `len%n` 组各+1）。
  2. `ops/control_flow.rs`：If 分支引用 f32 初始化器时生成不存在的
     `self.weight(...)`（应为 `weight_f32`，u8/i32/i64 同理）。
  3. `generate.rs`：被 QDQ 融合吃掉却仍是 graph output 的张量（ORT 量化
     器的调试输出）生成悬垂变量引用；现在生成 `TensorView::empty()`。
  4. `generate.rs`：`LELE_CHUNK_SIZE` 环境变量可调 chunk 大小（默认 500）。

## 性能画像（perf 实测，u270 Arrow Lake 24C / DDR5-4800）

`LELE_BENCH_REPEAT=6 perf record -c 2000 -e task-clock:u`（f32 流式）：

| 符号 | 占比 |
|---|---|
| `kernels::matmul_nn::gemm_small_m_simd` | **60.7%** |
| `kernels::matmul_dot::gemm_dot_simd` | 18.1% |
| `kernels::matmul_nn tile6` | 5.1% |
| `kernels::manipulation::slice` | 3.7% |
| `transpose_inner` | 1.7% |

**~84% 在 GEMM，且大头是 small-M**：chunk 只有 8 个输出帧，每层都是
8 行激活 × 大权重的"GEMV 形"乘法 —— 纯权重流搬运，算力利用 ~5%。
有效带宽 ~17GB/s，单核对 DDR5-4800 双通道的实流上限约 25-35GB/s，
即 f32 单线程还有 **~1.5-2x** 带宽利用空间（固定 M 的特化 kernel、
权重预 pack、prefetch）。int8 权重再砍 1.8x 流量，多线程再乘核数带宽。
优化路线与天花板见下表（RTF，0.wav 10.05s）：

| 阶段 | RTF | 相对当前 |
|---|---|---|
| ~~现状 f32 单线程~~ → **AOT int8 已落地** | x86 0.0885→**0.0567** (1.56x)；M2 0.0723→**0.0639** (1.13x) | ✅ |
| 权重预 pack + M=8 特化 kernel（gemm_small_m 仍占大头） | x86 ~0.04；M2 ~0.05 | 下一站 |
| GEMM 多线程 | ~0.01-0.02 | 之后 |

AOT int8（`with_weight_quantize`）实测：197/253MB 权重字节量化，
转写与 f32 逐字一致（两 wav 双平台）。注意 M2 上收益仅 1.13x——ARM
f32 small-M 路径本就带宽效率更高，或 ARM int8 prepared-weights 路径
未达峰值，待查。x86 上已超过 sherpa/ORT f32 单线程（0.064）。

锚点：sherpa/ORT int8 单线程同模型 RTF 0.0407（M2）；SenseVoice 上
lele int8 已比 ORT 快 15%。joiner 的逐帧 GEMV（512×6254×4B=12.8MB 权重
× 264 帧 ≈ 3.4GB 流量）值得把 joiner 权重常驻 int8 或做批量帧合并。

## 已知问题（未解）

1. **int8 通用 MatMulInteger 路径数值错误**：走 "Quantized Linear"
   pattern（DynamicQuantizeLinear→Mul→MMI→Cast→Mul[→Add]）融合的层
   与 ORT 逐位一致（decoder/joiner/embed 已验证）；但未匹配 pattern 而
   落到通用 `mat_mul_integer_packed` 的 MMI 输出与 ORT 差巨大
   （如 (384,96) 权重的原始整数累加差 ~4.3e4；N=32 的 (384,32) 反而
   全部精确匹配）。int8 编码器由此输出错误 → 转写为空。f32 完全可用。
   定位工具：`/tmp/enc-dbg2.onnx`（242 个中间输出探针）+
   `/tmp/zip-dbg2-src`（278 元组 dump 程序）。
2. **CTC（sherpa-onnx-zipformer-ctc-zh-2025-07-03）编译失败**：生成代码
   借用检查报 E0499 —— 相对位置编码 If 分支的长寿命 workspace 视图
   （如 concat 输出 alias buf_80）与后续 `&mut ws.buf_N` 冲突 9 处。
   需要编译器在 chunk 内插 to_owned（borrow-aware 分配）才能根治；
   临时脚本 `/tmp/ctc-borrowfix.sh` 只能消一部分。CTC 图输入
   `x [N,T,80]` + `x_lens [N]`，输出 `log_probs/log_probs_len`。
3. **0.wav 的 LIBR/LIBRAR 贪心分歧**：单帧近 tie，非数值错误
   （f32 与 ORT 差 2.9e-6）。

## 模型与脚本

- `models/zipformer/{streaming,nonstreaming,ctc}/`（.gitignore 内，
  `download.sh` 经 hf-mirror 拉取）
- `scripts/zipformer_golden_features.py`（mini 上 dump knf 黄金特征）
- `scripts/zipformer_probe_framing.py` / `zipformer_probe_window.py`
  （前端公式反推诊断）
- `scripts/zipformer_sherpa_reference.py`（sherpa-onnx 参考转录）
- 运行：`cargo run -r -p zipformer-example --bin zipformer -- <wav>
  [--flavor streaming|nonstreaming|ctc] [--int8]`
  （`LELE_ZIPFORMER_MODELS`/`LELE_ZIPFORMER_INT8` 控制 build.rs）

## Examples 摸底进度（2026-12-07）

- **构建**：x86 上全部 example 二进制可构建（sensevoice/silero/
  supertonic/supertonic3/yolo26/zipformer/tiny-voca/moss-tts-nano ✓；
  ppocr ✓ 需 `HF_ENDPOINT=https://hf-mirror.com`；yolo26n-seg ✓）。
  0.2.0 lele-build API 兼容（`Context`/`compile_model`/`SharedWeights`/
  `write_shared_weights`/`generate_custom_stub`/`write_model_code`）已补齐。
  （hojo-tts example 已于 2026-12-07 移除。）
- **功能验证**：zipformer ✓（对拍 sherpa）；sensevoice ✓（zh.wav 转写
  正确，RTF 0.045）；yolo26n-seg ✓（bus.jpg 检出正确）；tiny-voca ⚠
  durations 数值待修；其余待跑。
- **权重审计（int8 候选字节）**：moss decode_step 340MB matmul（最大单点）；
  supertonic3 235MB conv + vocoder 101MB conv；ppocr 1-2MB；sensevoice/
  yolo26/silero 已是 int8 或无权重。
- **ORT 基准设施**：x86 ORT 1.32 已装（PYTHONPATH=/tmp/ort-x86-py，
  cp313 manylinux 轮子自 mini 交叉下载）；aarch64 ORT 1.32 在 mini 系统内。

## Compiler Fixes（本会话累计）

1. **ConstantOfShape BOOL folding**: value attribute 的 BOOL raw_data `[0x01]` 在
   折叠时未被读取 → 填充值折为 0.0 而非 1.0 → mask 全零 → encoder 输出全零
   （tiny-voca 的根因）。修复使用 tensor_to_array（覆盖全部 dtype）。
2. **Split 缺省等分**：无 split 属性时生成 `&[0,0]`（总和 0 ≠ 实际长度）。
3. **If 分支 f32 初始化器**：生成了不存在的 `self.weight(...)`。
4. **量化调试输出悬垂引用**：被 QDQ 融合吃掉的 graph output 生成空 TensorView。
5. **借用别名通用修复**：输出缓冲复用入参缓冲时自动 to_owned（消除 E0499）。
6. **`with_input_shape`**：静态维度特化 API（tiny-voca/zipformer 的前置条件）。
7. **`with_weight_quantize`**：AOT 权重量化 pass（f32 blob → int8 + scale）。
8. **`with_shared_weights`**：跨图权重共享（moss prefill/decode 共用 440MB blob）。
9. **`compile_model_with`**（lele-build）：暴露量化参数给 build scripts。
10. **LELE_CHUNK_SIZE**：可调 chunk 大小。

## 其他发现

- `k2fsa-zipformer-bilingual-zh-en-t`（exp/64）实际是**流式**编码器
  （71 帧 chunk / decode 64 / rows 全 2 / enc_dim 256），非流式 transducer
  需另选模型。
- mini 的 lele 工作区缺 0.2.0 重构的全部文件（alloc/ir/passes/pattern/
  specialize/weights/fused），三台机器均无副本，已不可编译；本工作基于
  u270 git HEAD 5d390ef。0.2.0 overlay 备份在
  `~/var/backup/lele-overlay-020-20261206/`（同样缺文件）。
