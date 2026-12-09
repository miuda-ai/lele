use super::super::generate::OpContext;
use std::io::Write;

pub(crate) fn handle_tensor_ops(ctx: &mut OpContext, w: &mut dyn Write) -> std::io::Result<bool> {
    let op = ctx.node.op_type.as_str();
    let tab = ctx.tab();
    let inputs = &ctx.inputs;
    let outputs = &ctx.outputs;
    let buf_expr = &ctx.buf_expr;

    // Helper to resolve i64 values from inputs
    // Returns the expression and whether a temp variable was created
    let resolve_i64_with_temp =
        |idx: usize, ctx: &OpContext, w: &mut dyn Write, tab: &str| -> std::io::Result<String> {
            if idx >= ctx.node.input.len() || ctx.node.input[idx].is_empty() {
                return Ok("&[]".to_string());
            }
            let name = &ctx.node.input[idx];
            if let Some((ints, _)) = ctx.int64_map.get(name) {
                Ok(format!("&{:?}", ints))
            } else {
                let is_i64 = ctx
                    .var_types
                    .get(&ctx.inputs[idx])
                    .map(|t| t == "i64")
                    .unwrap_or(false);
                if is_i64 {
                    // For i64 tensors, use .data directly
                    Ok(format!("&{}.data[..]", ctx.inputs[idx]))
                } else {
                    // Need to convert to i64
                    let temp_name = format!("temp_i64_{}", idx);
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::to_i64_vec(&{});",
                        tab, temp_name, ctx.inputs[idx]
                    )?;
                    Ok(format!("&{}", temp_name))
                }
            }
        };

    let resolve_i64_opt_with_temp =
        |idx: usize, ctx: &OpContext, w: &mut dyn Write, tab: &str| -> std::io::Result<String> {
            if idx >= ctx.node.input.len() || ctx.node.input[idx].is_empty() {
                return Ok("None".to_string());
            }
            let name = &ctx.node.input[idx];
            if let Some((ints, _)) = ctx.int64_map.get(name) {
                Ok(format!("Some(&{:?})", ints))
            } else {
                let is_i64 = ctx
                    .var_types
                    .get(&ctx.inputs[idx])
                    .map(|t| t == "i64")
                    .unwrap_or(false);
                if is_i64 {
                    Ok(format!("Some(&{}.data[..])", ctx.inputs[idx]))
                } else {
                    let temp_name = format!("temp_i64_{}", idx);
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::to_i64_vec(&{});",
                        tab, temp_name, ctx.inputs[idx]
                    )?;
                    Ok(format!("Some(&{})", temp_name))
                }
            }
        };

    match op {
        "Transpose" => {
            let perm = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "perm")
                .map(|a| a.ints.clone())
                .unwrap_or(vec![]);
            writeln!(
                w,
                "{}let {} = lele::kernels::transpose(&{}, &{:?}, {});",
                tab, outputs[0], inputs[0], perm, buf_expr
            )?;
        }
        "Reshape" => {
            let shape_raw = resolve_i64_with_temp(1, ctx, w, &tab)?;
            // Replace 0 with -1 in reshape targets (ONNX 0 means "copy from source",
            // but in static compilation -1/infer is more robust)
            let shape = if shape_raw.starts_with('&') && shape_raw.contains(" 0,") || shape_raw.contains("[0,") || shape_raw.contains("[0]") || shape_raw.contains(", 0]") || shape_raw.contains(", 0,") {
                // Replace standalone 0 values (not 10, 100, etc.) with -1
                let s = shape_raw;
                // Use regex-free approach: split on known patterns
                let s = s.replace("[0,", "[-1,").replace("[0]", "[-1]");
                let s = s.replace(", 0,", ", -1,").replace(", 0]", ", -1]");
                s
            } else {
                shape_raw
            };
            writeln!(
                w,
                "{}let {} = lele::kernels::reshape(&{}, {});",
                tab, outputs[0], inputs[0], shape
            )?;
        }
        "Flatten" => {
            // Flatten: reshape to 2D [batch_size, -1]
            // axis parameter determines where to flatten (default is 1)
            let axis = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(1) as usize;
            writeln!(
                w,
                "{}let {} = lele::kernels::flatten(&{}, {});",
                tab, outputs[0], inputs[0], axis
            )?;
        }
        "Unsqueeze" => {
            let axes = if ctx.node.input.len() > 1 && !ctx.node.input[1].is_empty() {
                resolve_i64_with_temp(1, ctx, w, &tab)?
            } else {
                let axes_attr = ctx
                    .node
                    .attribute
                    .iter()
                    .find(|a| a.name == "axes")
                    .map(|a| a.ints.clone())
                    .unwrap_or(vec![]);
                format!("&{:?}", axes_attr)
            };
            writeln!(
                w,
                "{}let {} = lele::kernels::unsqueeze(&{}, {});",
                tab, outputs[0], inputs[0], axes
            )?;
        }
        "Squeeze" => {
            let axes = if ctx.node.input.len() > 1 && !ctx.node.input[1].is_empty() {
                resolve_i64_opt_with_temp(1, ctx, w, &tab)?
            } else {
                let axes_attr = ctx
                    .node
                    .attribute
                    .iter()
                    .find(|a| a.name == "axes")
                    .map(|a| a.ints.clone());
                if let Some(a) = axes_attr {
                    format!("Some(&{:?})", a)
                } else {
                    "None".to_string()
                }
            };
            writeln!(
                w,
                "{}let {} = lele::kernels::squeeze(&{}, {});",
                tab, outputs[0], inputs[0], axes
            )?;
        }
        "Concat" => {
            let axis = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(0);
            let args = inputs
                .iter()
                .map(|s| format!("&{}", s))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                w,
                "{}let {} = lele::kernels::concat(&[{}], {}, {});",
                tab, outputs[0], args, axis, buf_expr
            )?;
        }
        "RandomNormalLike" => {
            // ONNX RandomNormalLike: output shape comes from the input tensor;
            // the values are mean + scale * N(0, 1) from a seeded xorshift
            // stream (deterministic across runtimes by design).
            let attr_of = |name: &str| -> Option<f32> {
                ctx.node.attribute.iter().find(|a| a.name == name).map(|a| a.f)
            };
            let seed = attr_of("seed").map(|f| f.to_bits() as u64).unwrap_or(0);
            let mean = attr_of("mean").unwrap_or(0.0);
            let scale = attr_of("scale").unwrap_or(1.0);
            writeln!(
                w,
                "{}let {} = lele::kernels::random_normal_like(&{}, {:.6}, {:.6}, {}, {});",
                tab, outputs[0], inputs[0], mean, scale, seed, buf_expr
            )?;
        }
        "Where" => {
            writeln!(
                w,
                "{}let {} = lele::kernels::where_op(&{}, &{}, &{}, {});",
                tab, outputs[0], inputs[0], inputs[1], inputs[2], buf_expr
            )?;
        }
        "Gather" => {
            let axis = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(0);
            writeln!(
                w,
                "{}let {} = lele::kernels::gather(&{}, &{}, {}, {});",
                tab, outputs[0], inputs[0], inputs[1], axis, buf_expr
            )?;
        }
        "Shape" => {
            let attr = |name: &str| {
                ctx.node
                    .attribute
                    .iter()
                    .find(|a| a.name == name)
                    .map(|a| a.i)
            };
            let (start, end) = (attr("start"), attr("end"));
            if start.is_none() && end.is_none() {
                writeln!(
                    w,
                    "{}let {} = lele::kernels::shape(&{});",
                    tab, outputs[0], inputs[0]
                )?;
            } else {
                writeln!(
                    w,
                    "{}let {} = lele::kernels::shape_slice(&{}, {}, {:?});",
                    tab,
                    outputs[0],
                    inputs[0],
                    start.unwrap_or(0),
                    end
                )?;
            }
        }
        "Size" => writeln!(
            w,
            "{}let {} = lele::kernels::size(&{});",
            tab, outputs[0], inputs[0]
        )?,
        "Cast" => {
            let to = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "to")
                .map(|a| a.i);

            // Always use a temporary buffer for Cast to avoid borrow conflicts
            // Cast operations typically convert between types, and reusing buffers
            // can lead to borrowing issues when the input TensorView holds a reference
            // to the same buffer we're trying to mutably borrow for output

            if to == Some(7) || to == Some(6) || to == Some(9) {
                writeln!(
                    w,
                    "{}let mut temp_cast_buf_{} = Vec::<i64>::new();",
                    tab, outputs[0]
                )?;
                writeln!(
                    w,
                    "{}let {} = lele::kernels::utils::cast_to_i64(&{}, &mut temp_cast_buf_{});",
                    tab, outputs[0], inputs[0], outputs[0]
                )?;
            } else if to == Some(1) {
                // Check if input is already f32, in which case cast is a no-op
                let input_type = ctx
                    .var_types
                    .get(&ctx.inputs[0])
                    .map(|s| s.as_str())
                    .unwrap_or("f32");
                if input_type == "f32" {
                    writeln!(
                        w,
                        "{}let {} = {}.clone(); // Cast f32->f32 is no-op",
                        tab, outputs[0], inputs[0]
                    )?;
                } else {
                    writeln!(
                        w,
                        "{}let mut temp_cast_buf_{} = Vec::<f32>::new();",
                        tab, outputs[0]
                    )?;
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::utils::cast_to_f32(&{}, &mut temp_cast_buf_{});",
                        tab, outputs[0], inputs[0], outputs[0]
                    )?;
                }
            } else {
                writeln!(
                    w,
                    "{}let {} = {}.clone(); // Cast ignored",
                    tab, outputs[0], inputs[0]
                )?;
            }
        }
        "ConstantOfShape" => {
            let is_i64 = ctx
                .var_types
                .get(&ctx.outputs[0])
                .map(|s| s == "i64")
                .unwrap_or(false);
            let val = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "value")
                .and_then(|a| a.t.as_ref())
                .map(|t| {
                    if let Ok((data, _)) = crate::model::tensor_to_array(t) {
                        if !data.is_empty() {
                            return data[0];
                        }
                    }
                    0.0
                })
                .unwrap_or(0.0);
            if is_i64 {
                writeln!(
                    w,
                    "{}let {} = lele::kernels::constant_of_shape(&{}, {}i64, {});",
                    tab, outputs[0], inputs[0], val as i64, buf_expr
                )?;
            } else {
                writeln!(
                    w,
                    "{}let {} = lele::kernels::constant_of_shape(&{}, {:.1}, {});",
                    tab, outputs[0], inputs[0], val, buf_expr
                )?;
            }
        }
        "Slice" => {
            let starts = resolve_i64_with_temp(1, ctx, w, &tab)?;
            let ends = resolve_i64_with_temp(2, ctx, w, &tab)?;
            let axes = resolve_i64_with_temp(3, ctx, w, &tab)?;
            let steps = resolve_i64_with_temp(4, ctx, w, &tab)?;
            writeln!(
                w,
                "{}let {} = lele::kernels::slice(&{}, {}, {}, {}, {}, {});",
                tab, outputs[0], inputs[0], starts, ends, axes, steps, buf_expr
            )?;
        }
        "Expand" => {
            let shape = resolve_i64_with_temp(1, ctx, w, &tab)?;
            writeln!(
                w,
                "{}let {} = lele::kernels::expand(&{}, {}, {});",
                tab, outputs[0], inputs[0], shape, buf_expr
            )?;
        }
        "Tile" => {
            let repeats = resolve_i64_with_temp(1, ctx, w, &tab)?;
            writeln!(
                w,
                "{}let {} = lele::kernels::tile(&{}, {}, {});",
                tab, outputs[0], inputs[0], repeats, buf_expr
            )?;
        }
        "Split" => {
            let axis = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(0);
            let splits = if ctx.node.input.len() > 1 && !ctx.node.input[1].is_empty() {
                resolve_i64_with_temp(1, ctx, w, &tab)?
            } else {
                // No `split` input and no attribute: ONNX splits the axis
                // evenly among the outputs. The zeros tell the kernel to
                // derive the sizes from the input's runtime shape.
                let num_outputs = outputs.len();
                format!("&{:?}", vec![0; num_outputs])
            };
            // Use split_owned which returns owned TensorViews directly,
            // avoiding the overhead of creating local buffers and cloning
            writeln!(w, "{}let splits_slice = {};", tab, splits)?;
            writeln!(
                w,
                "{}let mut split_results = lele::kernels::split_owned(&{}, {}, splits_slice);",
                tab, inputs[0], axis
            )?;
            // Extract results in reverse order using swap_remove for O(1) extraction
            for (i, out_name) in outputs.iter().enumerate().rev() {
                writeln!(
                    w,
                    "{}let {} = split_results.swap_remove({});",
                    tab, out_name, i
                )?;
            }
        }
        "Pad" => {
            let mode = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "mode")
                .map(|a| String::from_utf8_lossy(&a.s))
                .unwrap_or("constant".into());
            let constant_value =
                if inputs.len() > 2 && !ctx.node.input[2].is_empty() && !inputs[2].is_empty() {
                    format!("Some(&{})", inputs[2])
                } else {
                    "None".to_string()
                };
            // For pad operation, we need pads as &[i64]
            let pads_expr = if ctx.node.input.len() > 1 && !ctx.node.input[1].is_empty() {
                let name = &ctx.node.input[1];
                if let Some((ints, _)) = ctx.int64_map.get(name) {
                    format!("&{:?}", ints)
                } else {
                    // pads is a computed tensor, we need to extract data
                    let is_i64 = ctx
                        .var_types
                        .get(&ctx.inputs[1])
                        .map(|t| t == "i64")
                        .unwrap_or(false);
                    if is_i64 {
                        format!("&{}.data[..]", inputs[1])
                    } else {
                        // Need to convert f32 to i64
                        writeln!(
                            w,
                            "{}let pads_i64 = lele::kernels::to_i64_vec(&{});",
                            tab, inputs[1]
                        )?;
                        "&pads_i64".to_string()
                    }
                }
            } else {
                "&[]".to_string()
            };
            writeln!(
                w,
                "{}let {} = lele::kernels::pad(&{}, {}, {}, {:?}, {});",
                tab, outputs[0], inputs[0], pads_expr, constant_value, mode, buf_expr
            )?;
        }
        "QuantizeLinear" | "DequantizeLinear" | "FakeQuantizeLinear" => {
            let attr_i = |name: &str, default: i64| {
                ctx.node
                    .attribute
                    .iter()
                    .find(|a| a.name == name)
                    .map(|a| a.i)
                    .unwrap_or(default)
            };
            let axis = attr_i("axis", 1);
            let block_size = attr_i("block_size", 0);
            let zp_expr = match inputs.get(2) {
                Some(zp) if !ctx.node.input[2].is_empty() => format!("Some(&{})", zp),
                _ => "None".to_string(),
            };
            if op == "DequantizeLinear" {
                writeln!(
                    w,
                    "{}let {} = lele::kernels::dequantize_linear(&{}, &{}, {}, {}, {}, {});",
                    tab, outputs[0], inputs[0], inputs[1], zp_expr, axis, block_size, buf_expr
                )?;
            } else {
                // Saturation bounds come from `output_dtype` (opset 21+) or the
                // zero-point dtype; ONNX defaults to uint8 when neither is given.
                let zp_input = ctx.node.input.get(2).filter(|s| !s.is_empty());
                let zp_dt = zp_input
                    .and_then(|zp| ctx.known_weights.get(&crate::compiler::sanitize_name(zp)))
                    .map(|w| w.3);
                let out_dt = ctx
                    .node
                    .attribute
                    .iter()
                    .find(|a| a.name == "output_dtype")
                    .map(|a| a.i as i32)
                    .or(zp_dt)
                    // No zero point at all: the ONNX uint8 default applies.
                    .or(if zp_input.is_none() { Some(2) } else { None });
                // A zero point that is not an initializer hides its dtype.
                // Guessing uint8 would silently clamp every negative code to 0
                // on an int8 model, so refuse to compile instead.
                if out_dt.is_none() {
                    panic!(
                        "QuantizeLinear '{}': zero point '{}' is not an initializer and no \
                         output_dtype attribute is present; add output_dtype so the saturation \
                         bounds are known",
                        ctx.node.name,
                        zp_input.unwrap_or(&String::new())
                    );
                }
                let (qmin, qmax) =
                    crate::kernels::quant_range(out_dt.unwrap()).unwrap_or((0.0, 255.0));
                let kernel = if op == "FakeQuantizeLinear" {
                    "fake_quantize_linear"
                } else {
                    "quantize_linear"
                };
                writeln!(
                    w,
                    "{}let {} = lele::kernels::{}(&{}, &{}, {}, {}, {}, {:?}, {:?}, {});",
                    tab,
                    outputs[0],
                    kernel,
                    inputs[0],
                    inputs[1],
                    zp_expr,
                    axis,
                    block_size,
                    qmin,
                    qmax,
                    buf_expr
                )?;
            }
        }
        "QLinearMatMulI8" => {
            // Produced by `Compiler::fuse_qdq_matmul`, so the weight is always
            // an int8 initializer with a known blob offset. It is passed by
            // offset rather than as a `TensorView` because the runtime packs it
            // into an architecture-specific layout once and caches that.
            let weight = crate::compiler::sanitize_name(&ctx.node.input[3]);
            let Some((offset, len, shape, _)) = ctx.known_weights.get(&weight) else {
                panic!("QLinearMatMulI8 weight {weight} is not a known initializer");
            };
            writeln!(
                w,
                "{}let {} = self.qmatmul_i8(&{}, &{}, &{}, {}, {}, {}, {}, &{}, {});",
                tab,
                outputs[0],
                inputs[0],
                inputs[1],
                inputs[2],
                offset,
                len,
                shape[0],
                shape[1],
                inputs[4],
                buf_expr
            )?;
        }
        "DynamicQuantizeLinear" => {
            // The quantized tensor goes straight into its allocated workspace
            // buffer (a chunk-local one off the allocator), and the tiny scale /
            // zero-point views bind directly: copying them out used to make every
            // DQL node malloc three fresh Vecs and memcpy the tensor twice
            // (~450 copies per yolo26 image).
            if ctx.buf_expr.starts_with("&mut buf_") {
                writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, outputs[0])?;
            }
            writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, outputs[1])?;
            writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, outputs[2])?;
            writeln!(
                w,
                "{}let ({}_ref, {}_ref, {}_ref) = lele::kernels::dynamic_quantize_linear(&{}, {}, &mut buf_{}, &mut buf_{});",
                tab,
                outputs[0],
                outputs[1],
                outputs[2],
                inputs[0],
                ctx.buf_expr,
                outputs[1],
                outputs[2]
            )?;
            // Re-bind each output on its own line so `outlives_chunk` sees it: the
            // scale / zero-point views hang off chunk-local buffers, so a crossing
            // one must be copied at the boundary (one float each), and the
            // quantized tensor only pays its copy when it actually crosses a
            // chunk - inside a chunk every one of them used to copy, every time.
            writeln!(w, "{}let {} = {}_ref;", tab, outputs[0], outputs[0])?;
            writeln!(w, "{}let {} = {}_ref;", tab, outputs[1], outputs[1])?;
            writeln!(w, "{}let {} = {}_ref;", tab, outputs[2], outputs[2])?;
        }
        "Identity" | "Constant" => {
            if let Some((offset, len, shape, dt)) = ctx.known_weights.get(&outputs[0]) {
                let weight_fn = match dt {
                    1 => "weight_f32",
                    2 => "weight_u8",
                    3 => "weight_i8",
                    6 => "weight_i32",
                    7 => "weight_i64",
                    10 => "weight_f16",
                    _ => "weight_f32",
                };
                writeln!(
                    w,
                    "{}let {} = self.{}({}, {}, &{:?});",
                    tab, outputs[0], weight_fn, offset, len, shape
                )?;
            } else if let Some((ints, shape)) = ctx.int64_map.get(&ctx.node.output[0]) {
                let floats: Vec<String> =
                    ints.iter().map(|&x| format!("{:.1}", x as f32)).collect();
                writeln!(
                    w,
                    "{}let {} = lele::tensor::TensorView::from_owned(vec![{}], vec!{:?});",
                    tab,
                    outputs[0],
                    floats.join(", "),
                    shape
                )?;
            } else if op == "Identity" {
                writeln!(w, "{}let {} = {}.clone();", tab, outputs[0], inputs[0])?;
            } else {
                // More complex Constant logic
                let val = ctx
                    .node
                    .attribute
                    .iter()
                    .find(|a| a.name == "value")
                    .and_then(|a| a.t.as_ref());
                if let Some(t) = val {
                    if !t.float_data.is_empty() {
                        if t.float_data.len() > 100 {
                            writeln!(
                                w,
                                "{}let {} = lele::tensor::TensorView::empty(); // Large",
                                tab, outputs[0]
                            )?;
                        } else {
                            writeln!(
                                w,
                                "{}let {} = lele::tensor::TensorView::from_owned(vec!{:?}, vec!{:?});",
                                tab, outputs[0], t.float_data, t.dims
                            )?;
                        }
                    } else if !t.raw_data.is_empty() {
                        let floats: Vec<f32> = t
                            .raw_data
                            .chunks(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect();
                        if floats.len() > 100 {
                            writeln!(
                                w,
                                "{}let {} = lele::tensor::TensorView::empty(); // Large",
                                tab, outputs[0]
                            )?;
                        } else {
                            writeln!(
                                w,
                                "{}let {} = lele::tensor::TensorView::from_owned(vec!{:?}, vec!{:?});",
                                tab, outputs[0], floats, t.dims
                            )?;
                        }
                    } else {
                        writeln!(
                            w,
                            "{}let {} = lele::tensor::TensorView::empty();",
                            tab, outputs[0]
                        )?;
                    }
                } else {
                    writeln!(
                        w,
                        "{}let {} = lele::tensor::TensorView::empty();",
                        tab, outputs[0]
                    )?;
                }
            }
        }
        "TopK" => {
            let axis = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(-1);
            let largest = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "largest")
                .map(|a| a.i)
                .unwrap_or(1)
                != 0;
            let sorted = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "sorted")
                .map(|a| a.i)
                .unwrap_or(1)
                != 0;
            // inputs[1] is k (as a tensor). We need its value at codegen time.
            // It's typically a constant weight.
            writeln!(
                w,
                "{}let mut buf_{}_values = Vec::<f32>::new();",
                tab, outputs[0]
            )?;
            writeln!(
                w,
                "{}let mut buf_{}_indices = Vec::<f32>::new();",
                tab, outputs[0]
            )?;
            writeln!(
                w,
                "{}let ({}, {}) = lele::kernels::topk(&{}, {}.data[0] as usize, {}, {}, {}, &mut buf_{}_values, &mut buf_{}_indices);",
                tab,
                outputs[0],
                outputs[1],
                inputs[0],
                inputs[1],
                axis,
                largest,
                sorted,
                outputs[0],
                outputs[0]
            )?;
        }
        "GatherElements" => {
            let axis = ctx
                .node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(0);
            writeln!(
                w,
                "{}let {} = lele::kernels::gather_elements(&{}, &{}, {}, {});",
                tab, outputs[0], inputs[0], inputs[1], axis, buf_expr
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}
