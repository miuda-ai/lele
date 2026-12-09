use super::{Pattern, sanitize_name};
use crate::model::onnx_proto::NodeProto;

pub fn get_default_patterns() -> Vec<Pattern> {
    vec![
        Pattern {
            name: "LayerNorm".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 9 {
                    return None;
                }
                if nodes[0].op_type != "ReduceMean" {
                    return None;
                }
                if nodes[1].op_type != "Sub" {
                    return None;
                }
                if nodes[2].op_type != "Pow" {
                    return None;
                }
                if nodes[3].op_type != "ReduceMean" {
                    return None;
                }
                if nodes[4].op_type != "Add" {
                    return None;
                }
                if nodes[5].op_type != "Sqrt" {
                    return None;
                }
                if nodes[6].op_type != "Div" {
                    return None;
                }
                if nodes[7].op_type != "Mul" {
                    return None;
                }
                if nodes[8].op_type != "Add" {
                    return None;
                }
                let input = &nodes[0].input[0];
                let _mean = &nodes[0].output[0];
                if nodes[1].input[0] != *input && nodes[1].input[1] != *input {
                    return None;
                }
                let sub = &nodes[1].output[0];
                if nodes[2].input[0] != *sub {
                    return None;
                }
                let pow = &nodes[2].output[0];
                if nodes[3].input[0] != *pow {
                    return None;
                }
                let var = &nodes[3].output[0];
                if nodes[4].input[0] != *var {
                    return None;
                }
                let add_eps = &nodes[4].output[0];
                if nodes[5].input[0] != *add_eps {
                    return None;
                }
                let std = &nodes[5].output[0];
                if nodes[6].input[0] != *sub || nodes[6].input[1] != *std {
                    return None;
                }
                let norm = &nodes[6].output[0];
                if nodes[7].input[0] != *norm {
                    return None;
                }
                let scaled = &nodes[7].output[0];
                if nodes[8].input[0] != *scaled && nodes[8].input[1] != *scaled {
                    return None;
                }
                Some(9)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let input = sanitize_name(&nodes[0].input[0]);
                let get_weight = |name: &str| -> String {
                    let s = sanitize_name(name);
                    if let Some((o, l, sh, dt)) = weights.get(&s) {
                        match dt {
                            1 => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                            3 => format!("self.weight_i8({}, {}, &{:?})", o, l, sh),
                            6 => format!("self.weight_i32_f32({}, {}, &{:?})", o, l, sh),
                            7 => format!("self.weight_i64_f32({}, {}, &{:?})", o, l, sh),
                            10 => format!("self.weight_f16({}, {}, &{:?})", o, l, sh),
                            _ => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                        }
                    } else {
                        s
                    }
                };
                let _two = get_weight(&nodes[2].input[1]);
                let eps = get_weight(&nodes[4].input[1]);
                let scale = get_weight(&nodes[7].input[1]);
                let bias_name = if nodes[8].input[0] == nodes[7].output[0] {
                    &nodes[8].input[1]
                } else {
                    &nodes[8].input[0]
                };
                let bias = get_weight(bias_name);
                let output_name = sanitize_name(&nodes[8].output[0]);
                let tab = "    ".repeat(indent);
                let buf_expr = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&nodes[8].output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                writeln!(
                    w,
                    "{}let {} = self.layer_norm(&{}, {}, {}, {}, {}, {});",
                    tab, output_name, input, scale, bias, eps, _two, buf_expr
                )?;
                Ok(())
            }),
        },
        Pattern {
            name: "Quantized Linear + ReLU".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 7 {
                    return None;
                }
                // Match the quantized linear pattern first (6 nodes)
                if nodes[0].op_type != "DynamicQuantizeLinear" {
                    return None;
                }
                if nodes[1].op_type != "Mul" {
                    return None;
                }
                if nodes[2].op_type != "MatMulInteger" {
                    return None;
                }
                if nodes[3].op_type != "Cast" {
                    return None;
                }
                if nodes[4].op_type != "Mul" {
                    return None;
                }
                if nodes[5].op_type != "Add" {
                    return None;
                }
                // Then check for ReLU
                if nodes[6].op_type != "Relu" {
                    return None;
                }
                // Verify the ReLU input is the Add output
                let add_output = &nodes[5].output[0];
                if nodes[6].input[0] != *add_output {
                    return None;
                }
                // Verify the quantized linear pattern connections
                let q = &nodes[0].output[0];
                let s = &nodes[0].output[1];
                let z = &nodes[0].output[2];
                if q.is_empty() || s.is_empty() || z.is_empty() {
                    return None;
                }
                if nodes[1].input[0] != *s && nodes[1].input.get(1) != Some(s) {
                    return None;
                }
                let combined_scale = &nodes[1].output[0];
                if nodes[2].input[0] != *q {
                    return None;
                }
                if nodes[2].input.len() < 3 || nodes[2].input[2] != *z {
                    return None;
                }
                let mm = &nodes[2].output[0];
                if nodes[3].input[0] != *mm {
                    return None;
                }
                let mm_cast = &nodes[3].output[0];
                if nodes[4].input[0] != *mm_cast && nodes[4].input.get(1) != Some(mm_cast) {
                    return None;
                }
                if nodes[4].input[0] != *combined_scale
                    && nodes[4].input.get(1) != Some(combined_scale)
                {
                    return None;
                }
                let dequant = &nodes[4].output[0];
                if nodes[5].input[0] != *dequant && nodes[5].input.get(1) != Some(dequant) {
                    return None;
                }
                Some(7)
            }),
            generator: Box::new(|nodes, weights, _allocator, w, indent| {
                let input = sanitize_name(&nodes[0].input[0]);
                let get_weight = |name: &str| -> String {
                    let s = sanitize_name(name);
                    if let Some((o, l, sh, dt)) = weights.get(&s) {
                        match dt {
                            1 => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                            2 => format!("self.weight_u8({}, {}, &{:?})", o, l, sh),
                            3 => format!("self.weight_i8({}, {}, &{:?})", o, l, sh),
                            6 => format!("self.weight_i32({}, {}, &{:?})", o, l, sh),
                            7 => format!("self.weight_i64({}, {}, &{:?})", o, l, sh),
                            10 => format!("self.weight_f16({}, {}, &{:?})", o, l, sh),
                            _ => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                        }
                    } else {
                        s
                    }
                };
                let weight_int8 = get_weight(&nodes[2].input[1]);
                let s_name = &nodes[0].output[1];
                let ws_name = if nodes[1].input[0] == *s_name {
                    &nodes[1].input[1]
                } else {
                    &nodes[1].input[0]
                };
                let weight_scale = get_weight(ws_name);
                let weight_zero = get_weight(&nodes[2].input[3]);
                let dequant = &nodes[4].output[0];
                let bias_name = if nodes[5].input[0] == *dequant {
                    &nodes[5].input[1]
                } else {
                    &nodes[5].input[0]
                };
                let bias = get_weight(bias_name);
                let output_name = sanitize_name(&nodes[6].output[0]);
                let tab = "    ".repeat(indent);
                // Always allocate a new buffer for ReLU pattern since allocator doesn't know about patterns
                writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                let buf_expr = format!("&mut buf_{}", output_name);

                // Check if we can use ARM prepared weights path
                let weight_name = sanitize_name(&nodes[2].input[1]);
                if let Some((o, l, sh, dt)) = weights.get(&weight_name) {
                    if (*dt == 3 || *dt == 2) && sh.len() == 2 {
                        let k = sh[0];
                        let n = sh[1];
                        writeln!(
                            w,
                            "{}let {} = self.linear_quantized_packed(&{}, {}, {}, {}, {}, {}, {}, {}, {}, true, {});",
                            tab,
                            output_name,
                            input,
                            *o,
                            *l,
                            k,
                            n,
                            *dt == 3,
                            weight_scale,
                            weight_zero,
                            bias,
                            buf_expr
                        )?;
                        return Ok(());
                    }
                }

                writeln!(
                    w,
                    "{}let {} = self.linear_quantized_relu(&{}, {}, {}, {}, {}, {});",
                    tab, output_name, input, weight_int8, weight_scale, weight_zero, bias, buf_expr
                )?;
                Ok(())
            }),
        },
        Pattern {
            name: "Quantized Linear".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 6 {
                    return None;
                }
                // Escape hatch: LELE_NO_QFUSE=1 falls through to generic
                // per-node emission (isolating fused-kernel vs chain issues).
                if std::env::var("LELE_NO_QFUSE").ok().as_deref() == Some("1") {
                    return None;
                }
                if nodes[0].op_type != "DynamicQuantizeLinear" {
                    return None;
                }
                if nodes[1].op_type != "Mul" {
                    return None;
                }
                if nodes[2].op_type != "MatMulInteger" {
                    return None;
                }
                if nodes[3].op_type != "Cast" {
                    return None;
                }
                if nodes[4].op_type != "Mul" {
                    return None;
                }
                if nodes[5].op_type != "Add" {
                    return None;
                }
                let q = &nodes[0].output[0];
                let s = &nodes[0].output[1];
                let z = &nodes[0].output[2];
                if q.is_empty() || s.is_empty() || z.is_empty() {
                    return None;
                }
                if nodes[1].input[0] != *s && nodes[1].input.get(1) != Some(s) {
                    return None;
                }
                let combined_scale = &nodes[1].output[0];
                if nodes[2].input[0] != *q {
                    return None;
                }
                if nodes[2].input.len() < 3 || nodes[2].input[2] != *z {
                    return None;
                }
                let mm = &nodes[2].output[0];
                if nodes[3].input[0] != *mm {
                    return None;
                }
                let mm_cast = &nodes[3].output[0];
                if nodes[4].input[0] != *mm_cast && nodes[4].input.get(1) != Some(mm_cast) {
                    return None;
                }
                if nodes[4].input[0] != *combined_scale
                    && nodes[4].input.get(1) != Some(combined_scale)
                {
                    return None;
                }
                let dequant = &nodes[4].output[0];
                if nodes[5].input[0] != *dequant && nodes[5].input.get(1) != Some(dequant) {
                    return None;
                }
                Some(6)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let input = sanitize_name(&nodes[0].input[0]);
                let get_weight = |name: &str| -> String {
                    let s = sanitize_name(name);
                    if let Some((o, l, sh, dt)) = weights.get(&s) {
                        match dt {
                            1 => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                            2 => format!("self.weight_u8({}, {}, &{:?})", o, l, sh),
                            3 => format!("self.weight_i8({}, {}, &{:?})", o, l, sh),
                            6 => format!("self.weight_i32({}, {}, &{:?})", o, l, sh),
                            7 => format!("self.weight_i64({}, {}, &{:?})", o, l, sh),
                            10 => format!("self.weight_f16({}, {}, &{:?})", o, l, sh),
                            _ => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                        }
                    } else {
                        s
                    }
                };
                let weight_int8 = get_weight(&nodes[2].input[1]);
                let s_name = &nodes[0].output[1];
                let ws_name = if nodes[1].input[0] == *s_name {
                    &nodes[1].input[1]
                } else {
                    &nodes[1].input[0]
                };
                let weight_scale = get_weight(ws_name);
                let weight_zero = get_weight(&nodes[2].input[3]);
                let dequant = &nodes[4].output[0];
                let bias_name = if nodes[5].input[0] == *dequant {
                    &nodes[5].input[1]
                } else {
                    &nodes[5].input[0]
                };
                let bias = get_weight(bias_name);
                let output_name = sanitize_name(&nodes[5].output[0]);
                let tab = "    ".repeat(indent);
                // The fused kernel applies the bias per-column ([n] vector).
                // When the Add's other input is a DYNAMIC tensor (per-row or
                // element-wise, e.g. an attention bias added to every row),
                // the fused epilogue would smear row 0's values across all
                // rows (zipformer W8 bug). Dynamic-bias cases must emit the
                // unfused chain (DQL -> MMI -> dequant -> element-wise add).
                let bias_is_initializer = weights.contains_key(bias_name.as_str());
                let bias = get_weight(bias_name);
                let output_name = sanitize_name(&nodes[5].output[0]);
                let tab = "    ".repeat(indent);
                // Always allocate a fresh buffer: the allocator doesn't know this
                // pattern fused six nodes into one call, and the fused kernel reads
                // its input while writing the output — an aliased workspace buffer
                // would corrupt the layer (same hazard as the ReLU pattern above).
                writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                let buf_expr = format!("&mut buf_{}", output_name);

                // Check if we can use ARM prepared weights path
                let weight_name = sanitize_name(&nodes[2].input[1]);
                let dynamic_bias = !bias_is_initializer;
                let mut weight_o = 0usize;
                let mut weight_l = 0usize;
                let mut weight_k = 0usize;
                let mut weight_n = 0usize;
                let mut weight_signed = false;
                if let Some((o, l, sh, dt)) = weights.get(&weight_name) {
                    weight_o = *o;
                    weight_l = *l;
                    weight_signed = *dt == 3;
                    if sh.len() == 2 {
                        weight_k = sh[0];
                        weight_n = sh[1];
                    }
                }
                if !dynamic_bias {
                if let Some((o, l, sh, dt)) = weights.get(&weight_name) {
                    if (*dt == 3 || *dt == 2) && sh.len() == 2 {
                        // ARM-optimized path: use pre-packed weights
                        let k = sh[0];
                        let n = sh[1];
                        writeln!(
                            w,
                            "{}let {} = self.linear_quantized_packed(&{}, {}, {}, {}, {}, {}, {}, {}, {}, false, {});",
                            tab,
                            output_name,
                            input,
                            *o,
                            *l,
                            k,
                            n,
                            *dt == 3,
                            weight_scale,
                            weight_zero,
                            bias,
                            buf_expr
                        )?;
                        return Ok(());
                    }
                }

                writeln!(
                    w,
                    "{}let {} = self.linear_quantized(&{}, {}, {}, {}, {}, {});",
                    tab, output_name, input, weight_int8, weight_scale, weight_zero, bias, buf_expr
                )?;
                Ok(())
                } else {
                    // Dynamic element-wise bias: fused matmul with an empty
                    // bias, then the generic element-wise add (bit-verified
                    // against ORT on the zipformer W8 graph).
                    let q_name = format!("{output_name}_q");
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, q_name)?;
                    let q_buf = format!("&mut buf_{}", q_name);
                    writeln!(
                        w,
                        "{}let {} = self.linear_quantized_packed(&{}, {}, {}, {}, {}, {}, {}, {}, lele::tensor::TensorView::from_slice(&[], vec![0]), false, {});",
                        tab, q_name, input, weight_o, weight_l, weight_k, weight_n, weight_signed, weight_scale, weight_zero, q_buf
                    )?;
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::add(&{}, &{}, {});",
                        tab, output_name, q_name, bias, buf_expr
                    )?;
                    Ok(())
                }
            }),
        },
        Pattern {
            name: "Embedding Concat".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 2 {
                    return None;
                }
                if nodes[0].op_type != "ConstantOfShape" {
                    return None;
                }
                if nodes[1].op_type != "Concat" {
                    return None;
                }
                if nodes[0].output.len() != 1 {
                    return None;
                }
                let cos_out = &nodes[0].output[0];
                if nodes[1].input.len() < 2 || &nodes[1].input[1] != cos_out {
                    return None;
                }
                Some(2)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let cos_node = nodes[0];
                let concat_node = nodes[1];
                let tab = "    ".repeat(indent);
                let weight_name = sanitize_name(&concat_node.input[0]);
                let value_attr = cos_node
                    .attribute
                    .iter()
                    .find(|a| a.name == "value")
                    .and_then(|a| a.t.as_ref());
                let (value_is_int, value_f32, value_i64) = if let Some(t) = value_attr {
                    let dt = t.data_type;
                    if dt == 6 || dt == 7 || !t.int64_data.is_empty() || !t.int32_data.is_empty() {
                        let v = if !t.int64_data.is_empty() {
                            t.int64_data[0]
                        } else if !t.int32_data.is_empty() {
                            t.int32_data[0] as i64
                        } else {
                            0
                        };
                        (true, v as f32, v)
                    } else {
                        let v = if !t.float_data.is_empty() {
                            t.float_data[0]
                        } else {
                            0.0
                        };
                        (false, v, v as i64)
                    }
                } else {
                    (false, 0.0, 0)
                };
                let shape_input = sanitize_name(&cos_node.input[0]);
                let shape_expr = if let Some((o, l, s, dt)) = weights.get(&shape_input) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    format!("&self.{}({}, {}, &{:?})", loader, o, l, s)
                } else {
                    format!("&{}", shape_input)
                };
                let weight_expr = if let Some((o, l, s, dt)) = weights.get(&weight_name) {
                    let loader = if value_is_int {
                        match *dt {
                            1 => "weight_f32",
                            2 => "weight_u8",
                            3 => "weight_i8",
                            6 => "weight_i32",
                            7 => "weight_i64",
                            10 => "weight_f16",
                            _ => "weight_i64",
                        }
                    } else {
                        match *dt {
                            1 => "weight_f32",
                            2 => "weight_u8",
                            3 => "weight_i8",
                            6 => "weight_i32_f32",
                            7 => "weight_i64_f32",
                            10 => "weight_f16",
                            _ => "weight_f32",
                        }
                    };
                    format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                } else {
                    weight_name
                };
                let output_name = sanitize_name(&concat_node.output[0]);
                let buf_expr = if value_is_int {
                    // Always use a local buffer for i64 to avoid ws.buf<f32> type mismatch
                    writeln!(w, "{}let mut buf_{} = Vec::<i64>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                } else if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&concat_node.output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                if value_is_int {
                    writeln!(
                        w,
                        "{}let {} = self.embedding_concat_i64({}, {}, {}, {});",
                        tab, output_name, shape_expr, value_i64, weight_expr, buf_expr
                    )?;
                } else {
                    writeln!(
                        w,
                        "{}let {} = self.embedding_concat({}, {:.1}, {}, {});",
                        tab, output_name, shape_expr, value_f32, weight_expr, buf_expr
                    )?;
                }
                Ok(())
            }),
        },
        Pattern {
            name: "Conv + Add(bias)".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 2 {
                    return None;
                }
                let n0 = nodes[0];
                let n1 = nodes[1];
                if n0.op_type != "Conv" || n1.op_type != "Add" {
                    return None;
                }
                if n0.input.len() > 2 && !n0.input[2].is_empty() {
                    return None;
                }
                let conv_out = match n0.output.first() {
                    Some(o) => o,
                    None => return None,
                };
                let in0_match = n1.input.get(0).map(|s| s == conv_out).unwrap_or(false);
                let in1_match = n1.input.get(1).map(|s| s == conv_out).unwrap_or(false);
                if !in0_match && !in1_match {
                    return None;
                }
                Some(2)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let conv = nodes[0];
                let add = nodes[1];
                let tab = "    ".repeat(indent);
                let input = &conv.input[0];
                let weight = &conv.input[1];
                let input_s = sanitize_name(input);
                let weight_s = sanitize_name(weight);
                let input_expr = if let Some((o, l, s, dt)) = weights.get(&input_s) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                } else {
                    input_s
                };
                let (weight_expr, weight_rank, weight_shape) = if let Some((o, l, s, dt)) = weights.get(&weight_s) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    (format!("self.{}({}, {}, &{:?})", loader, o, l, s), s.len(), s.to_vec())
                } else {
                    (weight_s, 3, vec![3usize, 3, 3, 3])
                };
                let conv_out = &conv.output[0];
                let bias_name_raw = if &add.input[0] == conv_out {
                    &add.input[1]
                } else {
                    &add.input[0]
                };
                let bias_s = sanitize_name(bias_name_raw);
                // Keep BOTH spatial components: PP-OCR-family models use
                // asymmetric strides/dilations (e.g. [2,1]); broadcasting
                // ints[0] to both dims changed the output width.
                let mut strides_vec: Vec<i64> = vec![1, 1];
                let mut dilations_vec: Vec<i64> = vec![1, 1];
                let mut groups = 1;
                let mut pads_vec: Vec<i64> = vec![];
                let mut auto_pad = String::new();
                for attr in &conv.attribute {
                    match attr.name.as_str() {
                        "strides" => {
                            if !attr.ints.is_empty() {
                                strides_vec = attr.ints.clone();
                            }
                        }
                        "dilations" => {
                            if !attr.ints.is_empty() {
                                dilations_vec = attr.ints.clone();
                            }
                        }
                        "group" => groups = attr.i as usize,
                        "pads" => {
                            pads_vec = attr.ints.clone();
                        }
                        "auto_pad" => {
                            auto_pad = String::from_utf8_lossy(&attr.s).to_string();
                        }
                        _ => {}
                    }
                }
                if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") && pads_vec.is_empty() {
                    let kh = weight_shape.get(2).copied().unwrap_or(1) as i64;
                    let kw = weight_shape.get(3).copied().unwrap_or(weight_shape.get(2).copied().unwrap_or(1) as usize) as i64;
                    let dh = dilations_vec.first().copied().unwrap_or(1);
                    let dw = dilations_vec.get(1).copied().unwrap_or(dh);
                    let pad_total_h = (kh - 1) * dh;
                    let pad_total_w = (kw - 1) * dw;
                    let (pt, pb) = if auto_pad == "SAME_LOWER" {
                        (pad_total_h - pad_total_h / 2, pad_total_h / 2)
                    } else {
                        (pad_total_h / 2, pad_total_h - pad_total_h / 2)
                    };
                    let (pl, pr) = if auto_pad == "SAME_LOWER" {
                        (pad_total_w - pad_total_w / 2, pad_total_w / 2)
                    } else {
                        (pad_total_w / 2, pad_total_w - pad_total_w / 2)
                    };
                    pads_vec = vec![pt, pl, pb, pr];
                }
                let padding_arr: Vec<i64> = if !pads_vec.is_empty() {
                    pads_vec
                } else {
                    vec![0, 0, 0, 0]
                };
                let output_name = sanitize_name(&add.output[0]);
                let buf_expr = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&add.output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                if let Some((o, l, s, dt)) = weights.get(&bias_s) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    let bias_expr = format!("Some(&self.{}({}, {}, &{:?}))", loader, o, l, s);
                    if weight_rank >= 4 {
                        writeln!(
                            w,
                            "{}let {} = lele::kernels::conv2d(&{}, &{}, {}, &{:?}, {}, &{:?}, &{:?}, {});",
                            tab, output_name, input_expr, weight_expr, bias_expr,
                            &dilations_vec[..], groups, padding_arr.as_slice(), &strides_vec[..], buf_expr
                        )?;
                    } else {
                        writeln!(
                            w,
                            "{}let {} = lele::kernels::conv1d(&{}, &{}, {}, &{:?}, {}, &{:?}, &{:?}, {});",
                            tab, output_name, input_expr, weight_expr, bias_expr,
                            &dilations_vec[..1], groups, &padding_arr[..2], &strides_vec[..1], buf_expr
                        )?;
                    }
                } else {
                    let conv_out_name = sanitize_name(conv_out);
                    let conv_buf = if let Some(alloc) = allocator {
                        if let Some(&idx) = alloc.tensor_to_buffer.get(conv_out as &str) {
                            format!("&mut ws.buf_{}", idx)
                        } else {
                            writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, conv_out_name)?;
                            format!("&mut buf_{}", conv_out_name)
                        }
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, conv_out_name)?;
                        format!("&mut buf_{}", conv_out_name)
                    };
                    if weight_rank >= 4 {
                        writeln!(
                            w,
                            "{}let {} = lele::kernels::conv2d(&{}, &{}, None, &{:?}, {}, &{:?}, &{:?}, {});",
                            tab, conv_out_name, input_expr, weight_expr,
                            &dilations_vec[..], groups, padding_arr.as_slice(), &strides_vec[..], conv_buf
                        )?;
                    } else {
                        writeln!(
                            w,
                            "{}let {} = lele::kernels::conv1d(&{}, &{}, None, &{:?}, {}, &{:?}, &{:?}, {});",
                            tab, conv_out_name, input_expr, weight_expr,
                            &dilations_vec[..1], groups, &padding_arr[..2], &strides_vec[..1], conv_buf
                        )?;
                    }
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::add(&{}, &{}, {});",
                        tab, output_name, conv_out_name, bias_s, buf_expr
                    )?;
                }
                Ok(())
            }),
        },
        Pattern {
            name: "Conv + Relu".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 2 {
                    return None;
                }
                let n0 = nodes[0];
                let n1 = nodes[1];
                if n0.op_type == "Conv"
                    && n1.op_type == "Relu"
                    && n0.output.first() == n1.input.first()
                {
                    return Some(2);
                }
                None
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let conv = nodes[0];
                let tab = "    ".repeat(indent);
                let input = &conv.input[0];
                let weight = &conv.input[1];
                let input_s = sanitize_name(input);
                let weight_s = sanitize_name(weight);
                let input_expr = if let Some((o, l, s, dt)) = weights.get(&input_s) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                } else {
                    input_s
                };
                let weight_expr = if let Some((o, l, s, dt)) = weights.get(&weight_s) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    (format!("self.{}({}, {}, &{:?})", loader, o, l, s), s.len(), s.to_vec())
                } else {
                    (weight_s, 3, vec![3usize, 3, 3, 3])
                };
                let (weight_expr, weight_rank, weight_shape) = weight_expr;
                let bias = if conv.input.len() > 2 {
                    let b = &conv.input[2];
                    let b_s = sanitize_name(b);
                    if let Some((o, l, s, dt)) = weights.get(&b_s) {
                        let loader = match *dt {
                            1 => "weight_f32",
                            2 => "weight_u8",
                            3 => "weight_i8",
                            6 => "weight_i32",
                            7 => "weight_i64",
                            10 => "weight_f16",
                            _ => "weight_f32",
                        };
                        format!("Some(&self.{}({}, {}, &{:?}))", loader, o, l, s)
                    } else {
                        format!("Some(&{})", b_s)
                    }
                } else {
                    "None".to_string()
                };
                let mut strides_vec: Vec<i64> = vec![1, 1];
                let mut dilations_vec: Vec<i64> = vec![1, 1];
                let mut groups = 1;
                let mut pads_vec: Vec<i64> = vec![];
                let mut auto_pad = String::new();
                for attr in &conv.attribute {
                    match attr.name.as_str() {
                        "strides" => {
                            if !attr.ints.is_empty() {
                                strides_vec = attr.ints.clone();
                            }
                        }
                        "dilations" => {
                            if !attr.ints.is_empty() {
                                dilations_vec = attr.ints.clone();
                            }
                        }
                        "group" => groups = attr.i as usize,
                        "pads" => {
                            pads_vec = attr.ints.clone();
                        }
                        "auto_pad" => {
                            auto_pad = String::from_utf8_lossy(&attr.s).to_string();
                        }
                        _ => {}
                    }
                }
                // Compute SAME padding if auto_pad is set
                if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") && pads_vec.is_empty() {
                    let kh = weight_shape.get(2).copied().unwrap_or(1) as i64;
                    let kw = weight_shape.get(3).copied().unwrap_or(weight_shape.get(2).copied().unwrap_or(1) as usize) as i64;
                    let dh = dilations_vec.first().copied().unwrap_or(1);
                    let dw = dilations_vec.get(1).copied().unwrap_or(dh);
                    let pad_total_h = (kh - 1) * dh;
                    let pad_total_w = (kw - 1) * dw;
                    let (pt, pb) = if auto_pad == "SAME_LOWER" {
                        (pad_total_h - pad_total_h / 2, pad_total_h / 2)
                    } else {
                        (pad_total_h / 2, pad_total_h - pad_total_h / 2)
                    };
                    let (pl, pr) = if auto_pad == "SAME_LOWER" {
                        (pad_total_w - pad_total_w / 2, pad_total_w / 2)
                    } else {
                        (pad_total_w / 2, pad_total_w - pad_total_w / 2)
                    };
                    pads_vec = vec![pt, pl, pb, pr];
                }
                let padding_arr: Vec<i64> = if !pads_vec.is_empty() {
                    pads_vec
                } else {
                    vec![0, 0, 0, 0]
                };
                let output_name = sanitize_name(&nodes[1].output[0]);
                let buf_expr = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&nodes[1].output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                if weight_rank >= 4 {
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::conv2d_fused(&{}, &{}, {}, &{:?}, {}, &{:?}, &{:?}, true, {});",
                        tab,
                        output_name,
                        input_expr,
                        weight_expr,
                        bias,
                        &dilations_vec[..],
                        groups,
                        padding_arr.as_slice(),
                        &strides_vec[..],
                        buf_expr
                    )?;
                } else {
                    writeln!(
                        w,
                        "{}let {} = self.conv1d_relu({}, {}, {}, {}, {}, {}, {}, {});",
                        tab,
                        output_name,
                        input_expr,
                        weight_expr,
                        bias,
                        strides_vec.first().copied().unwrap_or(1) as usize,
                        dilations_vec.first().copied().unwrap_or(1) as usize,
                        groups,
                        padding_arr[0] as usize,
                        buf_expr
                    )?;
                }
                Ok(())
            }),
        },
        // Conv2d + Sigmoid + Mul → Conv2d with fused SiLU
        // Matches: Conv(x) → Sigmoid(conv_out) → Mul(conv_out, sigmoid_out)
        Pattern {
            name: "Conv2d + SiLU".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 3 {
                    return None;
                }
                let n0 = nodes[0];
                let n1 = nodes[1];
                let n2 = nodes[2];
                if n0.op_type != "Conv" || n1.op_type != "Sigmoid" || n2.op_type != "Mul" {
                    return None;
                }
                // Check kernel_shape — only fuse for 2D convolutions
                let kernel_shape_len = n0
                    .attribute
                    .iter()
                    .find(|a| a.name == "kernel_shape")
                    .map(|a| a.ints.len())
                    .unwrap_or(1);
                if kernel_shape_len < 2 {
                    return None;
                }
                let conv_out = &n0.output[0];
                // Sigmoid input must be conv output
                if n1.input.first() != Some(conv_out) {
                    return None;
                }
                let sig_out = &n1.output[0];
                // Mul must take conv_out and sigmoid_out (SiLU = x * sigmoid(x))
                let is_silu = (n2.input.get(0) == Some(conv_out)
                    && n2.input.get(1) == Some(sig_out))
                    || (n2.input.get(0) == Some(sig_out) && n2.input.get(1) == Some(conv_out));
                if !is_silu {
                    return None;
                }
                Some(3)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let conv = nodes[0];
                let tab = "    ".repeat(indent);
                let input = &conv.input[0];
                let weight = &conv.input[1];
                let input_s = sanitize_name(input);
                let weight_s = sanitize_name(weight);
                let get_expr =
                    |name_s: &str,
                     ws: &std::collections::HashMap<String, (usize, usize, Vec<usize>, i32)>|
                     -> String {
                        if let Some((o, l, s, dt)) = ws.get(name_s) {
                            let loader = match *dt {
                                1 => "weight_f32",
                                2 => "weight_u8",
                                3 => "weight_i8",
                                6 => "weight_i32",
                                7 => "weight_i64",
                                10 => "weight_f16",
                                _ => "weight_f32",
                            };
                            format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                        } else {
                            name_s.to_string()
                        }
                    };
                let input_expr = get_expr(&input_s, weights);
                let weight_expr = get_expr(&weight_s, weights);
                let bias = if conv.input.len() > 2 && !conv.input[2].is_empty() {
                    let b_s = sanitize_name(&conv.input[2]);
                    let b_expr = get_expr(&b_s, weights);
                    format!("Some(&{})", b_expr)
                } else {
                    "None".to_string()
                };
                let mut dilations = vec![1i64, 1];
                let mut group = 1i64;
                let mut pads = vec![0i64, 0, 0, 0];
                let mut strides = vec![1i64, 1];
                for attr in &conv.attribute {
                    match attr.name.as_str() {
                        "dilations" => dilations = attr.ints.clone(),
                        "group" => group = attr.i,
                        "pads" => pads = attr.ints.clone(),
                        "strides" => strides = attr.ints.clone(),
                        _ => {}
                    }
                }
                let output_name = sanitize_name(&nodes[2].output[0]);
                // Use the Sigmoid node's buffer for the conv2d intermediate output
                let conv_out_name = sanitize_name(&nodes[0].output[0]);
                let _conv_buf = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&nodes[0].output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(
                            w,
                            "{}let mut buf_{} = Vec::<f32>::new();",
                            tab, conv_out_name
                        )?;
                        format!("&mut buf_{}", conv_out_name)
                    }
                } else {
                    writeln!(
                        w,
                        "{}let mut buf_{} = Vec::<f32>::new();",
                        tab, conv_out_name
                    )?;
                    format!("&mut buf_{}", conv_out_name)
                };
                let silu_buf = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&nodes[2].output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                // Emit fused Conv2d + SiLU (single pass: GEMM output → bias → silu → store)
                writeln!(
                    w,
                    "{}let {} = lele::kernels::conv2d_silu(&{}, &{}, {}, &{:?}, {}, &{:?}, &{:?}, {});",
                    tab,
                    output_name,
                    input_expr,
                    weight_expr,
                    bias,
                    dilations,
                    group,
                    pads,
                    strides,
                    silu_buf
                )?;
                Ok(())
            }),
        },
        // Interleaved triple SiLU: Sig(A) → Sig(B) → Sig(C) → Mul(A,sigA) → Mul(B,sigB) → Mul(C,sigC)
        Pattern {
            name: "Triple SiLU".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 6 {
                    return None;
                }
                let (n0, n1, n2, n3, n4, n5) =
                    (nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5]);
                if n0.op_type != "Sigmoid"
                    || n1.op_type != "Sigmoid"
                    || n2.op_type != "Sigmoid"
                    || n3.op_type != "Mul"
                    || n4.op_type != "Mul"
                    || n5.op_type != "Mul"
                {
                    return None;
                }
                // Check SiLU pattern for each pair
                let check_silu = |sig: &NodeProto, mul: &NodeProto| -> bool {
                    let sig_in = &sig.input[0];
                    let sig_out = &sig.output[0];
                    (mul.input.get(0) == Some(sig_in) && mul.input.get(1) == Some(sig_out))
                        || (mul.input.get(0) == Some(sig_out) && mul.input.get(1) == Some(sig_in))
                };
                if check_silu(n0, n3) && check_silu(n1, n4) && check_silu(n2, n5) {
                    Some(6)
                } else {
                    None
                }
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let tab = "    ".repeat(indent);
                let get_input = |node_idx: usize| -> String {
                    let input_s = sanitize_name(&nodes[node_idx].input[0]);
                    if let Some((o, l, s, dt)) = weights.get(&input_s) {
                        let loader = match *dt {
                            1 => "weight_f32",
                            2 => "weight_u8",
                            3 => "weight_i8",
                            6 => "weight_i32",
                            7 => "weight_i64",
                            10 => "weight_f16",
                            _ => "weight_f32",
                        };
                        format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                    } else {
                        input_s
                    }
                };
                let get_buf = |out_key: &str,
                               name: &str,
                               tab: &str,
                               w: &mut dyn std::io::Write,
                               allocator: Option<&super::Allocator>|
                 -> std::io::Result<String> {
                    if let Some(alloc) = allocator {
                        if let Some(&idx) = alloc.tensor_to_buffer.get(out_key) {
                            return Ok(format!("&mut ws.buf_{}", idx));
                        }
                    }
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, name)?;
                    Ok(format!("&mut buf_{}", name))
                };
                // Three SiLU calls: (sig[0]+mul[3]), (sig[1]+mul[4]), (sig[2]+mul[5])
                for (sig_idx, mul_idx) in [(0, 3), (1, 4), (2, 5)] {
                    let input = get_input(sig_idx);
                    let out_name = sanitize_name(&nodes[mul_idx].output[0]);
                    let buf = get_buf(&nodes[mul_idx].output[0], &out_name, &tab, w, allocator)?;
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::silu(&{}, {});",
                        tab, out_name, input, buf
                    )?;
                }
                Ok(())
            }),
        },
        // Interleaved double SiLU: Sigmoid(A) → Sigmoid(B) → Mul(A, sig_A) → Mul(B, sig_B)
        // Common in YOLO architectures where the ONNX exporter batches Sigmoids
        Pattern {
            name: "Double SiLU".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 4 {
                    return None;
                }
                let (n0, n1, n2, n3) = (nodes[0], nodes[1], nodes[2], nodes[3]);
                if n0.op_type != "Sigmoid"
                    || n1.op_type != "Sigmoid"
                    || n2.op_type != "Mul"
                    || n3.op_type != "Mul"
                {
                    return None;
                }
                let sig_a_in = &n0.input[0];
                let sig_a_out = &n0.output[0];
                let sig_b_in = &n1.input[0];
                let sig_b_out = &n1.output[0];
                // Mul(A, sig_A)
                let mul_a_ok = (n2.input.get(0) == Some(sig_a_in)
                    && n2.input.get(1) == Some(sig_a_out))
                    || (n2.input.get(0) == Some(sig_a_out) && n2.input.get(1) == Some(sig_a_in));
                // Mul(B, sig_B)
                let mul_b_ok = (n3.input.get(0) == Some(sig_b_in)
                    && n3.input.get(1) == Some(sig_b_out))
                    || (n3.input.get(0) == Some(sig_b_out) && n3.input.get(1) == Some(sig_b_in));
                if mul_a_ok && mul_b_ok { Some(4) } else { None }
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let tab = "    ".repeat(indent);
                let get_input = |node_idx: usize| -> String {
                    let input_s = sanitize_name(&nodes[node_idx].input[0]);
                    if let Some((o, l, s, dt)) = weights.get(&input_s) {
                        let loader = match *dt {
                            1 => "weight_f32",
                            2 => "weight_u8",
                            3 => "weight_i8",
                            6 => "weight_i32",
                            7 => "weight_i64",
                            10 => "weight_f16",
                            _ => "weight_f32",
                        };
                        format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                    } else {
                        input_s
                    }
                };
                let get_buf = |out_key: &str,
                               name: &str,
                               tab: &str,
                               w: &mut dyn std::io::Write,
                               allocator: Option<&super::Allocator>|
                 -> std::io::Result<String> {
                    if let Some(alloc) = allocator {
                        if let Some(&idx) = alloc.tensor_to_buffer.get(out_key) {
                            return Ok(format!("&mut ws.buf_{}", idx));
                        }
                    }
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, name)?;
                    Ok(format!("&mut buf_{}", name))
                };
                // SiLU for first pair (nodes[0] Sigmoid + nodes[2] Mul)
                let input_a = get_input(0);
                let out_a = sanitize_name(&nodes[2].output[0]);
                let buf_a = get_buf(&nodes[2].output[0], &out_a, &tab, w, allocator)?;
                writeln!(
                    w,
                    "{}let {} = lele::kernels::silu(&{}, {});",
                    tab, out_a, input_a, buf_a
                )?;
                // SiLU for second pair (nodes[1] Sigmoid + nodes[3] Mul)
                let input_b = get_input(1);
                let out_b = sanitize_name(&nodes[3].output[0]);
                let buf_b = get_buf(&nodes[3].output[0], &out_b, &tab, w, allocator)?;
                writeln!(
                    w,
                    "{}let {} = lele::kernels::silu(&{}, {});",
                    tab, out_b, input_b, buf_b
                )?;
                Ok(())
            }),
        },
        // Sigmoid + Mul → SiLU (standalone, not preceded by Conv)
        // Matches: Sigmoid(x) → Mul(x, sigmoid_out)
        // Opt-in (LELE_FUSE_SWISH=1): the fusion changes buffer lifetimes and
        // trips whole-struct borrow conflicts in some generated graphs
        // (SenseVoice), for a sub-1% win. Kept for the graphs where it is
        // verified (zipformer).
        Pattern {
            // zipformer's activation: x * sigmoid(x - shift), written as
            // Sub(x, c) -> Sigmoid -> Mul(x, sig). With a scalar shift this
            // fuses three passes over the tensor into one; anything else
            // falls back to the three ops.
            name: "Swish shift".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if std::env::var("LELE_FUSE_SWISH").ok().as_deref() != Some("1") {
                    return None;
                }
                if nodes.len() < 3 {
                    return None;
                }
                let (sub, sig, mul) = (nodes[0], nodes[1], nodes[2]);
                if sub.op_type != "Sub" || sig.op_type != "Sigmoid" || mul.op_type != "Mul" {
                    return None;
                }
                let x = &sub.input[0];
                let sub_out = &sub.output[0];
                if sig.input.get(0) != Some(sub_out) {
                    return None;
                }
                let sig_out = &sig.output[0];
                let threads_x = (mul.input.get(0) == Some(x) && mul.input.get(1) == Some(sig_out))
                    || (mul.input.get(0) == Some(sig_out) && mul.input.get(1) == Some(x));
                if !threads_x || sub.input.get(1) == Some(x) {
                    return None;
                }
                Some(3)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let tab = "    ".repeat(indent);
                let resolve = |name: &str| -> String {
                    if let Some((o, l, s, dt)) = weights.get(name) {
                        let loader = match *dt {
                            1 => "weight_f32",
                            2 => "weight_u8",
                            3 => "weight_i8",
                            6 => "weight_i32",
                            7 => "weight_i64",
                            10 => "weight_f16",
                            _ => "weight_f32",
                        };
                        format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                    } else {
                        name.to_string()
                    }
                };
                let x_expr = resolve(&sanitize_name(&nodes[0].input[0]));
                let shift_expr = resolve(&sanitize_name(&nodes[0].input[1]));
                // Workspace buffer if the allocator has one, else a local Vec
                // (whose declaration is collected and emitted up front).
                let mut local_decls = Vec::new();
                // Bare buffer expression: `&mut {bare}` at an output site,
                // `&{bare}` at an input site.
                let out_buf = |name: &str, local_decls: &mut Vec<String>| -> String {
                    if let Some(alloc) = allocator {
                        if let Some(&idx) = alloc.tensor_to_buffer.get(name) {
                            return format!("ws.buf_{}", idx);
                        }
                    }
                    let local = sanitize_name(name);
                    local_decls.push(local.clone());
                    format!("buf_{}", local)
                };
                let sub_out = out_buf(&nodes[0].output[0], &mut local_decls);
                let sig_out = out_buf(&nodes[1].output[0], &mut local_decls);
                let mul_out = out_buf(&nodes[2].output[0], &mut local_decls);
                for local in &local_decls {
                    writeln!(w, "{}let mut {} = Vec::<f32>::new();", tab, local)?;
                }
                // The shift must be a scalar initializer for the fused kernel;
                // look it up by its pre-sanitized weight entry.
                let shift_key = sanitize_name(&nodes[0].input[1]);
                let scalar = weights
                    .get(&shift_key)
                    .map(|(_, len, shape, _)| *len == 4 && shape.is_empty())
                    .unwrap_or(false);
                let output_name = sanitize_name(&nodes[2].output[0]);
                if scalar {
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::swish_shift(&{}, {}.data[0], &mut {});",
                        tab, output_name, x_expr, shift_expr, mul_out
                    )?;
                } else {
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::sub(&{}, &{}, &mut {});",
                        tab, sanitize_name(&nodes[0].output[0]), x_expr, shift_expr, sub_out
                    )?;
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::sigmoid(&{}, &mut {});",
                        tab, sanitize_name(&nodes[1].output[0]), sub_out, sig_out
                    )?;
                    writeln!(
                        w,
                        "{}let {} = lele::kernels::mul(&{}, &{}, &mut {});",
                        tab, output_name, x_expr, sig_out, mul_out
                    )?;
                }
                Ok(())
            }),
        },
        Pattern {
            name: "SiLU".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 2 {
                    return None;
                }
                let n0 = nodes[0];
                let n1 = nodes[1];
                if n0.op_type != "Sigmoid" || n1.op_type != "Mul" {
                    return None;
                }
                let sig_input = &n0.input[0];
                let sig_out = &n0.output[0];
                // Mul must take original input and sigmoid output
                let is_silu = (n1.input.get(0) == Some(sig_input)
                    && n1.input.get(1) == Some(sig_out))
                    || (n1.input.get(0) == Some(sig_out) && n1.input.get(1) == Some(sig_input));
                if !is_silu {
                    return None;
                }
                Some(2)
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let tab = "    ".repeat(indent);
                let input_s = sanitize_name(&nodes[0].input[0]);
                let input_expr = if let Some((o, l, s, dt)) = weights.get(&input_s) {
                    let loader = match *dt {
                        1 => "weight_f32",
                        2 => "weight_u8",
                        3 => "weight_i8",
                        6 => "weight_i32",
                        7 => "weight_i64",
                        10 => "weight_f16",
                        _ => "weight_f32",
                    };
                    format!("self.{}({}, {}, &{:?})", loader, o, l, s)
                } else {
                    input_s
                };
                let output_name = sanitize_name(&nodes[1].output[0]);
                let buf_expr = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&nodes[1].output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                writeln!(
                    w,
                    "{}let {} = lele::kernels::silu(&{}, {});",
                    tab, output_name, input_expr, buf_expr
                )?;
                Ok(())
            }),
        },
        Pattern {
            name: "Linear".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 2 {
                    return None;
                }
                if nodes[0].op_type == "MatMul"
                    && nodes[1].op_type == "Add"
                    && (nodes[0].output[0] == nodes[1].input[0]
                        || nodes[0].output[0] == nodes[1].input[1])
                {
                    return Some(2);
                }
                None
            }),
            generator: Box::new(|nodes, weights, allocator, w, indent| {
                let mm = nodes[0];
                let add = nodes[1];
                let tab = "    ".repeat(indent);
                let input = sanitize_name(&mm.input[0]);
                let getter = |name: &str| -> String {
                    let s = sanitize_name(name);
                    if let Some((o, l, sh, dt)) = weights.get(&s) {
                        match dt {
                            1 => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                            3 => format!("self.weight_i8({}, {}, &{:?})", o, l, sh),
                            10 => format!("self.weight_f16({}, {}, &{:?})", o, l, sh),
                            _ => format!("self.weight_f32({}, {}, &{:?})", o, l, sh),
                        }
                    } else {
                        s
                    }
                };
                let weight = getter(&mm.input[1]);
                let bias_name = if add.input[0] == mm.output[0] {
                    &add.input[1]
                } else {
                    &add.input[0]
                };
                let bias = getter(bias_name);
                let output_name = sanitize_name(&add.output[0]);
                let buf_expr = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&add.output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                writeln!(
                    w,
                    "{}let {} = self.linear(&{}, &{}, &{}, {});",
                    tab, output_name, input, weight, bias, buf_expr
                )?;
                Ok(())
            }),
        },
        Pattern {
            name: "GELU (Erf)".to_string(),
            matcher: Box::new(|nodes: &[&NodeProto]| -> Option<usize> {
                if nodes.len() < 5 {
                    return None;
                }
                if nodes[0].op_type != "Div" { return None; }
                if nodes[1].op_type != "Erf" { return None; }
                if nodes[2].op_type != "Add" { return None; }
                if nodes[3].op_type != "Mul" { return None; }
                if nodes[4].op_type != "Mul" { return None; }
                let gelu_input = &nodes[0].input[0];
                let div_out = &nodes[0].output[0];
                if nodes[1].input[0] != *div_out { return None; }
                let erf_out = &nodes[1].output[0];
                let add_out = &nodes[2].output[0];
                let uses_erf = nodes[2].input[0] == *erf_out || nodes[2].input[1] == *erf_out;
                if !uses_erf { return None; }
                let mul1_out = &nodes[3].output[0];
                let uses_add = nodes[3].input[0] == *add_out || nodes[3].input[1] == *add_out;
                if !uses_add { return None; }
                let chains = nodes[4].input[0] == *mul1_out || nodes[4].input[1] == *mul1_out;
                if !chains { return None; }
                // The two Muls apply the GELU input and the 0.5 scale in either
                // order: `(x * (1 + erf)) * 0.5` or `x * (0.5 * (1 + erf))`.
                // Exactly one of them must take the input; the other takes the
                // constant.
                let mul1_uses_input = nodes[3].input[0] == *gelu_input || nodes[3].input[1] == *gelu_input;
                let mul2_uses_input = nodes[4].input[0] == *gelu_input || nodes[4].input[1] == *gelu_input;
                if mul1_uses_input == mul2_uses_input { return None; }
                Some(5)
            }),
            generator: Box::new(|nodes, _weights, allocator, w, indent| {
                let input = sanitize_name(&nodes[0].input[0]);
                let output_name = sanitize_name(&nodes[4].output[0]);
                let tab = "    ".repeat(indent);
                let buf_expr = if let Some(alloc) = allocator {
                    if let Some(&idx) = alloc.tensor_to_buffer.get(&nodes[4].output[0]) {
                        format!("&mut ws.buf_{}", idx)
                    } else {
                        writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                        format!("&mut buf_{}", output_name)
                    }
                } else {
                    writeln!(w, "{}let mut buf_{} = Vec::<f32>::new();", tab, output_name)?;
                    format!("&mut buf_{}", output_name)
                };
                writeln!(
                    w,
                    "{}let {} = lele::kernels::gelu_erf(&{}, {});",
                    tab, output_name, input, buf_expr
                )?;
                Ok(())
            }),
        },
    ]
}

#[cfg(test)]
mod gelu_pattern_tests {
    use super::*;
    use crate::model::onnx_proto::NodeProto;

    fn node(op: &str, inputs: &[&str], output: &str) -> NodeProto {
        NodeProto {
            op_type: op.to_string(),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: vec![output.to_string()],
            ..Default::default()
        }
    }

    fn matches(nodes: &[NodeProto]) -> Option<usize> {
        let pattern = get_default_patterns()
            .into_iter()
            .find(|p| p.name == "GELU (Erf)")
            .expect("GELU (Erf) pattern");
        let refs: Vec<&NodeProto> = nodes.iter().collect();
        (pattern.matcher)(&refs)
    }

    /// `(x * (1 + erf(x / sqrt2))) * 0.5`
    #[test]
    fn matches_scale_applied_last() {
        let nodes = [
            node("Div", &["x", "sqrt2"], "d"),
            node("Erf", &["d"], "e"),
            node("Add", &["e", "one"], "a"),
            node("Mul", &["x", "a"], "m1"),
            node("Mul", &["m1", "half"], "y"),
        ];
        assert_eq!(matches(&nodes), Some(5));
    }

    /// `x * (0.5 * (1 + erf(x / sqrt2)))`, which is what torch.onnx emits.
    #[test]
    fn matches_scale_applied_first() {
        let nodes = [
            node("Div", &["x", "sqrt2"], "d"),
            node("Erf", &["d"], "e"),
            node("Add", &["e", "one"], "a"),
            node("Mul", &["half", "a"], "m1"),
            node("Mul", &["x", "m1"], "y"),
        ];
        assert_eq!(matches(&nodes), Some(5));
    }

    #[test]
    fn rejects_chain_that_never_multiplies_by_the_input() {
        // Both Muls take constants, so this is not GELU of `x`.
        let nodes = [
            node("Div", &["x", "sqrt2"], "d"),
            node("Erf", &["d"], "e"),
            node("Add", &["e", "one"], "a"),
            node("Mul", &["half", "a"], "m1"),
            node("Mul", &["m1", "half"], "y"),
        ];
        assert_eq!(matches(&nodes), None);
    }

    #[test]
    fn rejects_chain_that_multiplies_by_the_input_twice() {
        let nodes = [
            node("Div", &["x", "sqrt2"], "d"),
            node("Erf", &["d"], "e"),
            node("Add", &["e", "one"], "a"),
            node("Mul", &["x", "a"], "m1"),
            node("Mul", &["x", "m1"], "y"),
        ];
        assert_eq!(matches(&nodes), None);
    }

    #[test]
    fn rejects_second_mul_that_does_not_consume_the_first() {
        let nodes = [
            node("Div", &["x", "sqrt2"], "d"),
            node("Erf", &["d"], "e"),
            node("Add", &["e", "one"], "a"),
            node("Mul", &["half", "a"], "m1"),
            node("Mul", &["x", "other"], "y"),
        ];
        assert_eq!(matches(&nodes), None);
    }
}
