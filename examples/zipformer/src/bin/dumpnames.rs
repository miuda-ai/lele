// Numerical probe: fused qlinear_dynamic vs generic DQL->MMI->dequant chain vs f32 ref.
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let model = lele::model::OnnxModel::load(&path).unwrap();
    let g = model.proto.graph.as_ref().unwrap();

    // Find the first MatMul with a 2D initializer weight (encoder embed: MatMul_39).
    let inits: std::collections::HashMap<String, &lele::model::onnx_proto::TensorProto> = g
        .initializer
        .iter()
        .map(|i| (i.name.clone(), i))
        .collect();
    let mut target = None;
    for n in g.node.iter() {
        if n.op_type == "MatMul" && n.input.len() == 2 {
            if let Some(w) = inits.get(&n.input[1]) {
                if w.dims.len() == 2 && w.dims[0] > 16 {
                    target = Some((n.input[0].clone(), w.dims[0] as usize, w.dims[1] as usize));
                    println!("layer: {} in={} w={} dims={:?}", n.name, n.input[0], n.input[1], w.dims);
                    break;
                }
            }
        }
    }
    let (inp, k, n) = target.expect("no matmul found");

    // Deterministic synthetic activation shaped [3, k] (batched like the real graph).
    let m = 3usize;
    let mut x = Vec::with_capacity(m * k);
    let mut st = 12345u64;
    for _ in 0..m * k {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        x.push((((st >> 33) as i32 % 20000) as f32 - 10000.0) / 10000.0 * 3.0);
    }

    // f32 reference: x @ w + bias
    let wname = g
        .node
        .iter()
        .find(|nd| nd.op_type == "MatMul" && nd.input[0] == inp)
        .map(|nd| nd.input[1].clone())
        .unwrap();
    let w = inits.get(&wname).unwrap();
    let (wd, _) = lele::model::tensor_to_array(w).unwrap();
    let mut refr = vec![0f32; m * n];
    for b in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for i in 0..k {
                acc += x[b * k + i] * wd[i * n + j];
            }
            refr[b * n + j] = acc;
        }
    }

    // Weight quantization, exactly like quantize_matmul_weights.
    let max_abs = wd.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let wscale = max_abs / 127.0;
    let q8: Vec<i8> = wd
        .iter()
        .map(|&v| ((v / wscale).round() as i32).clamp(-127, 127) as i8)
        .collect();
    let q8_bytes: Vec<u8> = q8.iter().map(|&v| v as u8).collect();

    // (b) Generic chain emulation: DQL -> MMI(zp_a=0? no, real zp) -> dequant.
    let (scale, zp) = {
        // dynamic_quant_params is private; emulate ONNX DynamicQuantizeLinear.
        let lo = x.iter().fold(f32::MAX, |a, &v| a.min(v));
        let hi = x.iter().fold(f32::MIN, |a, &v| a.max(v));
        let scale = (hi - lo) / 255.0;
        let zp = ((-lo / scale).round() as i32).clamp(0, 255);
        (scale, zp)
    };
    let mut mmi = vec![0i32; m * n];
    for b in 0..m {
        for j in 0..n {
            let mut acc = 0i32;
            for i in 0..k {
                let a = ((x[b * k + i] / scale).round() as i32 + zp).clamp(0, 255);
                acc += (a - zp) * (q8[i * n + j] as i32);
            }
            mmi[b * n + j] = acc;
        }
    }
    let combined = scale * wscale;
    let mut chainr: Vec<f32> = mmi.iter().map(|&v| v as f32 * combined).collect();

    // (c) Fused kernel path.
    let xw = lele::tensor::TensorView::from_slice(&x, vec![m, k]);
    let wq = lele::kernels::QWeights::new(&q8_bytes, k, n, true, &[0], &[wscale]);
    let mut fused = Vec::new();
    let fv = lele::kernels::qlinear_dynamic(&xw, &wq, None, false, &mut fused);

    // Compare.
    let stats = |name: &str, a: &[f32], b: &[f32]| {
        let err: f32 = a.iter().zip(b).map(|(p, q)| (p - q).abs()).sum::<f32>() / a.len() as f32;
        let rel = err / (a.iter().map(|v| v.abs()).sum::<f32>() / a.len() as f32).max(1e-9);
        println!("{name}: mae={err:.6} rel={rel:.4} first3={:?}", &b[..3]);
    };
    println!("scale={scale:.6} zp={zp} wscale={wscale:.6} combined={combined:.6}");
    stats("ref-vs-chain", &refr, &chainr);
    stats("ref-vs-fused", &refr, &fv.data);
    stats("chain-vs-fused", &chainr, &fv.data);
}
