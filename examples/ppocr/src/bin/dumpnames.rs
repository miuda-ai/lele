fn main() {
    let model = lele::model::OnnxModel::load("/tmp/opencode/zip_w8_ZipformerEncoder.onnx").unwrap();
    let g = model.proto.graph.as_ref().unwrap();
    // find the node producing tensor "721" and its input chain
    let mut target = 0usize;
    for (i, n) in g.node.iter().enumerate() {
        if n.output.iter().any(|o| o == "721") { target = i; break; }
    }
    println!("tensor 721 produced by node {target}");
    for j in target.saturating_sub(10)..=(target + 2).min(g.node.len() - 1) {
        let n = &g.node[j];
        println!("  {} {} {:?} -> {:?}{}", j, n.op_type, n.input, n.output,
            n.attribute.iter().map(|a| format!(" {}={:?}", a.name, if a.ints.is_empty() { format!("i={}", a.i) } else { format!("ints={:?}", a.ints) })).collect::<String>());
        if j >= target.saturating_sub(12) && j <= target + 2 {
            eprintln!("      [node {} {} attrs={}]", j, n.op_type, n.attribute.len());
            for attr in &n.attribute {
                eprintln!("      attr '{}' type={} i={} ints={:?} floats={:?}", attr.name, attr.r#type, attr.i, attr.ints, attr.floats);
                if let Some(t) = &attr.t {
                    let vals = if !t.int64_data.is_empty() { format!("{:?}", &t.int64_data[..t.int64_data.len().min(6)]) }
                        else if !t.float_data.is_empty() { format!("{:?}", &t.float_data[..t.float_data.len().min(6)]) }
                        else if !t.raw_data.is_empty() && t.raw_data.len() <= 64 {
                            let mut o8 = Vec::new(); let mut o4 = Vec::new();
                            for b in t.raw_data.chunks_exact(8) { o8.push(i64::from_le_bytes(b.try_into().unwrap())); }
                            for b in t.raw_data.chunks_exact(4) { o4.push(f32::from_le_bytes(b.try_into().unwrap())); }
                            format!("i64={:?} f32={:?}", &o8[..o8.len().min(6)], &o4[..o4.len().min(6)])
                        } else { format!("{} bytes", t.raw_data.len()) };
                    println!("      attr {} tensor dims={:?} dtype={} vals={}", attr.name, t.dims, t.data_type, vals);
                }
            }
        }
    }
}
