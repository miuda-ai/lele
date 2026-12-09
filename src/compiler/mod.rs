use crate::model::onnx_proto::{type_proto, tensor_shape_proto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use crate::model::tensor_to_array;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::io::Write;
/// Handler callback for custom operator code generation.
/// Args:
/// - node: The ONNX NodeProto
/// - inputs: List of Rust variable names for inputs (e.g. `["op_1_out", "state_in"]`)
/// - outputs: List of Rust variable names for outputs (e.g. `["op_5_out"]`)
/// - buffer: The code string to access the output buffer (e.g. `"&mut ws.buf_3"` or `"&mut buf_X"`)
/// - writer: The output writer
/// - indent: Current indentation level
pub type OpHandler = Box<
    dyn Fn(&NodeProto, &[String], &[String], &str, &mut dyn Write, usize) -> std::io::Result<()>,
>;
pub type PatternMatcher = Box<dyn Fn(&[&NodeProto]) -> Option<usize>>;
pub type PatternGenerator = Box<
    dyn Fn(
        &[&NodeProto],
        &HashMap<String, (usize, usize, Vec<usize>, i32)>,
        Option<&Allocator>,
        &mut dyn Write,
        usize,
    ) -> std::io::Result<()>,
>;
pub struct Pattern {
    pub name: String,
    pub matcher: PatternMatcher,
    pub generator: PatternGenerator,
}
pub struct CompilationResult {
    pub code: String,
    pub weights: Vec<u8>,
    /// Content hash -> (offset, length) for every distinct weight blob written.
    /// Feed this back through [`Compiler::with_shared_weights`] so a second model
    /// that owns the same tensors reuses their bytes instead of duplicating them.
    pub content_hashes: HashMap<u64, (usize, usize)>,
}

/// A weights blob plus its content index, used to share tensors between models
/// (e.g. a prefill and a decode-step graph built from the same transformer).
pub struct SharedWeights {
    pub blob: Vec<u8>,
    pub content_hashes: HashMap<u64, (usize, usize)>,
}

impl SharedWeights {
    /// Seed a shared blob from a previously compiled model.
    pub fn from_result(result: &CompilationResult) -> Self {
        Self {
            blob: result.weights.clone(),
            content_hashes: result.content_hashes.clone(),
        }
    }
}
pub struct Allocator {
    // Maps tensor name -> Buffer Index
    pub tensor_to_buffer: HashMap<String, usize>,
    pub num_buffers: usize,
}
// Helper to identify nodes uniquely across recursion
struct NodeVisitor<'a> {
    id_counter: usize,
    // Map tensor name -> List of Node IDs that use it
    uses: HashMap<String, Vec<usize>>,
    // Map Node ID -> NodeProto
    node_map: HashMap<usize, &'a NodeProto>,
    // Map Node ID -> outputs
    node_outputs: HashMap<usize, Vec<String>>,
    // Map Node ID -> inputs
    node_inputs: HashMap<usize, Vec<String>>,
    // Map alias -> sources (e.g. If_out -> [Then_out, Else_out])
    aliases: HashMap<String, Vec<String>>,
}
impl<'a> NodeVisitor<'a> {
    fn new() -> Self {
        Self {
            id_counter: 0,
            uses: HashMap::new(),
            node_map: HashMap::new(),
            node_outputs: HashMap::new(),
            node_inputs: HashMap::new(),
            aliases: HashMap::new(),
        }
    }
    fn visit(&mut self, graph: &'a GraphProto) {
        for node in &graph.node {
            let id = self.id_counter;
            self.id_counter += 1;
            self.node_map.insert(id, node);
            self.node_outputs.insert(id, node.output.clone());
            self.node_inputs.insert(id, node.input.clone());
            for input in &node.input {
                self.uses.entry(input.clone()).or_default().push(id);
            }
            // Recurse for subgraphs (If, Loop, Scan) in DETERMINISTIC ORDER matching generation
            if node.op_type == "If" {
                let then_g = node
                    .attribute
                    .iter()
                    .find(|a| a.name == "then_branch")
                    .and_then(|a| a.g.as_ref());
                let else_g = node
                    .attribute
                    .iter()
                    .find(|a| a.name == "else_branch")
                    .and_then(|a| a.g.as_ref());
                // Record aliases
                for (i, out_name) in node.output.iter().enumerate() {
                    let mut sources = Vec::new();
                    if let Some(g) = then_g
                        && i < g.output.len()
                    {
                        sources.push(g.output[i].name.clone());
                    }
                    if let Some(g) = else_g
                        && i < g.output.len()
                    {
                        sources.push(g.output[i].name.clone());
                    }
                    if !sources.is_empty() {
                        self.aliases.insert(out_name.clone(), sources);
                    }
                }
                if let Some(g) = then_g {
                    self.visit(g);
                }
                if let Some(g) = else_g {
                    self.visit(g);
                }
            } else if node.op_type == "Loop" {
                let body = node
                    .attribute
                    .iter()
                    .find(|a| a.name == "body")
                    .and_then(|a| a.g.as_ref());
                // For Loop, output [i] corresponds to scan_output.
                // The main outputs are N iteration outputs + K scan outputs?
                // For simplicity, just aliasing implicit body outputs is harder because naming convention relies on scan_outputs.
                // Silero VAD mostly uses If, let's stick to If for now. Code generation for Loop is complex.
                if let Some(g) = body {
                    self.visit(g);
                }
            } else {
                // Record Zero-Copy Aliases
                if matches!(
                    node.op_type.as_str(),
                    "Squeeze" | "Unsqueeze" | "Reshape" | "Identity" | "Flatten" | "Cast"
                ) && !node.input.is_empty()
                    && !node.output.is_empty()
                {
                    self.aliases
                        .insert(node.output[0].clone(), vec![node.input[0].clone()]);
                }
                for attr in &node.attribute {
                    if let Some(g) = &attr.g {
                        self.visit(g);
                    }
                }
            }
        }
    }
}
pub(crate) struct AnalysisData {
    pub death_time: HashMap<String, usize>,
    pub uses: HashMap<String, Vec<usize>>,
}
fn solve_allocation(graph: &GraphProto, outputs: &[String]) -> (Allocator, AnalysisData) {
    let mut visitor = NodeVisitor::new();
    visitor.visit(graph);
    // Add graph outputs as "uses" at infinity (max_id)
    let max_id = visitor.id_counter;
    for out in outputs {
        visitor.uses.entry(out.clone()).or_default().push(max_id);
    }
    // Liveness Analysis
    let mut death_time = HashMap::new();
    for (name, uses) in &visitor.uses {
        if let Some(max) = uses.iter().max() {
            death_time.insert(name.clone(), *max);
        }
    }
    // Propagate aliases backwards
    // If output X aliases Y, then Y must live as long as X.
    let mut changed = true;
    while changed {
        changed = false;
        for (alias, sources) in &visitor.aliases {
            let alias_death = *death_time.get(alias).unwrap_or(&0);
            for source in sources {
                let source_death = *death_time.get(source).unwrap_or(&0);
                if alias_death > source_death {
                    death_time.insert(source.clone(), alias_death);
                    changed = true;
                }
            }
        }
    }
    let mut free_buffers: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    let mut active_allocations: HashMap<String, usize> = HashMap::new();
    let mut all_allocations: HashMap<String, usize> = HashMap::new();
    let mut max_buffers = 0;
    for id in 0..visitor.id_counter {
        // Release buffers
        let mut to_remove = Vec::new();
        for (tensor, &buf_idx) in &active_allocations {
            let die_at = *death_time.get(tensor).unwrap_or(&usize::MAX);
            if die_at < id {
                to_remove.push((tensor.clone(), buf_idx));
            }
        }
        for (t, b) in to_remove {
            active_allocations.remove(&t);
            free_buffers.push(Reverse(b));
        }
        // Allocate output buffers
        if let Some(node_outputs) = visitor.node_outputs.get(&id) {
            for out in node_outputs {
                if out.is_empty() {
                    continue;
                }
                // Check if this output aliases a source
                let mut alias_idx = None;
                if let Some(sources) = visitor.aliases.get(out) {
                    // Try to find the buffer of the source
                    // Since we propagated liveness, the source buffer should be active
                    // For single source aliases (Identity etc)
                    if let Some(src) = sources.first() {
                        if let Some(&idx) = active_allocations.get(src) {
                            alias_idx = Some(idx);
                        } else if let Some(&_idx) = all_allocations.get(src) {
                            // Source might be dead but consistent?
                            // But we need it to be active to reserve it.
                            // If it's not active, maybe it was freed?
                            // But we propagated lifetime, so it SHOULD be active.
                            // Unless it's a constant or weight which has no buffer?
                            // Weights used to be handled separately.
                            // If source is not in active/all allocations, it might be an input or weight.
                            // In that case, we can't alias into a workspace buffer number??
                            // Wait, weights don't use workspace.
                            // Input tensors don't use workspace logic here?
                            // If source is weight, Alias is view of weight.
                            // The generator will handle view of weight.
                            // We just need to ensure we don't allocate a NEW buffer for it.
                        }
                    }
                }
                if let Some(idx) = alias_idx {
                    // It's an alias to an existing buffer.
                    // Do NOT mark as active allocation (owner responsible for freeing)
                    all_allocations.insert(out.clone(), idx);
                } else {
                    // Allocate new
                    // Check inputs to avoid reusing their buffers for the same node (Borrow Checker)
                    let mut input_bufs = std::collections::HashSet::new();
                    if let Some(inps) = visitor.node_inputs.get(&id) {
                        input_bufs
                            .extend(inps.iter().filter_map(|n| all_allocations.get(n)).cloned());
                    }
                    // Check inputs of preceding nodes to avoid buffer conflicts in fused
                    // patterns (e.g. Conv+Sigmoid+Mul → Conv2d+SiLU consumes 3 nodes,
                    // Triple SiLU consumes 6 nodes)
                    for prev in 1..=5 {
                        if id >= prev {
                            if let Some(inps) = visitor.node_inputs.get(&(id - prev)) {
                                input_bufs.extend(
                                    inps.iter()
                                        .filter_map(|n| all_allocations.get(n))
                                        .cloned(),
                                );
                            }
                        }
                    }
                    let mut deferred = Vec::new();
                    let mut selected_buf = None;
                    while let Some(Reverse(b)) = free_buffers.pop() {
                        if input_bufs.contains(&b) {
                            deferred.push(b);
                        } else {
                            selected_buf = Some(b);
                            break;
                        }
                    }
                    for b in deferred {
                        free_buffers.push(Reverse(b));
                    }
                    let buf_idx = if let Some(b) = selected_buf {
                        b
                    } else {
                        let b = max_buffers;
                        max_buffers += 1;
                        b
                    };
                    active_allocations.insert(out.clone(), buf_idx);
                    all_allocations.insert(out.clone(), buf_idx);
                }
            }
        }
    }
    (
        Allocator {
            tensor_to_buffer: all_allocations,
            num_buffers: max_buffers,
        },
        AnalysisData {
            death_time,
            uses: visitor.uses,
        },
    )
}
pub mod generate;
pub mod ops;
pub mod patterns;

pub(crate) use generate::*;

fn to_pascal_case(s: &str) -> String {
    let mut result = String::new();
    let mut capitalize_next = true;
    for c in s.chars() {
        if c == '_' {
            capitalize_next = true;
        } else if capitalize_next {
            result.push(c.to_ascii_uppercase());
            capitalize_next = false;
        } else {
            result.push(c);
        }
    }
    result
}

/// Pins `info` to an exact `shape`: every dim slot (whether a `dim_param`,
/// a zero, or already concrete) becomes the given size.
fn pin_value_info(info: &mut ValueInfoProto, shape: &[usize]) {
    let Some(ref mut tp) = info.r#type else {
        return;
    };
    let Some(type_proto::Value::TensorType(tt)) = &mut tp.value else {
        return;
    };
    let Some(ref mut ts) = tt.shape else {
        return;
    };
    if ts.dim.len() != shape.len() {
        return; // rank mismatch: leave the input alone
    }
    for (dim, &size) in ts.dim.iter_mut().zip(shape) {
        dim.value = Some(tensor_shape_proto::dimension::Value::DimValue(
            size as i64,
        ));
    }
}

pub struct Compiler {
    pub(crate) overrides: HashMap<String, OpHandler>,
    pub(crate) model_name: String,
    pub(crate) patterns: Vec<Pattern>,
    pub(crate) custom_methods: Vec<String>,
    pub constant_folding: bool,
    /// Exact static shapes pinned to inputs by name: their `dim_param`s
    /// become concrete at compile time, so every `Shape` that hangs off them
    /// folds away and their buffers are reserved statically.
    pub(crate) input_shapes: BTreeMap<String, Vec<usize>>,
    /// Quantize f32 MatMul weights of at least this many elements to int8 at
    /// compile time (per-tensor symmetric scale), emitting the standard
    /// DynamicQuantizeLinear→MatMulInteger chain the Quantized Linear
    /// pattern then fuses into the weight-only GEMM. `None` keeps f32.
    pub(crate) weight_quantize_threshold: Option<usize>,
    /// A weights blob (plus content index) that new tensors append to, so a
    /// second graph compiled from the same transformer shares its file.
    pub(crate) shared_weights: Option<SharedWeights>,
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Compiler {
    pub fn new() -> Self {
        Self {
            overrides: HashMap::new(),
            model_name: "Model".to_string(),
            patterns: Vec::new(),
            custom_methods: Vec::new(),
            constant_folding: false,
            input_shapes: BTreeMap::new(),
            weight_quantize_threshold: None,
            shared_weights: None,
        }
    }
    /// Register a custom code generator for an operator type.
    /// The handler closure will be called instead of the default generation logic.
    pub fn with_override<F>(mut self, op: &str, handler: F) -> Self
    where
        F: Fn(&NodeProto, &[String], &[String], &str, &mut dyn Write, usize) -> std::io::Result<()>
            + 'static,
    {
        self.overrides.insert(op.to_string(), Box::new(handler));
        self
    }
    /// Register a pattern matcher and generator.
    pub fn with_pattern<M, G>(mut self, name: &str, matcher: M, generator: G) -> Self
    where
        M: Fn(&[&NodeProto]) -> Option<usize> + 'static,
        G: Fn(
                &[&NodeProto],
                &HashMap<String, (usize, usize, Vec<usize>, i32)>,
                Option<&Allocator>,
                &mut dyn Write,
                usize,
            ) -> std::io::Result<()>
            + 'static,
    {
        self.patterns.push(Pattern {
            name: name.to_string(),
            matcher: Box::new(matcher),
            generator: Box::new(generator),
        });
        self
    }
    /// Add a custom method to the implementation block.
    pub fn with_custom_method(mut self, code: &str) -> Self {
        self.custom_methods.push(code.to_string());
        self
    }

    pub fn with_default_optimizations(mut self) -> Self {
        self = self.with_custom_method(include_str!("snippets/default_methods.rs"));
        for p in patterns::get_default_patterns() {
            self.patterns.push(p);
        }
        self
    }

    pub fn with_name(mut self, name: &str) -> Self {
        self.model_name = to_pascal_case(name);
        self
    }

    pub fn with_constant_folding(mut self, enabled: bool) -> Self {
        self.constant_folding = enabled;
        self
    }

    /// Pins input `name` to an exact static shape, positionally: each
    /// `dim_param` (and any zero/unknown dim) becomes the given size. The
    /// generated `forward` asserts the shape, everything downstream of
    /// `Shape(input)` folds away, and the input's buffers are reserved
    /// statically. Only shapes that the caller guarantees at run time.
    pub fn with_input_shape(mut self, name: &str, shape: &[usize]) -> Self {
        self.input_shapes
            .insert(name.to_string(), shape.to_vec());
        self
    }

    /// Quantizes f32 MatMul weights to int8 at compile time; see
    /// [`Self::quantize_matmul_weights`] for the rewrite.
    pub fn with_weight_quantize(mut self, min_elements: usize) -> Self {
        self.weight_quantize_threshold = Some(min_elements);
        self
    }

    /// Compiles onto an existing weights blob: identical tensors reuse its
    /// bytes, so the returned `weights` extend the shared blob instead of
    /// duplicating them.
    pub fn with_shared_weights(mut self, shared: SharedWeights) -> Self {
        self.shared_weights = Some(shared);
        self
    }

    /// Quantizes f32 MatMul weights to int8 at compile time. Every `MatMul`
    /// whose B is a 2-D f32 initializer of at least `min_elements` elements
    /// and whose output feeds a bias `Add` is rewritten into the standard
    /// dynamic-quantization chain,
    ///
    /// ```text
    /// DynamicQuantizeLinear(A) -> Mul(s_A, s_W) -> MatMulInteger
    ///   -> Cast -> Mul -> Add(bias)
    /// ```
    ///
    /// with the weight pre-converted to symmetric int8 (`zero_point = 0`)
    /// and its scale as an initializer. The Quantized Linear pattern fuses
    /// the whole chain into the weight-only GEMM at code generation, so the
    /// weights stream once at a quarter of the bytes.
    fn quantize_matmul_weights(graph: &mut GraphProto, min_elements: usize) {
        use crate::model::onnx_proto::tensor_proto::DataType;
        let initializers: HashMap<String, usize> = graph
            .initializer
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let mut quantized: HashMap<String, (String, String, String, f32)> = HashMap::new();
        let mut new_inits: Vec<TensorProto> = Vec::new();
        let mut new_nodes: Vec<(usize, Vec<NodeProto>)> = Vec::new();
        let mut removals: HashSet<usize> = HashSet::new();
        let mut counter = 0usize;

        let nodes = graph.node.clone();
        for (i, node) in nodes.iter().enumerate() {
            if node.op_type != "MatMul" || node.input.len() < 2 {
                continue;
            }
            let a = &node.input[0];
            let w_name = &node.input[1];
            let out = &node.output[0];
            // The consumer: a bias Add over an initializer (6-node chain with
            // the trailing Add), or any non-Add consumer (5-node chain whose
            // dequantized Mul takes the MatMul's output name).
            let consumer_add: Option<(usize, String)> = nodes.iter().enumerate().find_map(|(pos, n)| {
                if n.op_type == "Add"
                    && n.input.len() == 2
                    && (n.input[0] == *out || n.input[1] == *out)
                    && n.input.iter().any(|x| *x != *out && initializers.contains_key(x))
                {
                    let bias = n.input.iter().find(|x| **x != *out).cloned().unwrap_or_default();
                    Some((pos, bias))
                } else {
                    None
                }
            });
            let (bias, add_pos, bias_pos) = match &consumer_add {
                Some((pos, b)) => (Some(b.clone()), Some(*pos), Some(*pos)),
                None => (None, None, None),
            };
            // The weight: a 2-D f32 initializer of at least `min_elements`.
            let Some(&w_idx) = initializers.get(w_name) else {
                continue;
            };
            let w = &graph.initializer[w_idx];
            if w.data_type != 1 || w.dims.len() != 2 {
                continue;
            }
            let elems: usize = w.dims.iter().map(|&d| d as usize).product();
            if elems < min_elements {
                continue;
            }
            // Quantize once per distinct weight.
            let (w8_name, w8_zp_name, w8_scale_name, scale) = if let Some(q) = quantized.get(w_name)
            {
                q.clone()
            } else {
                let Ok((data, _)) = tensor_to_array(w) else {
                    continue;
                };
                let max_abs = data.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                if max_abs <= 0.0 {
                    continue;
                }
                let scale = max_abs / 127.0;
                let q8: Vec<i8> = data
                    .iter()
                    .map(|&v| ((v / scale).round() as i32).clamp(-127, 127) as i8)
                    .collect();
                counter += 1;
                let base = format!("{w_name}_w8_{counter}");
                let w8_name = base.clone();
                let w8_zp_name = format!("{base}_zp");
                let w8_scale_name = format!("{base}_scale");
                let mut w8 = TensorProto::default();
                w8.name = w8_name.clone();
                w8.dims = w.dims.clone();
                w8.data_type = DataType::Int8 as i32;
                w8.raw_data = q8.iter().map(|&v| v as u8).collect();
                let mut zp = TensorProto::default();
                zp.name = w8_zp_name.clone();
                zp.data_type = DataType::Int8 as i32;
                zp.raw_data = vec![0];
                let mut sc = TensorProto::default();
                sc.name = w8_scale_name.clone();
                sc.data_type = DataType::Float as i32;
                sc.raw_data = scale.to_le_bytes().to_vec();
                new_inits.extend([w8, zp, sc]);
                quantized.insert(w_name.clone(), (w8_name.clone(), w8_zp_name.clone(), w8_scale_name.clone(), scale));
                quantized.get(w_name).cloned().unwrap()
            };
            let _ = scale;
            // Rewrite: DynamicQuantizeLinear -> Mul(scales) -> MatMulInteger
            // -> Cast -> Mul -> Add(bias), in the MatMul's slot.
            let tag = format!("{out}_w8");
            let mk = |name: String, op: &str, inputs: Vec<String>, output: String| {
                let mut n = NodeProto::default();
                n.name = name;
                n.op_type = op.to_string();
                n.input = inputs;
                n.output = vec![output];
                n
            };
            let mut dql = mk(
                format!("{tag}_dql"),
                "DynamicQuantizeLinear",
                vec![a.clone()],
                format!("{tag}_q"),
            );
            dql.output
                .extend([format!("{tag}_q_scale"), format!("{tag}_q_zero_point")]);
            let has_bias = bias.is_some();
            let (chain_out, add_out) = match &consumer_add {
                Some((_, b)) => (format!("{out}_f"), b.clone()),
                None => (out.clone(), String::new()),
            };
            let mut chain = vec![
                dql,
                mk(format!("{tag}_smul"), "Mul", vec![format!("{tag}_q_scale"), w8_scale_name.clone()], format!("{tag}_scales")),
                mk(format!("{tag}_mmi"), "MatMulInteger", vec![format!("{tag}_q"), w8_name.clone(), format!("{tag}_q_zero_point"), w8_zp_name], format!("{tag}_int")),
                {
                    let mut cast = mk(format!("{tag}_cast"), "Cast", vec![format!("{tag}_int")], format!("{tag}_cast"));
                    let mut to = crate::model::onnx_proto::AttributeProto::default();
                    to.name = "to".to_string();
                    to.r#type = crate::model::onnx_proto::attribute_proto::AttributeType::Int as i32;
                    to.i = crate::model::onnx_proto::tensor_proto::DataType::Float as i64;
                    cast.attribute.push(to);
                    cast
                },
                mk(format!("{tag}_mul"), "Mul", vec![format!("{tag}_cast"), format!("{tag}_scales")], chain_out.clone()),
            ];
            if has_bias {
                let add_out = nodes[bias_pos.expect("bias implies pos")].output[0].clone();
                // The Add must consume the dequant Mul's output (`chain_out`),
                // not a `{tag}_f` name of its own — those two used to diverge,
                // leaving the bias Add reading a tensor no node produced
                // (codegen threaded it as an empty parameter → panic).
                chain.push(mk(format!("{tag}_add"), "Add", vec![chain_out.clone(), bias.clone().expect("bias")], add_out));
            }
            new_nodes.push((i, chain));
            if let Some(pos) = add_pos {
                removals.insert(pos);
            }
        }

        if new_nodes.is_empty() {
            return;
        }
        // Splice: replace quantized MatMuls with their chains, drop the bias
        // Adds they absorbed.
        let mut result: Vec<NodeProto> = Vec::with_capacity(graph.node.len() + new_nodes.len());
        let mut chain_map: HashMap<usize, Vec<NodeProto>> = HashMap::new();
        for (idx, chain) in new_nodes {
            chain_map.insert(idx, chain);
        }
        for (i, node) in graph.node.iter().enumerate() {
            if removals.contains(&i) {
                continue;
            }
            if let Some(chain) = chain_map.remove(&i) {
                result.extend(chain);
            } else {
                result.push(node.clone());
            }
        }
        graph.node = result;
        graph.initializer.extend(new_inits);
    }

    /// Rewrites the dims of pinned inputs in place.
    fn pin_input_shapes(graph: &mut GraphProto, pins: &BTreeMap<String, Vec<usize>>) {
        if pins.is_empty() {
            return;
        }
        for inp in &mut graph.input {
            if let Some(shape) = pins.get(&inp.name) {
                pin_value_info(inp, shape);
            }
        }
    }

    fn fold_constants(&self, graph: &mut GraphProto) {
        if !self.constant_folding {
            return;
        }
        let constants: HashMap<String, (Vec<f32>, Vec<usize>, i32)> = HashMap::new();
        Self::fold_constants_graph(graph, &constants);
    }

    /// Core constant folding logic that works on any graph (top-level or subgraph).
    /// `inherited_constants` contains constants from parent scope that subgraphs can reference.
    /// Map value: (data_as_f32, shape, onnx_data_type)
    fn fold_constants_graph(
        graph: &mut GraphProto,
        inherited_constants: &HashMap<String, (Vec<f32>, Vec<usize>, i32)>,
    ) {
        let mut constants: HashMap<String, (Vec<f32>, Vec<usize>, i32)> =
            inherited_constants.clone();
        // 1. Load initializers (override inherited if same name)
        for init in &graph.initializer {
            if let Ok((data, shape)) = tensor_to_array(init)
                && !data.is_empty()
            {
                constants.insert(init.name.clone(), (data, shape, init.data_type));
            }
        }
        // 1b. Pre-populate Shape outputs for model inputs with fully static shapes.
        // Inputs with ANY dynamic dimension (DimParam) are NOT pre-populated,
        // so Shape ops on them stay in the graph and are evaluated at runtime.
        // This allows Shape->Concat->Reshape chains to be folded at compile time
        // only when all dims are known statically.
        for inp in &graph.input {
            if let Some(ref type_proto) = inp.r#type
                && let Some(type_proto::Value::TensorType(ref tensor_type)) = type_proto.value
                && let Some(ref shape) = tensor_type.shape
            {
                let mut dims: Vec<f32> = Vec::new();
                let mut has_dynamic = false;
                for dim in &shape.dim {
                    match &dim.value {
                        Some(tensor_shape_proto::dimension::Value::DimValue(v)) => {
                            dims.push(if *v > 0 { *v as f32 } else { 1.0 });
                        }
                        Some(tensor_shape_proto::dimension::Value::DimParam(_)) => {
                            has_dynamic = true;
                        }
                        None => {
                            dims.push(1.0);
                        }
                    }
                }
                if !dims.is_empty() && !has_dynamic {
                    let shape_usize: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
                    constants.insert(
                        inp.name.clone(),
                        (dims, shape_usize, 7),
                    );
                }
            }
        }
        // 2. Load existing Constant nodes
        for node in &graph.node {
            if node.op_type == "Constant"
                && let Some(attr) = node.attribute.iter().find(|a| a.name == "value")
                && let Some(t) = &attr.t
                && let Ok((data, shape)) = tensor_to_array(t)
                && !data.is_empty()
            {
                constants.insert(node.output[0].clone(), (data, shape, t.data_type));
            }
        }
        let mut folded_indices = std::collections::HashSet::new();
        let mut new_initializers = Vec::new();
        let graph_input_names: std::collections::HashSet<&str> = graph
            .input
            .iter()
            .map(|i| i.name.as_str())
            .collect();
        // 3. Simple single-pass folding (can be iterative but single-pass handles most ONNX patterns which are DAG)
        for (i, node) in graph.node.iter().enumerate() {
            let mut all_inputs_const = true;
            if node.input.is_empty() && node.op_type != "Constant" {
                all_inputs_const = false;
            }
            for input in &node.input {
                if graph_input_names.contains(input.as_str()) && node.op_type != "Shape" {
                    all_inputs_const = false;
                    break;
                }
                if !constants.contains_key(input) {
                    all_inputs_const = false;
                    break;
                }
            }
            if !all_inputs_const || node.op_type == "Constant" {
                continue;
            }
            // Determine output data type: inherit from first input, unless op changes type
            let input_dt = constants.get(&node.input[0]).map(|c| c.2).unwrap_or(1);
            let out_dt = match node.op_type.as_str() {
                "Shape" => 7, // Shape always outputs int64
                "Cast" => node
                    .attribute
                    .iter()
                    .find(|a| a.name == "to")
                    .map(|a| a.i as i32)
                    .unwrap_or(input_dt),
                // QDQ weights fold back to plain float initializers.
                "DequantizeLinear" => 1,
                "QuantizeLinear" => Self::quantize_output_dtype(node, &constants),
                _ => input_dt, // Preserve input type for Slice, Concat, Unsqueeze, Squeeze, etc.
            };
            // Try folding common ops
            let result = Self::try_fold_op(node, &constants);
            if let Some((data, shape)) = result {
                let out_name = &node.output[0];
                constants.insert(out_name.clone(), (data.clone(), shape.clone(), out_dt));
                let new_init = if out_dt == 7 {
                    // INT64: store as int64_data
                    TensorProto {
                        name: out_name.clone(),
                        dims: shape.iter().map(|&s| s as i64).collect(),
                        data_type: 7,
                        int64_data: data.iter().map(|&x| x as i64).collect(),
                        ..Default::default()
                    }
                } else {
                    TensorProto {
                        name: out_name.clone(),
                        dims: shape.iter().map(|&s| s as i64).collect(),
                        data_type: 1, // FLOAT
                        float_data: data,
                        ..Default::default()
                    }
                };
                new_initializers.push(new_init);
                folded_indices.insert(i);
            }
        }
        // Apply folded results
        if !folded_indices.is_empty() {
            graph.initializer.extend(new_initializers);
            let mut idx = 0;
            graph.node.retain(|_| {
                let keep = !folded_indices.contains(&idx);
                idx += 1;
                keep
            });
        }
        // 4. Recurse into subgraphs (If then_branch/else_branch, Loop body, etc.)
        for node in graph.node.iter_mut() {
            for attr in node.attribute.iter_mut() {
                if let Some(ref mut subgraph) = attr.g {
                    Self::fold_constants_graph(subgraph, &constants);
                }
                for subgraph in attr.graphs.iter_mut() {
                    Self::fold_constants_graph(subgraph, &constants);
                }
            }
        }
    }

    /// Collapses `QuantizeLinear` → `DequantizeLinear` round trips into a single
    /// `FakeQuantizeLinear` node.
    ///
    /// QDQ graphs wrap every quantized activation in such a pair. Because both
    /// halves share a scale and zero point, the pair does not change the tensor
    /// type — it only snaps values onto the quantization grid — so the two
    /// passes can be done in one, halving the memory traffic and removing the
    /// intermediate buffer. Constant-foldable pairs (quantized weights) are
    /// already gone by the time this runs.
    ///
    /// A pair is only fused when the intermediate tensor has exactly one
    /// consumer, that consumer is the `DequantizeLinear`, and both nodes agree
    /// on scale, zero point, `axis` and `block_size`.
    fn fuse_qdq(graph: &mut GraphProto) {
        let attr_i = |node: &NodeProto, name: &str, default: i64| {
            node.attribute
                .iter()
                .find(|a| a.name == name)
                .map(|a| a.i)
                .unwrap_or(default)
        };

        let mut uses: HashMap<&str, usize> = HashMap::new();
        for node in &graph.node {
            for input in &node.input {
                *uses.entry(input.as_str()).or_default() += 1;
            }
        }
        // A graph output must survive, so count it as an extra consumer.
        for out in &graph.output {
            *uses.entry(out.name.as_str()).or_default() += 1;
        }

        let mut producer: HashMap<&str, usize> = HashMap::new();
        for (i, node) in graph.node.iter().enumerate() {
            if node.op_type == "QuantizeLinear"
                && let Some(out) = node.output.first()
            {
                producer.insert(out.as_str(), i);
            }
        }

        // (QuantizeLinear index, DequantizeLinear index)
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (j, dq) in graph.node.iter().enumerate() {
            if dq.op_type != "DequantizeLinear" || dq.input.is_empty() {
                continue;
            }
            let Some(&i) = producer.get(dq.input[0].as_str()) else {
                continue;
            };
            let q = &graph.node[i];
            if uses.get(q.output[0].as_str()).copied().unwrap_or(0) != 1 {
                continue;
            }
            let zp = |n: &NodeProto| n.input.get(2).map(String::as_str).unwrap_or("").to_string();
            if q.input.get(1) != dq.input.get(1)
                || zp(q) != zp(dq)
                || attr_i(q, "axis", 1) != attr_i(dq, "axis", 1)
                || attr_i(q, "block_size", 0) != attr_i(dq, "block_size", 0)
            {
                continue;
            }
            pairs.push((i, j));
        }
        if pairs.is_empty() {
            return;
        }

        // Collapse onto the QuantizeLinear: it already has both operands in
        // scope and keeps the `output_dtype` attribute that fixes the
        // saturation bounds. Only the output name comes from the consumer.
        let mut dropped: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for (i, j) in pairs {
            let out = graph.node[j].output[0].clone();
            let node = &mut graph.node[i];
            node.op_type = "FakeQuantizeLinear".to_string();
            node.output[0] = out;
            dropped.insert(j);
        }
        let mut idx = 0;
        graph.node.retain(|_| {
            let keep = !dropped.contains(&idx);
            idx += 1;
            keep
        });
    }

    /// Rewrites `MatMul(dequantized activation, DequantizeLinear(int8 weight))`
    /// into a single `QLinearMatMulI8` node that keeps the weight in int8.
    ///
    /// This has to run *before* constant folding. Folding would turn the
    /// weight's `DequantizeLinear` into an f32 constant, which is exactly the
    /// information an integer kernel needs and cannot recover. Dropping the
    /// node here means folding never sees it and the int8 initializer plus its
    /// scale reach code generation intact.
    ///
    /// The pattern is only taken when the arithmetic actually reduces to an
    /// integer GEMM with a single correction term:
    ///
    /// * the weight is a 2-D int8 initializer, quantized symmetrically (zero
    ///   point absent or all zero) with a per-output-channel or per-tensor
    ///   scale, i.e. `axis` selects the N dimension;
    /// * the activation comes from a `DequantizeLinear` with a scalar scale and
    ///   a uint8 scalar zero point, so `a_zp * colsum(w)` is the whole
    ///   correction;
    /// * the dequantized weight feeds nothing but this one `MatMul`.
    ///
    /// The activation's own `DequantizeLinear` is left alone: it commonly feeds
    /// several matmuls (one per attention projection), and [`Self::fuse_qdq`]
    /// still collapses it later.
    fn fuse_qdq_matmul(graph: &mut GraphProto) {
        let init: HashMap<&str, &TensorProto> = graph
            .initializer
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();

        let mut uses: HashMap<&str, usize> = HashMap::new();
        for node in &graph.node {
            for input in &node.input {
                *uses.entry(input.as_str()).or_default() += 1;
            }
        }
        for out in &graph.output {
            *uses.entry(out.name.as_str()).or_default() += 1;
        }

        let mut producer: HashMap<&str, usize> = HashMap::new();
        for (i, node) in graph.node.iter().enumerate() {
            for out in &node.output {
                if !out.is_empty() {
                    producer.insert(out.as_str(), i);
                }
            }
        }

        // Every byte of an initializer is zero, so the tensor is too. Zero
        // points live in `raw_data` or `int32_data` depending on the exporter.
        let all_zero = |t: &TensorProto| {
            t.raw_data.iter().all(|&b| b == 0)
                && t.int32_data.iter().all(|&v| v == 0)
                && t.float_data.iter().all(|&v| v == 0.0)
        };

        // (MatMul index, DequantizeLinear index, activation DQ index)
        let mut rewrites: Vec<(usize, usize, usize)> = Vec::new();
        for (mm_idx, mm) in graph.node.iter().enumerate() {
            if mm.op_type != "MatMul" || mm.input.len() < 2 {
                continue;
            }
            let Some(&dq_w_idx) = producer.get(mm.input[1].as_str()) else {
                continue;
            };
            let dq_w = &graph.node[dq_w_idx];
            if dq_w.op_type != "DequantizeLinear" || dq_w.input.len() < 2 {
                continue;
            }
            if uses.get(dq_w.output[0].as_str()).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(w) = init.get(dq_w.input[0].as_str()) else {
                continue;
            };
            // 3 = INT8. u8 weights would need a second correction term.
            if w.data_type != 3 || w.dims.len() != 2 {
                continue;
            }
            let Some(w_scale) = init.get(dq_w.input[1].as_str()) else {
                continue;
            };
            let n = w.dims[1] as usize;
            let scale_len: usize = w_scale.dims.iter().product::<i64>().max(1) as usize;
            if scale_len != 1 && scale_len != n {
                continue;
            }
            // Per-channel scale must select the output dimension; a scale along
            // K cannot be pulled out of the accumulation.
            let axis = dq_w
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .map(|a| a.i)
                .unwrap_or(1);
            if scale_len != 1 && axis != 1 {
                continue;
            }
            if let Some(zp) = dq_w.input.get(2)
                && !zp.is_empty()
                && !init.get(zp.as_str()).is_some_and(|t| all_zero(t))
            {
                continue;
            }

            let Some(&dq_a_idx) = producer.get(mm.input[0].as_str()) else {
                continue;
            };
            let dq_a = &graph.node[dq_a_idx];
            if dq_a.op_type != "DequantizeLinear" || dq_a.input.len() < 3 {
                continue;
            }
            let Some(a_scale) = init.get(dq_a.input[1].as_str()) else {
                continue;
            };
            if a_scale.dims.iter().product::<i64>().max(1) != 1 {
                continue;
            }
            // 2 = UINT8, the operand type `vpdpbusd` takes for A.
            let Some(a_zp) = init.get(dq_a.input[2].as_str()) else {
                continue;
            };
            if a_zp.data_type != 2 || a_zp.dims.iter().product::<i64>().max(1) != 1 {
                continue;
            }

            rewrites.push((mm_idx, dq_w_idx, dq_a_idx));
        }
        if rewrites.is_empty() {
            return;
        }

        let mut dropped: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for (mm_idx, dq_w_idx, dq_a_idx) in rewrites {
            let dq_w = &graph.node[dq_w_idx];
            let weight = dq_w.input[0].clone();
            let w_scale = dq_w.input[1].clone();
            let dq_a = &graph.node[dq_a_idx];
            let a_scale = dq_a.input[1].clone();
            let a_zp = dq_a.input[2].clone();

            let mm = &mut graph.node[mm_idx];
            mm.op_type = "QLinearMatMulI8".to_string();
            mm.input = vec![mm.input[0].clone(), a_scale, a_zp, weight, w_scale];
            dropped.insert(dq_w_idx);
        }
        let mut idx = 0;
        graph.node.retain(|_| {
            let keep = !dropped.contains(&idx);
            idx += 1;
            keep
        });
    }

    /// Resolves the integer element type a `QuantizeLinear` node saturates to:
    /// the `output_dtype` attribute (opset 21+), else the zero-point dtype,
    /// else the ONNX default of uint8.
    fn quantize_output_dtype(
        node: &NodeProto,
        constants: &HashMap<String, (Vec<f32>, Vec<usize>, i32)>,
    ) -> i32 {
        node.attribute
            .iter()
            .find(|a| a.name == "output_dtype")
            .map(|a| a.i as i32)
            .or_else(|| {
                node.input
                    .get(2)
                    .filter(|s| !s.is_empty())
                    .and_then(|zp| constants.get(zp))
                    .map(|c| c.2)
            })
            .unwrap_or(2)
    }

    /// Try to fold a single node with all-constant inputs. Returns Some((data, shape)) on success.
    fn try_fold_op(
        node: &NodeProto,
        constants: &HashMap<String, (Vec<f32>, Vec<usize>, i32)>,
    ) -> Option<(Vec<f32>, Vec<usize>)> {
        match node.op_type.as_str() {
            "DequantizeLinear" | "QuantizeLinear" => {
                use crate::tensor::TensorView;
                let (x, x_shape, _) = constants.get(&node.input[0])?;
                let (scale, scale_shape, _) = constants.get(&node.input[1])?;
                let zp = node
                    .input
                    .get(2)
                    .filter(|s| !s.is_empty())
                    .and_then(|n| constants.get(n));
                let attr_i = |name: &str, default: i64| {
                    node.attribute
                        .iter()
                        .find(|a| a.name == name)
                        .map(|a| a.i)
                        .unwrap_or(default)
                };
                let axis = attr_i("axis", 1);
                let block_size = attr_i("block_size", 0) as usize;

                let xv = TensorView::from_slice(x.as_slice(), x_shape.clone());
                let sv = TensorView::from_slice(scale.as_slice(), scale_shape.clone());
                let zv = zp.map(|(d, s, _)| TensorView::from_slice(d.as_slice(), s.clone()));

                let mut out = Vec::new();
                if node.op_type == "DequantizeLinear" {
                    crate::kernels::dequantize_linear(
                        &xv,
                        &sv,
                        zv.as_ref(),
                        axis,
                        block_size,
                        &mut out,
                    );
                } else {
                    let (qmin, qmax) =
                        crate::kernels::quant_range(Self::quantize_output_dtype(node, constants))
                            .unwrap_or((0.0, 255.0));
                    crate::kernels::quantize_linear(
                        &xv,
                        &sv,
                        zv.as_ref(),
                        axis,
                        block_size,
                        qmin,
                        qmax,
                        &mut out,
                    );
                }
                Some((out, x_shape.clone()))
            }
            "Shape" => {
                let (_, shape, _) = &constants[&node.input[0]];
                // opset-15 `start`/`end` slice the reported shape.
                let rank = shape.len() as i64;
                let attr = |name: &str| {
                    node.attribute
                        .iter()
                        .find(|a| a.name == name)
                        .map(|a| a.i)
                };
                let clamp = |v: i64| (if v < 0 { v + rank } else { v }).clamp(0, rank) as usize;
                let start = clamp(attr("start").unwrap_or(0));
                let end = clamp(attr("end").unwrap_or(rank)).max(start);
                let data: Vec<f32> = shape[start..end].iter().map(|&s| s as f32).collect();
                let out_shape = vec![data.len()];
                Some((data, out_shape))
            }
            "Unsqueeze" => {
                let axes = if node.input.len() > 1 {
                    constants
                        .get(&node.input[1])
                        .map(|(d, _, _)| d.iter().map(|&x| x as i64).collect::<Vec<_>>())
                } else {
                    node.attribute
                        .iter()
                        .find(|a| a.name == "axes")
                        .map(|a| a.ints.clone())
                };
                if let Some(axes) = axes {
                    let (data, shape, _) = &constants[&node.input[0]];
                    let mut new_shape = shape.clone();
                    let mut sorted_axes = axes.clone();
                    sorted_axes.sort();
                    for &ax in &sorted_axes {
                        let idx = if ax < 0 {
                            (new_shape.len() + 1) as i64 + ax
                        } else {
                            ax
                        } as usize;
                        if idx <= new_shape.len() {
                            new_shape.insert(idx, 1);
                        }
                    }
                    Some((data.clone(), new_shape))
                } else {
                    None
                }
            }
            "Squeeze" => {
                let axes = if node.input.len() > 1 {
                    constants
                        .get(&node.input[1])
                        .map(|(d, _, _)| d.iter().map(|&x| x as i64).collect::<Vec<_>>())
                } else {
                    node.attribute
                        .iter()
                        .find(|a| a.name == "axes")
                        .map(|a| a.ints.clone())
                };
                let (data, shape, _) = &constants[&node.input[0]];
                let mut new_shape = Vec::new();
                if let Some(axes) = axes {
                    let axes_set: std::collections::HashSet<usize> = axes
                        .iter()
                        .map(|&a| {
                            if a < 0 {
                                (shape.len() as i64 + a) as usize
                            } else {
                                a as usize
                            }
                        })
                        .collect();
                    for (idx, &d) in shape.iter().enumerate() {
                        if d != 1 || !axes_set.contains(&idx) {
                            new_shape.push(d);
                        }
                    }
                } else {
                    for &d in shape.iter() {
                        if d != 1 {
                            new_shape.push(d);
                        }
                    }
                }
                Some((data.clone(), new_shape))
            }
            "Concat" => {
                let axis_attr = node
                    .attribute
                    .iter()
                    .find(|a| a.name == "axis")
                    .map(|a| a.i)
                    .unwrap_or(0);
                let mut all_data = Vec::new();
                let mut first_shape = None;
                let mut total_axis_dim = 0;
                for input in &node.input {
                    let (data, shape, _) = &constants[input];
                    let axis = if axis_attr < 0 {
                        (shape.len() as i64 + axis_attr) as usize
                    } else {
                        axis_attr as usize
                    };
                    if first_shape.is_none() {
                        first_shape = Some(shape.clone());
                    }
                    total_axis_dim += shape[axis];
                    all_data.push((data, shape, axis));
                }
                if let Some(mut target_shape) = first_shape {
                    let axis = all_data[0].2;
                    target_shape[axis] = total_axis_dim;
                    if target_shape.len() == 1 {
                        // 1D concat: simple append
                        let mut merged = Vec::new();
                        for (d, _, _) in all_data {
                            merged.extend_from_slice(d);
                        }
                        Some((merged, target_shape))
                    } else if target_shape.len() == 2 && axis == 0 {
                        // 2D concat along axis 0: append rows
                        let mut merged = Vec::new();
                        for (d, _, _) in &all_data {
                            merged.extend_from_slice(d);
                        }
                        Some((merged, target_shape))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            "Slice" => {
                // Fold Slice on constant tensors (supports 1D and 2D)
                if node.input.len() >= 3 {
                    let starts_const = constants.get(&node.input[1]);
                    let ends_const = constants.get(&node.input[2]);
                    let axes_const = if node.input.len() > 3 {
                        constants.get(&node.input[3])
                    } else {
                        None
                    };
                    let (data, shape, _) = &constants[&node.input[0]];
                    if let (Some((starts_d, _, _)), Some((ends_d, _, _))) =
                        (starts_const, ends_const)
                    {
                        let ndim = shape.len();
                        let num_slices = starts_d.len();
                        // Determine axes
                        let axes: Vec<usize> = if let Some((ax_d, _, _)) = axes_const {
                            ax_d.iter()
                                .map(|&v| {
                                    let a = v as i64;
                                    if a < 0 {
                                        (ndim as i64 + a) as usize
                                    } else {
                                        a as usize
                                    }
                                })
                                .collect()
                        } else {
                            (0..num_slices).collect()
                        };
                        // Build per-dimension start/end
                        let mut dim_start = vec![0usize; ndim];
                        let mut dim_end: Vec<usize> = shape.clone();
                        for i in 0..num_slices {
                            let ax = axes[i];
                            let mut s = starts_d[i] as i64;
                            let mut e = ends_d[i] as i64;
                            let dim = shape[ax] as i64;
                            if s < 0 {
                                s += dim;
                            }
                            if e < 0 {
                                e += dim;
                            }
                            s = s.max(0).min(dim);
                            e = e.max(0).min(dim);
                            dim_start[ax] = s as usize;
                            dim_end[ax] = e as usize;
                        }
                        let out_shape: Vec<usize> =
                            (0..ndim).map(|d| dim_end[d] - dim_start[d]).collect();
                        let out_size: usize = out_shape.iter().product();
                        if out_size > 0 && ndim <= 2 {
                            let mut result = Vec::with_capacity(out_size);
                            if ndim == 1 {
                                result.extend_from_slice(&data[dim_start[0]..dim_end[0]]);
                            } else {
                                // 2D: data is row-major [rows, cols]
                                let cols = shape[1];
                                for row in dim_start[0]..dim_end[0] {
                                    let row_offset = row * cols;
                                    result.extend_from_slice(
                                        &data[row_offset + dim_start[1]..row_offset + dim_end[1]],
                                    );
                                }
                            }
                            Some((result, out_shape))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            "Cast" => {
                let (data, shape, _) = &constants[&node.input[0]];
                Some((data.clone(), shape.clone()))
            }
            "ConstantOfShape" => {
                let (data, _, _) = &constants[&node.input[0]];
                // The fill value can live in typed fields or in raw_data
                // (e.g. BOOL true stores as a single 0x01 byte); use
                // tensor_to_array which handles every dtype.
                let val = node
                    .attribute
                    .iter()
                    .find(|a| a.name == "value")
                    .and_then(|a| a.t.as_ref())
                    .and_then(|t| crate::model::tensor_to_array(t).ok())
                    .and_then(|(data, _)| data.first().copied())
                    .unwrap_or(0.0);
                let shape: Vec<usize> = data.iter().map(|&x| x as usize).collect();
                let size: usize = shape.iter().product();
                let res_data = vec![val; size];
                Some((res_data, shape))
            }
            _ => None,
        }
    }

    fn simplify_dynamic_shapes(_graph: &mut GraphProto) {
        // No-op for now. The Reshape kernel handles 0 sentinel failures at runtime
        // by trying multiple strategies (standard, 0→-1, collapse to source rank).
    }

    pub fn compile(
        &self,
        graph: &GraphProto,
    ) -> Result<CompilationResult, Box<dyn std::error::Error>> {
        let mut graph_storage = graph.clone();
        // Pin inputs to their compiled shapes before anything looks at them:
        // static dims feed the Shape folding below.
        Self::pin_input_shapes(&mut graph_storage, &self.input_shapes);
        if let Some(threshold) = self.weight_quantize_threshold {
            Self::quantize_matmul_weights(&mut graph_storage, threshold);
            if let Ok(path) = std::env::var("LELE_DUMP_GRAPH") {
                use crate::model::onnx_proto::{ModelProto, OperatorSetIdProto};
                // Expose the W8-rewritten graph to ORT for layer-parity work.
                let mut mp = ModelProto::default();
                mp.ir_version = 8;
                let mut opset = OperatorSetIdProto::default();
                opset.domain = String::new();
                opset.version = 13;
                mp.opset_import.push(opset);
                mp.graph = Some(graph_storage.clone());
                let mut buf = Vec::new();
                use ::prost::Message;
                mp.encode(&mut buf).expect("encode w8 graph");
                let path = path.replace(".onnx", &format!("_{}.onnx", self.model_name));
                std::fs::write(&path, &buf).expect("write w8 graph");
                eprintln!("[dump] W8 graph -> {path} ({} bytes)", buf.len());
            }
        }
        // Must precede folding, which would otherwise consume the int8 weights.
        Self::fuse_qdq_matmul(&mut graph_storage);
        if self.constant_folding {
            Self::simplify_dynamic_shapes(&mut graph_storage);
            self.fold_constants(&mut graph_storage);
        }
        // Runs after folding so that only the activation pairs are left.
        Self::fuse_qdq(&mut graph_storage);
        let graph = &graph_storage;
        let (mut weights_data, mut content_hash_map, mut current_offset) =
            match &self.shared_weights {
                Some(sw) => (
                    sw.blob.clone(),
                    sw.content_hashes.clone(),
                    sw.blob.len(),
                ),
                None => (Vec::new(), HashMap::new(), 0usize),
            };
        let mut offset_map = Vec::new();
        let mut int64_map = HashMap::new();
        // 1. Collect Weights
        collect_weights(
            graph,
            &mut weights_data,
            &mut offset_map,
            &mut current_offset,
            &mut int64_map,
            &mut content_hash_map,
        )?;
        // Prepare weight lookup map for body generation
        let mut weight_lookup = HashMap::new();
        for (name, offset, len, shape, data_type) in &offset_map {
            let safe_name = sanitize_name(name);
            weight_lookup
                .entry(safe_name)
                .or_insert((*offset, *len, shape.clone(), *data_type));
        }
        // --- OPTIMIZATION: Reorder ConstantOfShape -> Concat pattern ---
        // We create a modified list of nodes to pass to body generation
        let mut nodes: Vec<&NodeProto> = graph.node.iter().collect();
        // Find Concat nodes that can be optimized
        let mut changes = Vec::new();
        for (i, node) in nodes.iter().enumerate() {
            if node.op_type == "Concat" && node.input.len() >= 2 {
                // Check inputs
                for input_name in &node.input {
                    // Check if this input comes from a ConstantOfShape
                    if let Some(pos) = nodes
                        .iter()
                        .position(|n| !n.output.is_empty() && n.output[0] == *input_name)
                        && pos < i
                        && pos != i - 1
                    {
                        // If it's before and not immediately before
                        let producer = nodes[pos];
                        if producer.op_type == "ConstantOfShape" {
                            // Check if producer depends on weights (so it can be moved anywhere)
                            // Or constants?
                            // ConstantOfShape input[0] is shape. Check if it's a weight or initializer.
                            let shape_input = &producer.input[0];
                            // Check against known weights/initializers
                            // We have weight_lookup keyed by sanitized name, but let's check raw name in offset_map?
                            // Actually sanitize_name(shape_input) lookup works.
                            if weight_lookup.contains_key(&sanitize_name(shape_input))
                                || int64_map.contains_key(shape_input)
                            {
                                // Safe to move!
                                changes.push((pos, i));
                            }
                        }
                    }
                }
            }
        }
        // Apply moves.
        // To avoid index invalidation, we rebuild the list
        if !changes.is_empty() {
            let mut new_nodes = Vec::new();
            let mut moved_indices = std::collections::HashSet::new();
            for (from, _) in &changes {
                moved_indices.insert(*from);
            }
            // Iterate original list
            for (i, node) in nodes.iter().enumerate() {
                // Check if `i` is a target destination for some moved node
                // We want to insert 'from' node right BEFORE 'to' node.
                // Find all moves where 'to' == i
                for (from, to) in &changes {
                    if *to == i && moved_indices.contains(from) {
                        new_nodes.push(nodes[*from]);
                        // Remove from set to avoid dups if multiple targets? (Should not happen for unique unique producer)
                    }
                }
                if !moved_indices.contains(&i) {
                    new_nodes.push(node);
                }
            }
            nodes = new_nodes;
        }
        // --- END OPTIMIZATION ---

        {
            let mut chains: Vec<[usize; 6]> = Vec::new();
            let mut in_chain: std::collections::HashSet<usize> = std::collections::HashSet::new();

            for (i, node) in nodes.iter().enumerate() {
                if node.op_type != "DynamicQuantizeLinear" || in_chain.contains(&i) {
                    continue;
                }
                if node.output.len() < 3 {
                    continue;
                }
                let q = &node.output[0];
                let s = &node.output[1];
                let z = &node.output[2];
                if q.is_empty() || s.is_empty() || z.is_empty() {
                    continue;
                }

                let window = std::cmp::min(i + 30, nodes.len());

                // Find Mul(scale, weight_scale) → combined_scale
                let mul_scales = (i + 1..window).find(|&j| {
                    nodes[j].op_type == "Mul" && nodes[j].input.iter().any(|inp| inp == s)
                });
                // Find MMI(quantized, ..., zero_point)
                let mmi = (i + 1..window).find(|&j| {
                    nodes[j].op_type == "MatMulInteger"
                        && nodes[j].input.len() >= 3
                        && nodes[j].input[0] == *q
                        && nodes[j].input[2] == *z
                });
                let (mul_scales_idx, mmi_idx) = match (mul_scales, mmi) {
                    (Some(a), Some(b)) => (a, b),
                    _ => continue,
                };

                let mm_out = &nodes[mmi_idx].output[0];
                let combined_scale = &nodes[mul_scales_idx].output[0];

                // Find Cast(MMI.output)
                let cast_idx = match (mmi_idx + 1..window)
                    .find(|&j| nodes[j].op_type == "Cast" && nodes[j].input[0] == *mm_out)
                {
                    Some(c) => c,
                    None => continue,
                };
                let cast_out = &nodes[cast_idx].output[0];

                // Find Mul(cast_out, combined_scale)
                let mul_dq_idx = match (cast_idx + 1..window).find(|&j| {
                    nodes[j].op_type == "Mul"
                        && nodes[j].input.iter().any(|inp| inp == cast_out)
                        && nodes[j].input.iter().any(|inp| inp == combined_scale)
                }) {
                    Some(m) => m,
                    None => continue,
                };
                let dequant = &nodes[mul_dq_idx].output[0];

                // Find Add(bias, dequant)
                let add_idx = match (mul_dq_idx + 1..window).find(|&j| {
                    nodes[j].op_type == "Add" && nodes[j].input.iter().any(|inp| inp == dequant)
                }) {
                    Some(a) => a,
                    None => continue,
                };

                let chain = [i, mul_scales_idx, mmi_idx, cast_idx, mul_dq_idx, add_idx];

                // Safety: verify no interleaved node depends on any chain output
                let chain_set: std::collections::HashSet<usize> = chain.iter().copied().collect();
                let chain_outputs: std::collections::HashSet<&str> = chain
                    .iter()
                    .flat_map(|&idx| nodes[idx].output.iter().map(|s| s.as_str()))
                    .collect();

                let mut safe = true;
                for j in i..=add_idx {
                    if !chain_set.contains(&j)
                        && nodes[j]
                            .input
                            .iter()
                            .any(|inp| chain_outputs.contains(inp.as_str()))
                    {
                        safe = false;
                        break;
                    }
                }
                if safe {
                    chains.push(chain);
                    in_chain.extend(chain.iter());
                }
            }

            if !chains.is_empty() {
                let mut result: Vec<&NodeProto> = Vec::with_capacity(nodes.len());
                let mut emitted = vec![false; nodes.len()];

                for i in 0..nodes.len() {
                    if emitted[i] {
                        continue;
                    }
                    if let Some(chain) = chains.iter().find(|c| c[0] == i) {
                        let chain_set: std::collections::HashSet<usize> =
                            chain.iter().copied().collect();
                        let chain_end = chain[5];
                        // Emit non-chain nodes first (in original order)
                        for j in i..=chain_end {
                            if !chain_set.contains(&j) && !emitted[j] {
                                result.push(nodes[j]);
                                emitted[j] = true;
                            }
                        }
                        // Emit chain nodes consecutively
                        for &idx in chain {
                            result.push(nodes[idx]);
                            emitted[idx] = true;
                        }
                    } else {
                        result.push(nodes[i]);
                        emitted[i] = true;
                    }
                }
                nodes = result;
            }
        }

        // Run Allocation/Liveness FIRST
        let output_names: Vec<String> = graph.output.iter().map(|o| o.name.clone()).collect();

        let mut temp_graph = graph.clone();
        temp_graph.node = nodes.iter().map(|&n| n.clone()).collect();
        let (allocator, analysis) = solve_allocation(&temp_graph, &output_names);
        let mut chunk_functions = Vec::new(); // Will hold the code for fn chunk_0(...) { ... }
        let mut body_buffer = Vec::new(); // Will hold the code for forward() body
        let mut current_id = 0;
        let var_types = generate_partitioned_graph(
            &nodes,
            &mut chunk_functions,
            &mut body_buffer,
            2,
            &weight_lookup,
            &int64_map,
            Some(&allocator),
            Some(&analysis),
            &mut current_id,
            self,
            &graph.input,
            &graph.output,
        )?;
        let body_str =
            String::from_utf8(body_buffer).map_err(|e| format!("UTF-8 error in body: {}", e))?;
        // Detect used buffers
        // We need to scan both body AND usage in chunk functions
        let mut all_code = body_str.clone();
        for func in &chunk_functions {
            all_code.push_str(func);
        }
        let mut used_buffers = std::collections::HashSet::new();
        let mut search_idx = 0;
        while let Some(idx) = all_code[search_idx..].find("ws.buf_") {
            let start = search_idx + idx + 7; // "ws.buf_".len()
            let mut end = start;
            while end < all_code.len() {
                let c = all_code.as_bytes()[end] as char;
                if !c.is_ascii_digit() {
                    break;
                }
                end += 1;
            }
            if end > start
                && let Ok(buf_idx) = all_code[start..end].parse::<usize>()
            {
                used_buffers.insert(buf_idx);
            }
            search_idx = end;
        }
        // 2. Generate Rust Code
        let mut code = Vec::new();
        // Header
        writeln!(&mut code, "// Auto-generated by lele_compiler")?;
        writeln!(&mut code, "#![allow(non_snake_case)]")?;
        writeln!(&mut code, "#![allow(unused_variables)]")?;
        writeln!(&mut code, "#![allow(dead_code)]")?;
        writeln!(&mut code, "#![allow(unused_parens)]")?;
        writeln!(&mut code, "#![allow(unused_mut)]")?;
        writeln!(&mut code, "#![allow(unused_imports)]")?;
        writeln!(&mut code, "#![allow(clippy::too_many_arguments)]")?;
        writeln!(&mut code, "use lele::tensor::TensorView;")?;
        writeln!(&mut code, "use lele::kernels::*;")?;
        writeln!(&mut code, "\n")?;
        let struct_name = &self.model_name;
        // Generate Workspace Struct
        writeln!(&mut code, "#[derive(Default)]")?;
        writeln!(&mut code, "pub struct {}Workspace {{", struct_name)?;
        for i in 0..allocator.num_buffers {
            if used_buffers.contains(&i) {
                writeln!(&mut code, "    pub buf_{}: Vec<f32>,", i)?;
            }
        }
        writeln!(&mut code, "}}")?;
        writeln!(&mut code, "impl {}Workspace {{", struct_name)?;
        writeln!(&mut code, "    pub fn new() -> Self {{")?;
        writeln!(&mut code, "        Self::default()")?;
        writeln!(&mut code, "    }}")?;
        writeln!(&mut code, "}}")?;
        // Main Struct (Silero style: holds data reference)
        writeln!(&mut code, "\npub struct {}<'a> {{", struct_name)?;
        writeln!(&mut code, "    data: &'a [u8],")?;
        writeln!(&mut code, "    _phantom: std::marker::PhantomData<&'a ()>,")?;
        writeln!(&mut code, "    #[cfg(target_arch = \"aarch64\")]")?;
        writeln!(
            &mut code,
            "    prepared_weights_cache: std::cell::RefCell<std::collections::HashMap<(usize, usize), std::sync::Arc<lele::kernels::PreparedWeightsArm>>>,"
        )?;
        writeln!(
            &mut code,
            "    quantized_weights_cache: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize), (std::vec::Vec<f32>, std::sync::Arc<lele::kernels::QuantizedWeights>)>>,"
        )?;
        writeln!(
            &mut code,
            "    qweights_cache: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize, bool), (std::vec::Vec<f32>, std::vec::Vec<f32>, std::sync::Arc<lele::kernels::QWeights>)>>,"
        )?;
        writeln!(
            &mut code,
            "    conv_weights_cache: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, bool), (std::vec::Vec<f32>, std::sync::Arc<lele::kernels::ConvWeights>)>>,"
        )?;
        // A persistent workspace: repeated forward() calls reuse every node
        // buffer instead of re-allocating and re-memsetting them per call
        // (the allocator was ~half of the steady-state wall time).
        writeln!(
            &mut code,
            "    ws: std::cell::RefCell<{}Workspace>,",
            struct_name
        )?;
        writeln!(&mut code, "}}")?;
        writeln!(&mut code, "\nimpl<'a> {}<'a> {{", struct_name)?;
        writeln!(&mut code, "    pub fn new(data: &'a [u8]) -> Self {{")?;
        writeln!(&mut code, "        lele::kernels::enable_ftz();")?;
        writeln!(&mut code, "        Self {{")?;
        writeln!(&mut code, "            data,")?;
        writeln!(&mut code, "            _phantom: std::marker::PhantomData,")?;
        writeln!(&mut code, "            #[cfg(target_arch = \"aarch64\")]")?;
        writeln!(
            &mut code,
            "            prepared_weights_cache: std::cell::RefCell::new(std::collections::HashMap::new()),"
        )?;
        writeln!(
            &mut code,
            "            quantized_weights_cache: std::cell::RefCell::new(std::collections::HashMap::new()),"
        )?;
        writeln!(
            &mut code,
            "            qweights_cache: std::cell::RefCell::new(std::collections::HashMap::new()),"
        )?;
        writeln!(
            &mut code,
            "            conv_weights_cache: std::cell::RefCell::new(std::collections::HashMap::new()),"
        )?;
        writeln!(
            &mut code,
            "            ws: std::cell::RefCell::new({}Workspace::new()),",
            struct_name
        )?;
        // Denormals-are-zero on x86: attention/codec blocks produce denormals
        // (SiLU underflow) and every op touching one takes the microcode
        // assist - a 35x GEMM slowdown in the moss audio codec. See
        // lele::kernels::enable_ftz.

        writeln!(&mut code, "        }}")?;
        writeln!(&mut code, "    }}")?;
        for method in &self.custom_methods {
            writeln!(&mut code, "{}", method)?;
        }
        // Generated Chunk Functions
        for func in &chunk_functions {
            writeln!(&mut code, "{}", func)?;
        }

        // ARM prepared weights helper
        writeln!(&mut code, "    #[cfg(target_arch = \"aarch64\")]")?;
        writeln!(
            &mut code,
            "    fn get_prepared_weight(&self, offset: usize, len: usize, k: usize, n: usize, signed: bool) -> std::sync::Arc<lele::kernels::PreparedWeightsArm> {{"
        )?;
        writeln!(&mut code, "        let key = (offset, len);")?;
        writeln!(&mut code, "        {{")?;
        writeln!(
            &mut code,
            "            let cache = self.prepared_weights_cache.borrow();"
        )?;
        writeln!(
            &mut code,
            "            if let Some(pw) = cache.get(&key) {{"
        )?;
        writeln!(&mut code, "                return pw.clone();")?;
        writeln!(&mut code, "            }}")?;
        writeln!(&mut code, "        }}")?;
        writeln!(
            &mut code,
            "        let raw_bytes = &self.data[offset..offset+len];"
        )?;
        writeln!(
            &mut code,
            "        // The ARM kernels take u8 codes: i8 ones are shifted by 128 (their zero point too, see `arm_zero_point`), which leaves `b - zero_point` unchanged."
        )?;
        writeln!(
            &mut code,
            "        let shifted: Vec<u8>;"
        )?;
        writeln!(
            &mut code,
            "        let raw_bytes = if signed {{ shifted = raw_bytes.iter().map(|b| b ^ 0x80).collect(); &shifted[..] }} else {{ raw_bytes }};"
        )?;
        writeln!(
            &mut code,
            "        let pw = std::sync::Arc::new(lele::kernels::prepare_weights_arm(raw_bytes, k, n));"
        )?;
        writeln!(
            &mut code,
            "        self.prepared_weights_cache.borrow_mut().insert(key, pw.clone());"
        )?;
        writeln!(&mut code, "        pw")?;
        writeln!(&mut code, "    }}")?;

        // Int8 weights for QLinearMatMulI8. Preparing is architecture
        // dependent and costs a full pass over the weight, so it happens once
        // per tensor and the result is cached for the life of the model.
        writeln!(
            &mut code,
            "    fn get_quantized_weight(&self, offset: usize, len: usize, k: usize, n: usize, scale: &lele::tensor::TensorView<f32>) -> std::sync::Arc<lele::kernels::QuantizedWeights> {{"
        )?;
        writeln!(
            &mut code,
            "        // Distinct initializers can share identical bytes, and one initializer can sit behind several DequantizeLinear nodes carrying different scales, so the key must include the shape and the cached entry must match the exact scale."
        )?;
        writeln!(&mut code, "        let key = (offset, len, k, n);")?;
        writeln!(&mut code, "        {{")?;
        writeln!(
            &mut code,
            "            let cache = self.quantized_weights_cache.borrow();"
        )?;
        writeln!(
            &mut code,
            "            if let Some((cached_scale, qw)) = cache.get(&key) {{"
        )?;
        writeln!(
            &mut code,
            "                if cached_scale.len() == scale.data.len() && cached_scale.iter().zip(scale.data.iter()).all(|(a, b)| a.to_bits() == b.to_bits()) {{"
        )?;
        writeln!(&mut code, "                    return qw.clone();")?;
        writeln!(&mut code, "                }}")?;
        writeln!(&mut code, "            }}")?;
        writeln!(&mut code, "        }}")?;
        writeln!(
            &mut code,
            "        let raw = &self.data[offset..offset+len];"
        )?;
        writeln!(
            &mut code,
            "        let qw = std::sync::Arc::new(lele::kernels::prepare_quantized_weights(raw, k, n, &scale.data));"
        )?;
        writeln!(
            &mut code,
            "        self.quantized_weights_cache.borrow_mut().insert(key, (scale.data.to_vec(), qw.clone()));"
        )?;
        writeln!(&mut code, "        qw")?;
        writeln!(&mut code, "    }}")?;

        // 8-bit weights packed for the integer GEMM, with their zero points
        // subtracted, so the cached entry must match those and the scales.
        writeln!(
            &mut code,
            "    #[allow(dead_code)]\n    fn get_qweights(&self, offset: usize, len: usize, k: usize, n: usize, signed: bool, zero_point: &[f32], scale: &[f32]) -> std::sync::Arc<lele::kernels::QWeights> {{"
        )?;
        writeln!(&mut code, "        let key = (offset, len, k, n, signed);")?;
        writeln!(
            &mut code,
            "        if let Some((z, s, w)) = self.qweights_cache.borrow().get(&key) {{"
        )?;
        writeln!(
            &mut code,
            "            if z.as_slice() == zero_point && s.as_slice() == scale {{"
        )?;
        writeln!(&mut code, "                return w.clone();")?;
        writeln!(&mut code, "            }}")?;
        writeln!(&mut code, "        }}")?;
        writeln!(
            &mut code,
            "        let zp: Vec<i32> = zero_point.iter().map(|&z| z as i32).collect();"
        )?;
        writeln!(
            &mut code,
            "        let w = std::sync::Arc::new(lele::kernels::QWeights::new(&self.data[offset..offset + len], k, n, signed, &zp, scale));"
        )?;
        writeln!(
            &mut code,
            "        self.qweights_cache.borrow_mut().insert(key, (zero_point.to_vec(), scale.to_vec(), w.clone()));"
        )?;
        writeln!(&mut code, "        w")?;
        writeln!(&mut code, "    }}")?;

        // ConvInteger weights, prepared with their zero points, which the entry must match.
        writeln!(
            &mut code,
            "    #[allow(dead_code)]\n    fn get_conv_weights(&self, offset: usize, len: usize, shape: [usize; 4], groups: usize, signed: bool, zero_point: &[f32]) -> std::sync::Arc<lele::kernels::ConvWeights> {{"
        )?;
        writeln!(&mut code, "        let key = (offset, len, groups, signed);")?;
        writeln!(
            &mut code,
            "        if let Some((z, w)) = self.conv_weights_cache.borrow().get(&key) {{"
        )?;
        writeln!(&mut code, "            if z.as_slice() == zero_point {{")?;
        writeln!(&mut code, "                return w.clone();")?;
        writeln!(&mut code, "            }}")?;
        writeln!(&mut code, "        }}")?;
        writeln!(
            &mut code,
            "        let zp: Vec<i32> = zero_point.iter().map(|&z| z as i32).collect();"
        )?;
        writeln!(
            &mut code,
            "        let w = std::sync::Arc::new(lele::kernels::ConvWeights::new(&self.data[offset..offset + len], &shape, groups, signed, &zp));"
        )?;
        writeln!(
            &mut code,
            "        self.conv_weights_cache.borrow_mut().insert(key, (zero_point.to_vec(), w.clone()));"
        )?;
        writeln!(&mut code, "        w")?;
        writeln!(&mut code, "    }}")?;

        // Helpers for weights
        writeln!(
            &mut code,
            "    pub fn weight_f32(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'a, f32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_f32(&self.data[offset..offset+len], shape)"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_i64(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, i64> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_i64(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_i32_i64(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, i64> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_i32_as_i64(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_i32(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, i32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_i32(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_i64_f32(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, f32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_i64_as_f32(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_i32_f32(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, f32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_i32_as_f32(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_u8(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, f32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_u8(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_i8(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, f32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_i8(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        writeln!(
            &mut code,
            "    pub fn weight_f16(&self, offset: usize, len: usize, shape: &'a [usize]) -> TensorView<'static, f32> {{"
        )?;
        writeln!(
            &mut code,
            "        TensorView::from_bytes_f16(&self.data[offset..offset+len], shape.to_vec())"
        )?;
        writeln!(&mut code, "    }}")?;

        // Raw byte accessors for prepared weights (no f32 conversion)
        writeln!(
            &mut code,
            "    pub fn weight_u8_raw(&self, offset: usize, len: usize) -> &'a [u8] {{"
        )?;
        writeln!(&mut code, "        &self.data[offset..offset+len]")?;
        writeln!(&mut code, "    }}")?;

        // Inference Function
        writeln!(&mut code, "\n    // Inference Entry Point")?;
        let args: Vec<String> = graph
            .input
            .iter()
            .map(|i| {
                let name = sanitize_name(&i.name);
                let ty = var_types.get(&name).map(|s| s.as_str()).unwrap_or("f32");
                if ty == "f32" {
                    format!("{}: TensorView<'a>", name)
                } else {
                    format!("{}: TensorView<'a, {}>", name, ty)
                }
            })
            .collect();
        // Generate return type
        let ret_types: Vec<String> = graph
            .output
            .iter()
            .map(|o| {
                let name = sanitize_name(&o.name);
                let ty = var_types.get(&name).map(|s| s.as_str()).unwrap_or("f32");
                if ty == "f32" {
                    "TensorView<'a>".to_string()
                } else {
                    format!("TensorView<'a, {}>", ty)
                }
            })
            .collect();
        let ret_sig = if ret_types.len() == 1 {
            ret_types[0].clone()
        } else {
            format!("({})", ret_types.join(", "))
        };
        // forward (legacy)
        writeln!(
            &mut code,
            "    pub fn forward(&self, {}) -> {} {{",
            args.join(", "),
            ret_sig.replace("'a", "'static")
        )?;
        let arg_names_str = graph
            .input
            .iter()
            .map(|i| sanitize_name(&i.name))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            &mut code,
            "        let mut ws = self.ws.borrow_mut();"
        )?;
        writeln!(
            &mut code,
            "        let res = self.forward_with_workspace(&mut ws, {});",
            arg_names_str
        )?;
        let ret_vals_owned: Vec<String> = if graph.output.len() == 1 {
            vec!["res.to_owned()".to_string()]
        } else {
            (0..graph.output.len())
                .map(|i| format!("res.{}.to_owned()", i))
                .collect()
        };
        let ret_str_owned = if ret_vals_owned.len() == 1 {
            ret_vals_owned[0].clone()
        } else {
            format!("({})", ret_vals_owned.join(", "))
        };
        writeln!(&mut code, "        {}", ret_str_owned)?;
        writeln!(&mut code, "    }}")?;

        // forward_with_workspace
        writeln!(
            &mut code,
            "    pub fn forward_with_workspace<'w>(&self, ws: &'w mut {}Workspace, {}) -> {} {{",
            struct_name,
            args.join(", ").replace("'a", "'w"),
            ret_sig.replace("'a", "'w")
        )?;
        // Inputs pinned via `with_input_shape` must arrive with the shape
        // they were compiled for: buffers sized statically would otherwise
        // be overrun by a different shape.
        for inp in graph.input.iter() {
            if let Some(shape) = self.input_shapes.get(&inp.name) {
                writeln!(
                    &mut code,
                    "        assert_eq!(&{}.shape[..], &[{}][..], \"input {} was compiled for shape {:?}\");",
                    sanitize_name(&inp.name),
                    shape
                        .iter()
                        .map(|s| format!("{s}usize"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    inp.name,
                    shape
                )?;
            }
        }
        // Generate Body
        code.extend_from_slice(body_str.as_bytes());
        // Return outputs
        let ret_vals: Vec<String> = graph
            .output
            .iter()
            .map(|o| {
                let name = sanitize_name(&o.name);
                let target_type = var_types.get(&name).map(|s| s.as_str()).unwrap_or("f32");
                if let Some((offset, len, shape, data_type)) = weight_lookup.get(&name) {
                    if target_type == "i64" {
                        match data_type {
                            7 => format!("self.weight_i64({}, {}, &{:?})", offset, len, shape),
                            6 => format!("self.weight_i32_i64({}, {}, &{:?})", offset, len, shape),
                            _ => format!("self.weight_i64({}, {}, &{:?})", offset, len, shape),
                        }
                    } else {
                        match data_type {
                            1 => format!("self.weight_f32({}, {}, &{:?})", offset, len, shape),
                            2 => format!("self.weight_u8({}, {}, &{:?})", offset, len, shape),
                            3 => format!("self.weight_i8({}, {}, &{:?})", offset, len, shape),
                            6 => format!("self.weight_i32_f32({}, {}, &{:?})", offset, len, shape),
                            7 => format!("self.weight_i64_f32({}, {}, &{:?})", offset, len, shape),
                            10 => format!("self.weight_f16({}, {}, &{:?})", offset, len, shape),
                            _ => format!("self.weight_f32({}, {}, &{:?})", offset, len, shape),
                        }
                    }
                } else {
                    name
                }
            })
            .collect();
        if ret_vals.len() == 1 {
            writeln!(&mut code, "        {}", ret_vals[0])?;
        } else {
            writeln!(&mut code, "        ({})", ret_vals.join(", "))?;
        }
        writeln!(&mut code, "    }}")?; // End forward
        writeln!(&mut code, "}}")?; // End impl
        Ok(CompilationResult {
            code: String::from_utf8(code).map_err(|e| format!("UTF-8 error: {}", e))?,
            weights: weights_data,
            content_hashes: content_hash_map,
        })
    }
}
pub fn sanitize_name(name: &str) -> String {
    let s = name
        .replace(".", "_")
        .replace("/", "_")
        .replace("-", "_")
        .replace(":", "_");
    if s.chars().next().is_some_and(|c| c.is_numeric()) {
        format!("_{}", s)
    } else {
        s
    }
}

fn compute_hash(bytes: &[u8]) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

fn collect_weights(
    graph: &GraphProto,
    bin_data: &mut Vec<u8>,
    offset_map: &mut Vec<(String, usize, usize, Vec<usize>, i32)>,
    current_offset: &mut usize,
    int64_map: &mut HashMap<String, (Vec<i64>, Vec<usize>)>,
    content_hash_map: &mut HashMap<u64, (usize, usize)>,
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Initializers
    for init in &graph.initializer {
        // Populate int64_map for INT64 types
        if init.data_type == 7 || init.data_type == 6 {
            // INT64 or INT32
            if let Ok((data, dims)) = tensor_to_array(init) {
                let ints: Vec<i64> = data.iter().map(|&x| x as i64).collect();
                int64_map.insert(init.name.clone(), (ints, dims));
            }
        }

        match crate::model::tensor_to_vec_u8(init) {
            Ok((bytes, shape, data_type)) => {
                if !bytes.is_empty() {
                    // Compute content hash for deduplication
                    let hash = compute_hash(&bytes);

                    // Check if we already have identical weight content
                    if let Some(&(existing_offset, existing_len)) = content_hash_map.get(&hash) {
                        // Reuse existing offset, but keep current weight's shape and dtype
                        offset_map.push((
                            init.name.clone(),
                            existing_offset,
                            existing_len,
                            shape,
                            data_type,
                        ));
                    } else {
                        // New weight: align, write, and record
                        let remainder = *current_offset % 16;
                        if remainder != 0 {
                            let padding = 16 - remainder;
                            bin_data.write_all(&vec![0u8; padding])?;
                            *current_offset += padding;
                        }

                        bin_data.write_all(&bytes)?;
                        offset_map.push((
                            init.name.clone(),
                            *current_offset,
                            bytes.len(),
                            shape.clone(),
                            data_type,
                        ));
                        content_hash_map.insert(hash, (*current_offset, bytes.len()));
                        *current_offset += bytes.len();
                    }
                }
            }
            Err(_) => {}
        }
    }
    // 2. Constants
    for node in &graph.node {
        if node.op_type == "Constant"
            && let Some(attr) = node.attribute.iter().find(|a| a.name == "value")
            && let Some(t) = &attr.t
        {
            // Populate int64_map for INT64 types
            if t.data_type == 7 || t.data_type == 6 {
                // INT64 or INT32
                if let Ok((data, dims)) = tensor_to_array(t) {
                    let ints: Vec<i64> = data.iter().map(|&x| x as i64).collect();
                    if let Some(out_name) = node.output.first() {
                        int64_map.insert(out_name.clone(), (ints, dims));
                    }
                }
            }

            if let Ok((bytes, shape, data_type)) = crate::model::tensor_to_vec_u8(t) {
                if !bytes.is_empty() {
                    // Compute content hash for deduplication
                    let hash = compute_hash(&bytes);

                    // Check if we already have identical weight content
                    if let Some(&(existing_offset, existing_len)) = content_hash_map.get(&hash) {
                        // Reuse existing offset, but keep current weight's shape and dtype
                        if let Some(out_name) = node.output.first() {
                            offset_map.push((
                                out_name.clone(),
                                existing_offset,
                                existing_len,
                                shape,
                                data_type,
                            ));
                        }
                    } else {
                        // New weight: align, write, and record
                        let remainder = *current_offset % 16;
                        if remainder != 0 {
                            let padding = 16 - remainder;
                            bin_data.write_all(&vec![0u8; padding])?;
                            *current_offset += padding;
                        }

                        bin_data.write_all(&bytes)?;
                        if let Some(out_name) = node.output.first() {
                            offset_map.push((
                                out_name.clone(),
                                *current_offset,
                                bytes.len(),
                                shape.clone(),
                                data_type,
                            ));
                            content_hash_map.insert(hash, (*current_offset, bytes.len()));
                            *current_offset += bytes.len();
                        }
                    }
                }
            }
        }
        // 3. Recurse
        for attr in &node.attribute {
            if let Some(g) = &attr.g {
                collect_weights(g, bin_data, offset_map, current_offset, int64_map, content_hash_map)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod qdq_fusion_tests {
    use super::*;
    use crate::model::onnx_proto::{AttributeProto, ValueInfoProto};

    fn node(op: &str, inputs: &[&str], output: &str, attrs: &[(&str, i64)]) -> NodeProto {
        NodeProto {
            op_type: op.to_string(),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: vec![output.to_string()],
            attribute: attrs
                .iter()
                .map(|(name, i)| AttributeProto {
                    name: name.to_string(),
                    i: *i,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    /// Graph of `nodes` whose last node's output is the only graph output.
    fn graph(nodes: Vec<NodeProto>) -> GraphProto {
        let last = nodes.last().unwrap().output[0].clone();
        GraphProto {
            node: nodes,
            output: vec![ValueInfoProto {
                name: last,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn op_types(g: &GraphProto) -> Vec<&str> {
        g.node.iter().map(|n| n.op_type.as_str()).collect()
    }

    #[test]
    fn fuses_matching_quantize_dequantize_pair() {
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s", "z"], "q", &[("output_dtype", 2)]),
            node("DequantizeLinear", &["q", "s", "z"], "y", &[]),
        ]);
        Compiler::fuse_qdq(&mut g);
        assert_eq!(op_types(&g), ["FakeQuantizeLinear"]);
        // The fused node keeps the producer's operands and attributes but takes
        // the consumer's output name.
        assert_eq!(g.node[0].input, ["x", "s", "z"]);
        assert_eq!(g.node[0].output, ["y"]);
        assert_eq!(g.node[0].attribute[0].name, "output_dtype");
    }

    #[test]
    fn fuses_pair_that_is_not_adjacent() {
        // Hoisting the DequantizeLinear onto the QuantizeLinear is safe because
        // they share their scale and zero-point operands.
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s", "z"], "q", &[]),
            node("Relu", &["other"], "unrelated", &[]),
            node("DequantizeLinear", &["q", "s", "z"], "y", &[]),
            node("Relu", &["y"], "out", &[]),
        ]);
        Compiler::fuse_qdq(&mut g);
        assert_eq!(op_types(&g), ["FakeQuantizeLinear", "Relu", "Relu"]);
        assert_eq!(g.node[0].output, ["y"]);
    }

    #[test]
    fn keeps_pair_when_quantized_tensor_has_another_consumer() {
        // `q` also feeds MatMulInteger, so the integer codes are still needed.
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s", "z"], "q", &[]),
            node("MatMulInteger", &["q", "w"], "m", &[]),
            node("DequantizeLinear", &["q", "s", "z"], "y", &[]),
            node("Add", &["y", "m"], "out", &[]),
        ]);
        Compiler::fuse_qdq(&mut g);
        assert_eq!(
            op_types(&g),
            ["QuantizeLinear", "MatMulInteger", "DequantizeLinear", "Add"]
        );
    }

    #[test]
    fn keeps_pair_when_quantized_tensor_is_a_graph_output() {
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s", "z"], "q", &[]),
            node("DequantizeLinear", &["q", "s", "z"], "y", &[]),
        ]);
        g.output.push(ValueInfoProto {
            name: "q".to_string(),
            ..Default::default()
        });
        Compiler::fuse_qdq(&mut g);
        assert_eq!(op_types(&g), ["QuantizeLinear", "DequantizeLinear"]);
    }

    #[test]
    fn keeps_pair_with_mismatched_quantization_params() {
        // Different scale: not a round trip, the values really do change.
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s1", "z"], "q", &[]),
            node("DequantizeLinear", &["q", "s2", "z"], "y", &[]),
        ]);
        Compiler::fuse_qdq(&mut g);
        assert_eq!(op_types(&g), ["QuantizeLinear", "DequantizeLinear"]);

        // Different axis: the parameters broadcast over different slices.
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s", "z"], "q", &[("axis", 0)]),
            node("DequantizeLinear", &["q", "s", "z"], "y", &[("axis", 1)]),
        ]);
        Compiler::fuse_qdq(&mut g);
        assert_eq!(op_types(&g), ["QuantizeLinear", "DequantizeLinear"]);

        // Zero point present on only one side.
        let mut g = graph(vec![
            node("QuantizeLinear", &["x", "s", "z"], "q", &[]),
            node("DequantizeLinear", &["q", "s"], "y", &[]),
        ]);
        Compiler::fuse_qdq(&mut g);
        assert_eq!(op_types(&g), ["QuantizeLinear", "DequantizeLinear"]);
    }
}

#[cfg(test)]
mod codegen_smoke_tests {
    use super::*;
    use crate::model::onnx_proto::ValueInfoProto;

    fn graph(nodes: Vec<NodeProto>, inputs: &[&str]) -> GraphProto {
        let last = nodes.last().unwrap().output[0].clone();
        GraphProto {
            node: nodes,
            input: inputs
                .iter()
                .map(|name| ValueInfoProto {
                    name: name.to_string(),
                    ..Default::default()
                })
                .collect(),
            output: vec![ValueInfoProto {
                name: last,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// The weight-cache helper is emitted verbatim for every compiled model, so
    /// a trivial graph is enough to exercise it. It must store an owned copy of
    /// the DequantizeLinear scale: `TensorView::data` is a `Cow<[f32]>` while
    /// the cache field is a `Vec<f32>`, so cloning the `Cow` produces code that
    /// does not type-check (this regressed whenever a model was regenerated).
    #[test]
    fn weight_cache_stores_owned_scale() {
        let g = graph(
            vec![NodeProto {
                op_type: "Relu".to_string(),
                input: vec!["x".to_string()],
                output: vec!["y".to_string()],
                ..Default::default()
            }],
            &["x"],
        );

        let result = Compiler::new()
            .with_name("WeightCacheSmoke")
            .compile(&g)
            .expect("compilation of a trivial graph should succeed");

        assert!(
            result.code.contains("quantized_weights_cache"),
            "generated code should contain the quantized weight cache helper"
        );
        assert!(
            result.code.contains("(scale.data.to_vec(), qw.clone())"),
            "weight cache must store an owned Vec<f32> scale copy"
        );
        assert!(
            !result.code.contains("scale.data.clone()"),
            "weight cache must not clone the Cow<[f32]> scale (does not type-check)"
        );
    }
}

#[cfg(test)]
mod qdq_matmul_fusion_tests {
    use super::*;
    use crate::model::onnx_proto::{AttributeProto, ValueInfoProto};

    fn node(op: &str, inputs: &[&str], output: &str, attrs: &[(&str, i64)]) -> NodeProto {
        NodeProto {
            op_type: op.to_string(),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: vec![output.to_string()],
            attribute: attrs
                .iter()
                .map(|(name, i)| AttributeProto {
                    name: name.to_string(),
                    i: *i,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    fn init(name: &str, data_type: i32, dims: &[i64], raw: Vec<u8>) -> TensorProto {
        TensorProto {
            name: name.to_string(),
            data_type,
            dims: dims.to_vec(),
            raw_data: raw,
            ..Default::default()
        }
    }

    /// int8 weight, per-channel f32 scale, uint8 activation scale/zero point:
    /// the shapes `fuse_qdq_matmul` is meant to accept.
    fn initializers() -> Vec<TensorProto> {
        vec![
            init("w", 3, &[4, 2], vec![1u8; 8]),
            init("w_scale", 1, &[2], vec![0u8; 8]),
            init("w_zp", 3, &[2], vec![0u8; 2]),
            init("a_scale", 1, &[], vec![0u8; 4]),
            init("a_zp", 2, &[], vec![7u8]),
        ]
    }

    fn graph(nodes: Vec<NodeProto>) -> GraphProto {
        let last = nodes.last().unwrap().output[0].clone();
        GraphProto {
            node: nodes,
            initializer: initializers(),
            output: vec![ValueInfoProto {
                name: last,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// Activation dequantize, weight dequantize, matmul.
    fn nodes() -> Vec<NodeProto> {
        vec![
            node("DequantizeLinear", &["xq", "a_scale", "a_zp"], "a", &[]),
            node("DequantizeLinear", &["w", "w_scale", "w_zp"], "wd", &[("axis", 1)]),
            node("MatMul", &["a", "wd"], "y", &[]),
        ]
    }

    fn op_types(g: &GraphProto) -> Vec<&str> {
        g.node.iter().map(|n| n.op_type.as_str()).collect()
    }

    #[test]
    fn rewrites_matmul_against_dequantized_int8_weight() {
        let mut g = graph(nodes());
        Compiler::fuse_qdq_matmul(&mut g);
        // The weight's DequantizeLinear is gone; the activation's stays.
        assert_eq!(op_types(&g), ["DequantizeLinear", "QLinearMatMulI8"]);
        assert_eq!(
            g.node[1].input,
            ["a", "a_scale", "a_zp", "w", "w_scale"],
            "the fused node carries both quantizations' parameters"
        );
        assert_eq!(g.node[1].output, ["y"]);
    }

    #[test]
    fn keeps_matmul_when_weight_zero_point_is_not_zero() {
        // An asymmetric weight needs a second correction term the kernel does
        // not compute.
        let mut g = graph(nodes());
        g.initializer
            .iter_mut()
            .find(|t| t.name == "w_zp")
            .unwrap()
            .raw_data = vec![3u8, 0u8];
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }

    #[test]
    fn keeps_matmul_when_weight_is_uint8() {
        let mut g = graph(nodes());
        g.initializer
            .iter_mut()
            .find(|t| t.name == "w")
            .unwrap()
            .data_type = 2;
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }

    #[test]
    fn keeps_matmul_when_weight_scale_runs_along_k() {
        // axis 0 scales each input channel, which cannot be lifted out of the
        // accumulation the way an output-channel scale can.
        let mut g = graph(nodes());
        let dq_w = g.node.iter_mut().find(|n| n.input[0] == "w").unwrap();
        dq_w.attribute[0].i = 0;
        g.initializer
            .iter_mut()
            .find(|t| t.name == "w_scale")
            .unwrap()
            .dims = vec![4];
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }

    #[test]
    fn fuses_when_weight_scale_is_per_tensor() {
        // A single scale has no axis to disagree about.
        let mut g = graph(nodes());
        let dq_w = g.node.iter_mut().find(|n| n.input[0] == "w").unwrap();
        dq_w.attribute[0].i = 0;
        g.initializer
            .iter_mut()
            .find(|t| t.name == "w_scale")
            .unwrap()
            .dims = vec![];
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"QLinearMatMulI8"));
    }

    #[test]
    fn keeps_matmul_when_dequantized_weight_has_another_consumer() {
        // Dropping the DequantizeLinear would leave the other consumer without
        // its input.
        let mut n = nodes();
        n.push(node("Relu", &["wd"], "other", &[]));
        let mut g = graph(n);
        Compiler::fuse_qdq_matmul(&mut g);
        assert!(op_types(&g).contains(&"MatMul"));
        assert_eq!(op_types(&g).iter().filter(|o| **o == "DequantizeLinear").count(), 2);
    }

    #[test]
    fn keeps_matmul_when_activation_is_not_dequantized() {
        // Without the activation's scale and zero point there is nothing to
        // requantize against.
        let mut n = nodes();
        n[0] = node("Relu", &["xq"], "a", &[]);
        let mut g = graph(n);
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }

    #[test]
    fn keeps_matmul_when_activation_zero_point_is_int8() {
        // The integer kernel multiplies unsigned activations by signed weights.
        let mut g = graph(nodes());
        g.initializer
            .iter_mut()
            .find(|t| t.name == "a_zp")
            .unwrap()
            .data_type = 3;
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }

    #[test]
    fn keeps_matmul_when_activation_scale_is_per_channel() {
        let mut g = graph(nodes());
        g.initializer
            .iter_mut()
            .find(|t| t.name == "a_scale")
            .unwrap()
            .dims = vec![4];
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }

    #[test]
    fn keeps_matmul_between_two_activations() {
        // Attention scores: both operands are dequantized activations, so there
        // is no static weight to pack.
        let mut n = nodes();
        n[1] = node("DequantizeLinear", &["vq", "a_scale", "a_zp"], "wd", &[]);
        let mut g = graph(n);
        Compiler::fuse_qdq_matmul(&mut g);
        assert_eq!(op_types(&g).last(), Some(&"MatMul"));
    }
}
