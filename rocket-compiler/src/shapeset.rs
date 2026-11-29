//! Shape sets: static specializations behind one entry point
//! (agent-docs/runtime-shapes-design.md, section 5 and Phase 4).
//!
//! `tools/import_onnx.py --dim height=224,160 --dim width=224,192` writes one
//! torch module holding one entry function per shape, `@main_graph$224x224`
//! and `@main_graph$160x192`, plus a `rocket.shape_set` module attribute that
//! says which input dims select each. IREE's input conversion gives every
//! body its own ABI stubs, a sync `@F` and an async `@F$async`, which is
//! already `#util.inline.never`. After the `abi` phase, [`install`] replaces
//! those entry points with one pair:
//!
//! - **`@main_graph$async`** reads each selecting dim with
//!   `hal.buffer_view.dim`. It calls the first body whose shape matches, with
//!   the caller's fences, and it fails with `INVALID_ARGUMENT` naming the set
//!   when no body matches.
//! - **`@main_graph`** is the sync stub IREE generated for the first body,
//!   pointed at the dispatcher.
//!
//! The body stubs are erased and the `$async` bodies made private, so the
//! module's ABI is the single-shape one. A caller cannot tell a shape set
//! from a static build, except that more than one shape works.
//!
//! **Why the dispatch sits here and not in the torch function.** Measured at
//! the Phase 4 gate: an `scf.if` around calls inside the model function gets
//! the bodies inlined into its arms. There IREE's const-expr analysis widens
//! every weight's user to the `scf.if` (`ConstExpr.cpp`,
//! `tryExpandToUseOrUseParent`), so no weight transpose is hoisted,
//! rocket-pack-weights finds no constant filter, and int8 ResNet50 grows by
//! 44%.
//!
//! At the ABI level the bodies stay out of line. Each one compiles exactly
//! as its static build, and IREE folds the identical weights to one copy.

use std::ffi::c_void;

use crate::compiler::mlir::{MlirApi, MlirAttribute, MlirBlock, MlirOperation, MlirStringRef};

/// The module attribute `tools/import_onnx.py` writes.
pub const ATTR: &str = "rocket.shape_set";

/// The phase whose output holds the ABI stubs; [`install`] runs on it.
pub const PHASE: &str = "abi";

/// One selecting dim of one body: input `arg`'s extent `dim` in `lo..=hi`
/// (`hi = None`: no upper bound).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DimMatch {
    pub arg: usize,
    pub dim: usize,
    pub lo: i64,
    pub hi: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Body {
    /// The torch entry function's name, e.g. `main_graph$224x224`.
    pub function: String,
    /// What the importer was told, e.g. `height=224 width=224`, for messages.
    pub shape: String,
    pub matches: Vec<DimMatch>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeSet {
    /// The public name, e.g. `main_graph`.
    pub entry: String,
    /// In dispatch order: the first that matches is called.
    pub bodies: Vec<Body>,
}

/// A `util.func`'s type, printed, as argument and result type lists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub inputs: Vec<String>,
    pub results: Vec<String>,
}

impl ShapeSet {
    pub fn validate(&self) -> Result<(), String> {
        if self.bodies.len() < 2 {
            return Err(format!(
                "{ATTR}: {} specialization(s); a shape set needs at least two",
                self.bodies.len()
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for body in &self.bodies {
            if body.function == self.entry || body.function == format!("{}$async", self.entry) {
                return Err(format!(
                    "{ATTR}: a body is named like the entry point, @{}",
                    body.function
                ));
            }
            if !seen.insert(body.function.as_str()) {
                return Err(format!("{ATTR}: @{} is listed twice", body.function));
            }
            if body.matches.is_empty() {
                return Err(format!("{ATTR}: @{} has no selecting dim", body.function));
            }
            for m in &body.matches {
                if m.lo < 0 || m.hi.is_some_and(|hi| hi < m.lo) {
                    return Err(format!(
                        "{ATTR}: @{}: input {} dim {} has an empty range {}..{:?}",
                        body.function, m.arg, m.dim, m.lo, m.hi
                    ));
                }
            }
        }
        // First match wins, so a body every one of whose shapes an earlier
        // body already takes is never called: a range listed before a
        // static shape inside it, say.
        for (j, later) in self.bodies.iter().enumerate() {
            if let Some(earlier) = self.bodies[..j].iter().find(|e| covers(e, later)) {
                return Err(format!(
                    "{ATTR}: @{} ({}) can never be called: @{} ({}) comes first and takes \
                     every shape it would; list the narrower shape first",
                    later.function, later.shape, earlier.function, earlier.shape
                ));
            }
        }
        Ok(())
    }

    /// The build record's `shape_set` value: each body and its selection, in
    /// dispatch order.
    pub fn record(&self) -> String {
        self.bodies
            .iter()
            .map(|body| {
                let dims: Vec<String> = body
                    .matches
                    .iter()
                    .map(|m| match m.hi {
                        Some(hi) if hi == m.lo => format!("{}.{}={}", m.arg, m.dim, m.lo),
                        Some(hi) => format!("{}.{}={}:{}", m.arg, m.dim, m.lo, hi),
                        None => format!("{}.{}={}:", m.arg, m.dim, m.lo),
                    })
                    .collect();
                format!("{}({})", body.function, dims.join(","))
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// What the miss arm says: every shape the module holds.
    fn miss_message(&self) -> String {
        let shapes: Vec<String> = self
            .bodies
            .iter()
            .map(|b| format!("{} (@{})", b.shape, b.function))
            .collect();
        format!(
            "{}: the input's shape matches no specialization in this module's shape set: {}",
            self.entry,
            shapes.join(", ")
        )
    }

    /// The text of `@<entry>$async`: `attributes` is the attribute dictionary
    /// body, copied from the first body's `$async`.
    pub fn dispatcher_source(&self, signature: &Signature, attributes: &str) -> String {
        let args: Vec<String> = signature
            .inputs
            .iter()
            .enumerate()
            .map(|(i, ty)| format!("%arg{i}: {ty}"))
            .collect();
        let call_args: Vec<String> = (0..signature.inputs.len())
            .map(|i| format!("%arg{i}"))
            .collect();
        let call_type = format!(
            "({}) -> {}",
            signature.inputs.join(", "),
            results_text(&signature.results)
        );
        let result_list = format!("({})", signature.results.join(", "));
        let mut out = vec![format!(
            "util.func public @{}$async({}) -> {} attributes {{{attributes}}} {{",
            self.entry,
            args.join(", "),
            results_text(&signature.results)
        )];
        // Each selecting extent read once, however many bodies test it.
        let mut dims: Vec<(usize, usize)> = Vec::new();
        for body in &self.bodies {
            for m in &body.matches {
                if !dims.contains(&(m.arg, m.dim)) {
                    dims.push((m.arg, m.dim));
                }
            }
        }
        for (arg, dim) in &dims {
            out.push(format!(
                "  %dim_{arg}_{dim} = hal.buffer_view.dim<%arg{arg} : !hal.buffer_view>[{dim}] : index"
            ));
        }
        let (lines, values) = self.arm(0, "  ", &call_args, &call_type, &result_list, signature);
        out.extend(lines);
        out.push(format!(
            "  util.return {} : {}",
            values.join(", "),
            signature.results.join(", ")
        ));
        out.push("}".to_string());
        out.join("\n")
    }

    /// Body `i`'s test and call, with the rest of the set (and finally the
    /// miss) in its `else`. Returns the lines and the values they define.
    fn arm(
        &self,
        i: usize,
        indent: &str,
        call_args: &[String],
        call_type: &str,
        result_list: &str,
        signature: &Signature,
    ) -> (Vec<String>, Vec<String>) {
        let n = signature.results.len();
        let values = |name: &str| -> Vec<String> {
            if n == 1 {
                vec![format!("%{name}")]
            } else {
                (0..n).map(|k| format!("%{name}#{k}")).collect()
            }
        };
        let def = |name: &str| {
            if n == 1 {
                format!("%{name}")
            } else {
                format!("%{name}:{n}")
            }
        };
        let mut out = Vec::new();
        if i == self.bodies.len() {
            out.push(format!("{indent}%miss_code = arith.constant 3 : i32"));
            out.push(format!(
                "{indent}util.status.check_ok %miss_code, \"{}\"",
                escape(&self.miss_message())
            ));
            let mut nulls = Vec::new();
            for (k, ty) in signature.results.iter().enumerate() {
                out.push(format!("{indent}%miss_{k} = util.null : {ty}"));
                nulls.push(format!("%miss_{k}"));
            }
            return (out, nulls);
        }
        let body = &self.bodies[i];
        let mut terms = Vec::new();
        for (j, m) in body.matches.iter().enumerate() {
            let d = format!("%dim_{}_{}", m.arg, m.dim);
            if m.hi == Some(m.lo) {
                out.push(format!(
                    "{indent}%b{i}_{j}_v = arith.constant {} : index",
                    m.lo
                ));
                out.push(format!(
                    "{indent}%b{i}_{j} = arith.cmpi eq, {d}, %b{i}_{j}_v : index"
                ));
                terms.push(format!("%b{i}_{j}"));
            } else {
                out.push(format!(
                    "{indent}%b{i}_{j}_lo = arith.constant {} : index",
                    m.lo
                ));
                out.push(format!(
                    "{indent}%b{i}_{j}_ge = arith.cmpi uge, {d}, %b{i}_{j}_lo : index"
                ));
                terms.push(format!("%b{i}_{j}_ge"));
                if let Some(hi) = m.hi {
                    out.push(format!(
                        "{indent}%b{i}_{j}_hi = arith.constant {hi} : index"
                    ));
                    out.push(format!(
                        "{indent}%b{i}_{j}_le = arith.cmpi ule, {d}, %b{i}_{j}_hi : index"
                    ));
                    terms.push(format!("%b{i}_{j}_le"));
                }
            }
        }
        let mut cond = terms[0].clone();
        for (k, term) in terms.iter().enumerate().skip(1) {
            let next = format!("%b{i}_and{k}");
            out.push(format!("{indent}{next} = arith.andi {cond}, {term} : i1"));
            cond = next;
        }
        let inner = format!("{indent}  ");
        out.push(format!(
            "{indent}{} = scf.if {cond} -> {result_list} {{",
            def(&format!("s{i}"))
        ));
        out.push(format!(
            "{inner}{} = util.call @{}$async({}) : {call_type}",
            def(&format!("r{i}")),
            body.function,
            call_args.join(", ")
        ));
        out.push(format!(
            "{inner}scf.yield {} : {}",
            values(&format!("r{i}")).join(", "),
            signature.results.join(", ")
        ));
        out.push(format!("{indent}}} else {{"));
        let (rest, rest_values) =
            self.arm(i + 1, &inner, call_args, call_type, result_list, signature);
        out.extend(rest);
        out.push(format!(
            "{inner}scf.yield {} : {}",
            rest_values.join(", "),
            signature.results.join(", ")
        ));
        out.push(format!("{indent}}}"));
        (out, values(&format!("s{i}")))
    }
}

/// Whether every input `later` selects is also selected by `earlier`.
fn covers(earlier: &Body, later: &Body) -> bool {
    earlier.matches.iter().all(|e| {
        later.matches.iter().any(|l| {
            l.arg == e.arg
                && l.dim == e.dim
                && l.lo >= e.lo
                && match (e.hi, l.hi) {
                    (None, _) => true,
                    (Some(eh), Some(lh)) => lh <= eh,
                    (Some(_), None) => false,
                }
        })
    })
}

fn results_text(results: &[String]) -> String {
    if results.len() == 1 {
        results[0].clone()
    } else {
        format!("({})", results.join(", "))
    }
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Splits on commas outside `()`, `[]`, `<>` and `{}`.
fn split_top_level(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    for (i, ch) in text.char_indices() {
        match ch {
            '(' | '[' | '<' | '{' => depth += 1,
            ')' | ']' | '>' | '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(text[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = text[start..].trim();
    if !last.is_empty() {
        parts.push(last.to_string());
    }
    parts
}

/// `(A, B) -> C` or `(A) -> (C, D)`, as `function_type` prints.
pub fn parse_function_type(text: &str) -> Result<Signature, String> {
    let text = text.trim();
    let bad = || format!("cannot read the function type `{text}`");
    let rest = text.strip_prefix('(').ok_or_else(bad)?;
    let mut depth = 1i32;
    let mut close = None;
    for (i, ch) in rest.char_indices() {
        match ch {
            '(' | '[' | '<' | '{' => depth += 1,
            ')' | ']' | '>' | '}' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close.ok_or_else(bad)?;
    let inputs = split_top_level(&rest[..close]);
    let results = rest[close + 1..]
        .trim()
        .strip_prefix("->")
        .ok_or_else(bad)?
        .trim();
    let results = match results.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        Some(inner) => split_top_level(inner),
        None => vec![results.to_string()],
    };
    Ok(Signature { inputs, results })
}

// ---- Reading and installing, over the C API --------------------------------

fn print_attribute(api: &MlirApi, attr: MlirAttribute) -> String {
    crate::sections::print_attribute(api, attr)
}

fn print_operation(api: &MlirApi, op: MlirOperation) -> String {
    unsafe extern "C" fn append(piece: MlirStringRef<'static>, user_data: *mut c_void) {
        let out = unsafe { &mut *user_data.cast::<String>() };
        out.push_str(&unsafe { piece.to_owned_string() });
    }
    let mut out = String::new();
    unsafe { (api.mlirOperationPrint)(op, append, (&mut out as *mut String).cast()) };
    out
}

fn attr(api: &MlirApi, op: MlirOperation, name: &str) -> Option<MlirAttribute> {
    let a = unsafe { (api.mlirOperationGetAttributeByName)(op, MlirStringRef::new(name)) };
    (!a.is_null()).then_some(a)
}

fn string_of(api: &MlirApi, a: MlirAttribute) -> Option<String> {
    unsafe {
        (api.mlirAttributeIsAString)(a).then(|| (api.mlirStringAttrGetValue)(a).to_owned_string())
    }
}

fn dict_get(api: &MlirApi, dict: MlirAttribute, key: &str) -> Option<MlirAttribute> {
    unsafe {
        for i in 0..(api.mlirDictionaryAttrGetNumElements)(dict) {
            let element = (api.mlirDictionaryAttrGetElement)(dict, i);
            if (api.mlirIdentifierStr)(element.name).to_owned_string() == key {
                return Some(element.attribute);
            }
        }
    }
    None
}

fn array(api: &MlirApi, a: MlirAttribute) -> Option<Vec<MlirAttribute>> {
    unsafe {
        if !(api.mlirAttributeIsAArray)(a) {
            return None;
        }
        Some(
            (0..(api.mlirArrayAttrGetNumElements)(a))
                .map(|i| (api.mlirArrayAttrGetElement)(a, i))
                .collect(),
        )
    }
}

fn integer(api: &MlirApi, a: MlirAttribute) -> Option<i64> {
    unsafe { (api.mlirAttributeIsAInteger)(a).then(|| (api.mlirIntegerAttrGetValueInt)(a)) }
}

/// The `rocket.shape_set` the importer wrote, if any. Left on the module;
/// [`install`] takes it off.
pub fn read(api: &MlirApi, module: MlirOperation) -> Result<Option<ShapeSet>, String> {
    let Some(set) = attr(api, module, ATTR) else {
        return Ok(None);
    };
    let bad = |what: &str| {
        format!("{ATTR}: {what} (written by tools/import_onnx.py with a set-valued --dim)")
    };
    if !unsafe { (api.mlirAttributeIsADictionary)(set) } {
        return Err(bad("not a dictionary"));
    }
    let entry = dict_get(api, set, "entry")
        .and_then(|a| string_of(api, a))
        .ok_or_else(|| bad("no string `entry`"))?;
    let bodies_attr = dict_get(api, set, "bodies")
        .and_then(|a| array(api, a))
        .ok_or_else(|| bad("no array `bodies`"))?;
    let mut bodies = Vec::new();
    for b in bodies_attr {
        let function = dict_get(api, b, "function")
            .and_then(|a| string_of(api, a))
            .ok_or_else(|| bad("a body without a string `function`"))?;
        let shape = dict_get(api, b, "shape")
            .and_then(|a| string_of(api, a))
            .unwrap_or_default();
        let mut matches = Vec::new();
        for m in dict_get(api, b, "match")
            .and_then(|a| array(api, a))
            .ok_or_else(|| bad("a body without an array `match`"))?
        {
            let v: Vec<i64> = array(api, m)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|a| integer(api, a))
                .collect();
            let [arg, dim, lo, hi] = v[..] else {
                return Err(bad("a `match` entry that is not [arg, dim, lo, hi]"));
            };
            if arg < 0 || dim < 0 {
                return Err(bad("a negative argument or dim index"));
            }
            matches.push(DimMatch {
                arg: arg as usize,
                dim: dim as usize,
                lo,
                hi: (hi >= 0).then_some(hi),
            });
        }
        bodies.push(Body {
            function,
            shape,
            matches,
        });
    }
    let set = ShapeSet { entry, bodies };
    set.validate()?;
    Ok(Some(set))
}

fn module_block(api: &MlirApi, module: MlirOperation) -> MlirBlock {
    unsafe { (api.mlirRegionGetFirstBlock)((api.mlirOperationGetRegion)(module, 0)) }
}

/// Top-level `util.func`s by name.
fn functions(api: &MlirApi, module: MlirOperation) -> Vec<(String, MlirOperation)> {
    let mut out = Vec::new();
    unsafe {
        let mut op = (api.mlirBlockGetFirstOperation)(module_block(api, module));
        while !op.is_null() {
            let name = (api.mlirIdentifierStr)((api.mlirOperationGetName)(op)).to_owned_string();
            if name == "util.func"
                && let Some(sym) = attr(api, op, "sym_name").and_then(|a| string_of(api, a))
            {
                out.push((sym, op));
            }
            op = (api.mlirOperationGetNextInBlock)(op);
        }
    }
    out
}

/// The `$async` body's attributes, for the dispatcher: every discardable one
/// (`iree.abi.model`, `iree.abi.stub`, ...) plus `inlining_policy`.
fn async_attributes(api: &MlirApi, op: MlirOperation, function: &str) -> Result<String, String> {
    for refused in ["arg_attrs", "res_attrs"] {
        if attr(api, op, refused).is_some() {
            return Err(format!(
                "@{function}$async carries `{refused}`, which the shape-set dispatcher does not copy"
            ));
        }
    }
    let mut entries = Vec::new();
    if let Some(policy) = attr(api, op, "inlining_policy") {
        entries.push(format!(
            "inlining_policy = {}",
            print_attribute(api, policy)
        ));
    }
    unsafe {
        for i in 0..(api.mlirOperationGetNumDiscardableAttributes)(op) {
            let named = (api.mlirOperationGetDiscardableAttribute)(op, i);
            let key = (api.mlirIdentifierStr)(named.name).to_owned_string();
            entries.push(format!("{key} = {}", print_attribute(api, named.attribute)));
        }
    }
    Ok(entries.join(", "))
}

fn parse_operation(
    api: &MlirApi,
    module: MlirOperation,
    text: &str,
    what: &str,
) -> Result<MlirOperation, String> {
    let op = unsafe {
        (api.mlirOperationCreateParse)(
            (api.mlirOperationGetContext)(module),
            MlirStringRef::new(text),
            MlirStringRef::new("rocket-shape-set"),
        )
    };
    if op.is_null() {
        return Err(format!(
            "the shape-set {what} did not parse (see diagnostics above):\n{text}"
        ));
    }
    Ok(op)
}

/// What [`install`] did, for the line the CLI prints.
pub struct Installed {
    pub bodies: usize,
    pub dims: usize,
}

/// Replaces the bodies' ABI stubs with one dispatching entry point. Runs on
/// the output of the `abi` phase.
pub fn install(api: &MlirApi, module: MlirOperation, set: &ShapeSet) -> Result<Installed, String> {
    let funcs = functions(api, module);
    let find = |name: &str| funcs.iter().find(|(n, _)| n == name).map(|(_, op)| *op);
    for taken in [set.entry.clone(), format!("{}$async", set.entry)] {
        if find(&taken).is_some() {
            return Err(format!(
                "the module already defines @{taken}, the shape set's entry point; \
                 was it spliced twice?"
            ));
        }
    }
    let mut stubs = Vec::new();
    let mut bodies = Vec::new();
    let mut signature: Option<(String, Signature)> = None;
    for body in &set.bodies {
        let (Some(stub), Some(async_op)) = (
            find(&body.function),
            find(&format!("{}$async", body.function)),
        ) else {
            return Err(format!(
                "{ATTR} names @{f}, but the module has no @{f} / @{f}$async after the abi \
                 phase: the import and the attribute disagree",
                f = body.function
            ));
        };
        let ty = attr(api, async_op, "function_type")
            .map(|a| print_attribute(api, a))
            .ok_or_else(|| format!("@{}$async has no function_type", body.function))?;
        match &signature {
            None => signature = Some((ty.clone(), parse_function_type(&ty)?)),
            Some((first, _)) if *first != ty => {
                return Err(format!(
                    "@{}$async is `{ty}` but @{}$async is `{first}`: every specialization \
                     needs the same calling convention",
                    body.function, set.bodies[0].function
                ));
            }
            Some(_) => {}
        }
        stubs.push(stub);
        bodies.push(async_op);
    }
    let (_, signature) = signature.expect("validate() requires bodies");
    let n = signature.inputs.len();
    if n < 2 || signature.inputs[n - 2..] != ["!hal.fence", "!hal.fence"] {
        return Err(format!(
            "@{}$async is not coarse-fences (`{:?}`); the shape-set dispatcher needs \
             (inputs..., wait fence, signal fence)",
            set.bodies[0].function, signature.inputs
        ));
    }
    if signature.results.is_empty() || signature.results.iter().any(|r| !r.starts_with('!')) {
        return Err(format!(
            "@{}$async returns {:?}; the dispatcher's miss arm needs reference-typed results",
            set.bodies[0].function, signature.results
        ));
    }
    for body in &set.bodies {
        for m in &body.matches {
            if m.arg >= n - 2 || signature.inputs[m.arg] != "!hal.buffer_view" {
                return Err(format!(
                    "{ATTR}: @{} selects on argument {}, which is not a !hal.buffer_view",
                    body.function, m.arg
                ));
            }
        }
    }

    let first = &set.bodies[0].function;
    let attributes = async_attributes(api, bodies[0], first)?;
    let dispatcher = set.dispatcher_source(&signature, &attributes);
    // The sync stub is IREE's own for the first body, pointed at the
    // dispatcher: whatever the ABI pass writes (fences, device, await), the
    // shape set's stub is the same.
    let stub_text = print_operation(api, stubs[0]);
    let callee = format!("@{first}$async(");
    let header = format!("@{first}(");
    if stub_text.matches(&callee).count() != 1 || stub_text.matches(&header).count() != 1 {
        return Err(format!(
            "@{first}'s sync stub is not the one-call form this expects:\n{stub_text}"
        ));
    }
    let stub_text = stub_text
        .replace(&callee, &format!("@{}$async(", set.entry))
        .replace(&header, &format!("@{}(", set.entry));

    // Parsed inside a scratch module that declares every body, because
    // parsing verifies, and `util.call` verifies its callee; then the two new
    // functions move into the real module and the scratch one is destroyed.
    let declarations: Vec<String> = set
        .bodies
        .iter()
        .map(|b| {
            format!(
                "  util.func private @{}$async({}) -> {}",
                b.function,
                signature.inputs.join(", "),
                results_text(&signature.results)
            )
        })
        .collect();
    let scratch_text = format!(
        "module {{\n{}\n{dispatcher}\n{stub_text}\n}}",
        declarations.join("\n")
    );
    let scratch = parse_operation(api, module, &scratch_text, "dispatcher")?;
    let mut new_ops = Vec::new();
    unsafe {
        let mut op = (api.mlirBlockGetFirstOperation)(module_block(api, scratch));
        while !op.is_null() {
            let next = (api.mlirOperationGetNextInBlock)(op);
            let sym = attr(api, op, "sym_name").and_then(|a| string_of(api, a));
            if sym.as_deref() == Some(set.entry.as_str())
                || sym.as_deref() == Some(format!("{}$async", set.entry).as_str())
            {
                (api.mlirOperationRemoveFromParent)(op);
                new_ops.push(op);
            }
            op = next;
        }
        (api.mlirOperationDestroy)(scratch);
    }
    if new_ops.len() != 2 {
        return Err(format!(
            "the parsed shape-set dispatcher holds {} entry functions, not 2",
            new_ops.len()
        ));
    }
    unsafe {
        let context = (api.mlirOperationGetContext)(module);
        let private = (api.mlirStringAttrGet)(context, MlirStringRef::new("private"));
        for op in stubs {
            (api.mlirOperationRemoveFromParent)(op);
            (api.mlirOperationDestroy)(op);
        }
        for op in &bodies {
            (api.mlirOperationSetAttributeByName)(
                *op,
                MlirStringRef::new("sym_visibility"),
                private,
            );
        }
        let block = module_block(api, module);
        for op in new_ops {
            (api.mlirBlockAppendOwnedOperation)(block, op);
        }
        (api.mlirOperationRemoveAttributeByName)(module, MlirStringRef::new(ATTR));
    }
    let dims = set
        .bodies
        .iter()
        .flat_map(|b| b.matches.iter().map(|m| (m.arg, m.dim)))
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Ok(Installed {
        bodies: set.bodies.len(),
        dims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pin(arg: usize, dim: usize, v: i64) -> DimMatch {
        DimMatch {
            arg,
            dim,
            lo: v,
            hi: Some(v),
        }
    }

    fn resnet_pair() -> ShapeSet {
        ShapeSet {
            entry: "main_graph".into(),
            bodies: vec![
                Body {
                    function: "main_graph$224x224".into(),
                    shape: "height=224 width=224".into(),
                    matches: vec![pin(0, 2, 224), pin(0, 3, 224)],
                },
                Body {
                    function: "main_graph$160x192".into(),
                    shape: "height=160 width=192".into(),
                    matches: vec![pin(0, 2, 160), pin(0, 3, 192)],
                },
            ],
        }
    }

    fn coarse_fences() -> Signature {
        parse_function_type("(!hal.buffer_view, !hal.fence, !hal.fence) -> !hal.buffer_view")
            .unwrap()
    }

    #[test]
    fn function_types_split_at_the_top_level_only() {
        let sig = coarse_fences();
        assert_eq!(sig.inputs, ["!hal.buffer_view", "!hal.fence", "!hal.fence"]);
        assert_eq!(sig.results, ["!hal.buffer_view"]);
        let sig = parse_function_type(
            "(tensor<2x?xf32>, !hal.fence) -> (!hal.buffer_view, !hal.buffer_view)",
        )
        .unwrap();
        assert_eq!(sig.inputs, ["tensor<2x?xf32>", "!hal.fence"]);
        assert_eq!(sig.results.len(), 2);
        assert!(parse_function_type("i32 -> i32").is_err());
    }

    #[test]
    fn the_dispatcher_tests_each_body_in_order_and_fails_on_a_miss() {
        let text = resnet_pair().dispatcher_source(&coarse_fences(), "iree.abi.stub");
        // Each selecting extent is read once.
        assert_eq!(
            text.matches("hal.buffer_view.dim<%arg0 : !hal.buffer_view>[2]")
                .count(),
            1
        );
        assert_eq!(
            text.matches("hal.buffer_view.dim<%arg0 : !hal.buffer_view>[3]")
                .count(),
            1
        );
        let first = text
            .find("@main_graph$224x224$async(%arg0, %arg1, %arg2)")
            .unwrap();
        let second = text
            .find("@main_graph$160x192$async(%arg0, %arg1, %arg2)")
            .unwrap();
        let miss = text.find("util.status.check_ok %miss_code").unwrap();
        assert!(first < second && second < miss, "{text}");
        assert!(text.contains("arith.constant 3 : i32"), "INVALID_ARGUMENT");
        assert!(text.contains("height=160 width=192 (@main_graph$160x192)"));
        assert!(text.starts_with(
            "util.func public @main_graph$async(%arg0: !hal.buffer_view, %arg1: !hal.fence, \
             %arg2: !hal.fence) -> !hal.buffer_view attributes {iree.abi.stub} {"
        ));
        assert!(text.contains("util.return %s0 : !hal.buffer_view"));
    }

    #[test]
    fn a_ranged_body_tests_both_ends_and_an_unbounded_one_only_the_floor() {
        let mut set = resnet_pair();
        set.bodies[1].matches = vec![
            DimMatch {
                arg: 0,
                dim: 2,
                lo: 128,
                hi: Some(256),
            },
            DimMatch {
                arg: 0,
                dim: 3,
                lo: 1,
                hi: None,
            },
        ];
        let text = set.dispatcher_source(&coarse_fences(), "iree.abi.stub");
        assert!(text.contains("%b1_0_ge = arith.cmpi uge, %dim_0_2, %b1_0_lo : index"));
        assert!(text.contains("%b1_0_le = arith.cmpi ule, %dim_0_2, %b1_0_hi : index"));
        assert!(text.contains("%b1_1_ge"));
        assert!(!text.contains("%b1_1_le"));
        assert_eq!(
            set.record(),
            "main_graph$224x224(0.2=224,0.3=224) main_graph$160x192(0.2=128:256,0.3=1:)"
        );
    }

    #[test]
    fn several_results_are_yielded_by_position() {
        let sig = parse_function_type(
            "(!hal.buffer_view, !hal.fence, !hal.fence) -> (!hal.buffer_view, !hal.buffer_view)",
        )
        .unwrap();
        let text = resnet_pair().dispatcher_source(&sig, "iree.abi.stub");
        assert!(text.contains("%r0:2 = util.call @main_graph$224x224$async"));
        assert!(text.contains("scf.yield %r0#0, %r0#1 : !hal.buffer_view, !hal.buffer_view"));
        assert!(text.contains("%miss_1 = util.null : !hal.buffer_view"));
        assert!(text.contains("util.return %s0#0, %s0#1 : !hal.buffer_view, !hal.buffer_view"));
    }

    #[test]
    fn validation_refuses_what_could_not_dispatch() {
        let mut set = resnet_pair();
        set.bodies.truncate(1);
        assert!(set.validate().unwrap_err().contains("at least two"));
        let mut set = resnet_pair();
        set.bodies[1].function = "main_graph$224x224".into();
        assert!(set.validate().unwrap_err().contains("listed twice"));
        let mut set = resnet_pair();
        set.bodies[0].function = "main_graph".into();
        assert!(
            set.validate()
                .unwrap_err()
                .contains("named like the entry point")
        );
        let mut set = resnet_pair();
        set.bodies[0].matches[0].hi = Some(100);
        assert!(set.validate().unwrap_err().contains("empty range"));
        assert!(resnet_pair().validate().is_ok());
    }

    #[test]
    fn a_range_listed_before_a_shape_inside_it_is_refused() {
        let range = |lo, hi| DimMatch {
            arg: 0,
            dim: 2,
            lo,
            hi,
        };
        let mut set = resnet_pair();
        set.bodies[0].matches = vec![
            range(128, Some(256)),
            DimMatch {
                dim: 3,
                ..range(128, Some(256))
            },
        ];
        let err = set.validate().unwrap_err();
        assert!(
            err.contains("@main_graph$160x192") && err.contains("can never be called"),
            "{err}"
        );
        // The other way round is the useful order: the static shape first,
        // the symbolic body for everything else in the range.
        set.bodies.swap(0, 1);
        assert!(set.validate().is_ok());
        // A range that misses one of the later shape's dims does not cover it.
        let mut set = resnet_pair();
        set.bodies[0].matches = vec![
            range(128, Some(256)),
            DimMatch {
                dim: 3,
                ..range(128, Some(160))
            },
        ];
        assert!(set.validate().is_ok());
    }

    #[test]
    fn the_miss_message_survives_quotes() {
        let mut set = resnet_pair();
        set.bodies[0].shape = "a\"b".into();
        let text = set.dispatcher_source(&coarse_fences(), "iree.abi.stub");
        assert!(text.contains("a\\\"b"));
    }
}
