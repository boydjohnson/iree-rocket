//! The selection-time decision record, read back out of the IR.
//!
//! `rocket-plan-candidates` (the compiler plugin) asks rocket-core what it
//! would do with every convolution and matmul in a function and writes one
//! dictionary per candidate into a `rocket.plan_decisions` array attribute
//! on the function. That attribute is the report sink COMPILER_ROADMAP.md
//! section 3 asks for: it is written where every candidate is still visible,
//! before the match/rewrite loop erases the ones it claims, and it survives
//! that erasure because it lives on the function rather than on the ops.
//!
//! This module reads it back. The attribute is captured at the end of the
//! **preprocessing** phase -- the phase the pass runs in -- rather than
//! wherever the caller happens to dump IR next. It does in fact survive to
//! `executable-targets` today, but that is a property of which passes IREE
//! currently runs on a `util.func`'s discardable attributes, and
//! `report.rs` already documents one attribute that did not survive. Taking
//! the record at the phase that produced it is what makes the report
//! reliable rather than lucky.
//!
//! The parser here is a scanner for the shape MLIR prints this one
//! attribute in, not a general attribute parser: an array of dictionaries
//! whose values are strings, `i64`s, and one location. It tracks nesting
//! and string literals, which is the whole of what it takes to not be
//! fooled by a `,` inside a `detail` string or a `]` inside a path.

use std::{collections::BTreeMap, fmt};

/// What the planner decided for one candidate, and why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decision {
    /// The function the candidate was found in.
    pub function: String,
    /// `dense_conv2d`, `depthwise_conv2d` or `matmul`.
    pub kind: String,
    /// `nhwc` / `nchw` for convolutions, `row_major` for a matmul.
    pub layout: String,
    /// `226x226 Cin 3 Cout 32 k3x3 s2`, or `197x768 x 768x768`.
    pub shape: String,
    /// The rung the decision was reached on (`fp16`, `int8_requant`, ...),
    /// empty when the operand types never named one.
    pub precision: String,
    /// `direct`, `tiled`, `cpu` or `deferred`.
    pub decision: String,
    /// The planner or admission status name, or `form` / `dynamic` / `ok`.
    pub status: String,
    /// Which kind of limit the status is: see [`Decision::limit_explanation`].
    pub limit: String,
    /// The planner's own message, or the tile summary for an accepted plan.
    pub detail: String,
    /// Standalone hardware jobs an accepted plan runs; 0 when not planned.
    pub jobs: i64,
    /// Column tiles across the output row; 1 means no horizontal split.
    pub columns: i64,
    /// `path:line:col`, or `unknown`.
    pub location: String,
    /// `int8` when the model asked for this candidate at int8 (a QDQ graph,
    /// or `--quantize-ranges`), else empty; set by `precision::mark_requested`.
    pub requested: String,
}

impl Decision {
    /// Whether the compiler expects this candidate on the NPU: planned
    /// (`direct`, `tiled`), or admitted with symbolic extents for the runtime
    /// to plan at dispatch (`deferred`). rocket-plan-candidates records a
    /// symbolic candidate no matcher will claim -- a symbolic batch or
    /// channel count, an out-of-envelope class -- as `cpu`, so a deferred one
    /// is owed a Rocket dispatch site just as a planned one is.
    pub fn accepted(&self) -> bool {
        self.decision == "direct" || self.decision == "tiled" || self.decision == "deferred"
    }

    /// The one sentence that turns a status into something a reader can act
    /// on. Only the hardware class is permanent; the rest are ours to move.
    pub fn limit_explanation(&self) -> &'static str {
        match self.limit.as_str() {
            "none" => "",
            "shape" => "the operation is malformed on its own terms",
            "semantics" => "the Rocket lowering does not express this operation",
            "hardware" => "a fixed hardware bound; no plan under the current policy",
            "validation" => "validation policy: register-representable, not measured",
            "cost" => "cost policy: offloading this was measured to be slower",
            "placement" => "placed off the NPU by a --place rule",
            _ => "the planner failed internally; this is a bug report",
        }
    }
}

impl DecisionRecord {
    /// Marks every candidate whose node a `--place` rule put off the NPU, so
    /// the audit reports it as placed rather than as declined by a matcher.
    /// `placed` maps node name -> the rule that placed it, for those nodes.
    pub fn mark_placed(&mut self, placed: &std::collections::HashMap<String, String>) {
        for decision in self.decisions.iter_mut().chain(self.uncovered.iter_mut()) {
            if let Some(rule) = placed.get(&decision.location) {
                decision.decision = "cpu".to_string();
                decision.status = "placed".to_string();
                decision.limit = "placement".to_string();
                decision.detail = format!("placed by `{rule}`");
                decision.jobs = 0;
                decision.columns = 0;
            }
        }
    }
}

/// Every candidate decision recorded during a compile, in walk order.
#[derive(Clone, Debug, Default)]
pub struct DecisionRecord {
    pub decisions: Vec<Decision>,
    /// Contraction-shaped ops that were *not* candidates
    /// (`rocket.plan_uncovered`): a convolution of a rank or form no matcher
    /// reads, a `batch_matmul`, a contraction written as a `linalg.generic`.
    /// Each is a [`Decision`] with `decision = "cpu"`, `status =
    /// "no_matcher"`, an empty layout and precision, and the operand shapes
    /// as its `shape`. Kept apart from `decisions` so the candidate counts
    /// mean what they always have; ISSUES.md P12 is why it exists at all.
    pub uncovered: Vec<Decision>,
}

impl DecisionRecord {
    /// Reads every `rocket.plan_decisions` attribute in `ir_text`.
    pub fn scan(ir_text: &str) -> Self {
        let aliases = location_aliases(ir_text);
        DecisionRecord {
            decisions: scan_attr(ir_text, DECISIONS_ATTR, &aliases),
            uncovered: scan_attr(ir_text, UNCOVERED_ATTR, &aliases),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
    }

    pub fn accepted(&self) -> usize {
        self.decisions.iter().filter(|d| d.accepted()).count()
    }

    pub fn count_of(&self, decision: &str) -> usize {
        self.decisions
            .iter()
            .filter(|d| d.decision == decision)
            .count()
    }

    /// Standalone hardware jobs across the accepted candidates. Deliberately
    /// not a dispatch-site count: one dispatch already runs several jobs.
    /// A floor when any candidate is deferred: those are planned at dispatch
    /// and contribute nothing here.
    pub fn hardware_jobs(&self) -> i64 {
        self.decisions.iter().map(|d| d.jobs).sum()
    }

    /// The functions the candidates were recorded on, each once, in walk
    /// order. More than one for a shape set (`shapeset.rs`): its bodies are
    /// one ONNX file pinned at different shapes, so they share every
    /// location, and the function is what tells their candidates apart.
    pub fn functions(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for decision in &self.decisions {
            if !out.contains(&decision.function.as_str()) {
                out.push(decision.function.as_str());
            }
        }
        out
    }

    /// Counts over the candidates of one function.
    pub fn of_function(&self, function: &str) -> DecisionRecord {
        let own = |list: &[Decision]| {
            list.iter()
                .filter(|d| d.function == function)
                .cloned()
                .collect()
        };
        DecisionRecord {
            decisions: own(&self.decisions),
            uncovered: own(&self.uncovered),
        }
    }

    /// The uncovered contractions no `--place` rule put on the CPU: work the
    /// NPU was never offered.
    pub fn unplaced_uncovered(&self) -> impl Iterator<Item = &Decision> {
        self.uncovered.iter().filter(|d| d.limit != "placement")
    }

    /// The candidates the compiler does not expect on the NPU, which is what
    /// a placement question is usually about.
    pub fn not_accepted(&self) -> impl Iterator<Item = &Decision> {
        self.decisions.iter().filter(|d| !d.accepted())
    }
}

const DECISIONS_ATTR: &str = "rocket.plan_decisions = ";
const UNCOVERED_ATTR: &str = "rocket.plan_uncovered = ";

/// Every entry of every `attr` array in `ir_text`, tagged with the function
/// whose header carries it.
fn scan_attr(ir_text: &str, attr: &str, aliases: &BTreeMap<String, String>) -> Vec<Decision> {
    let mut out = Vec::new();
    for line in ir_text.lines() {
        let Some(marker) = line.find(attr) else {
            continue;
        };
        // The first `@` on the header line is the function's own symbol.
        let function = symbol_name(&line[..marker]).unwrap_or_default();
        let Some(array) = balanced(&line[marker + attr.len()..], '[', ']') else {
            continue;
        };
        for entry in top_level_groups(array, '{', '}') {
            out.push(parse_decision(&function, entry, aliases));
        }
    }
    out
}

/// Collects `#loc12 = loc("f.mlir":3:4)` alias definitions, unformatted:
/// alias name -> the text after ` = `. MLIR prints a location inline the
/// first time and as an alias when it is reused, and an alias can refer to
/// others (`#loc9 = loc(callsite(#loc3 at #loc8))`), so
/// [`describe_location`] resolves them as it reads.
pub(crate) fn location_aliases(ir_text: &str) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    for line in ir_text.lines() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix('#') else {
            continue;
        };
        let Some((name, body)) = rest.split_once(" = ") else {
            continue;
        };
        if !name.starts_with("loc") || !body.starts_with("loc(") {
            continue;
        }
        aliases.insert(format!("#{name}"), body.trim_end().to_string());
    }
    aliases
}

fn parse_decision(function: &str, entry: &str, aliases: &BTreeMap<String, String>) -> Decision {
    let mut decision = Decision {
        function: function.to_string(),
        ..Decision::default()
    };
    for field in top_level_split(entry, ',') {
        let Some((key, value)) = field.split_once(" = ") else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        match key {
            "kind" => decision.kind = unquote(value),
            "layout" => decision.layout = unquote(value),
            "shape" => decision.shape = unquote(value),
            "precision" => decision.precision = unquote(value),
            "decision" => decision.decision = unquote(value),
            "status" => decision.status = unquote(value),
            "limit" => decision.limit = unquote(value),
            "detail" => decision.detail = unquote(value),
            "jobs" => decision.jobs = leading_integer(value),
            "columns" => decision.columns = leading_integer(value),
            "loc" => decision.location = describe_location(value, aliases),
            _ => {}
        }
    }
    decision
}

/// The one location a reader wants, from MLIR's printed location syntax:
/// the first ONNX node name in it, else the first file position, else
/// `unknown`.
///
/// - `loc("/features/features.0/Conv")`, with or without a child location
///   (`"name"(#loc2)`): the name. That is what `tools/import_onnx.py` gives
///   every op.
/// - `loc("model.mlir":42:7)`: `model.mlir:42:7`.
/// - `loc(callsite(CALLEE at CALLER))`: the caller first. A dispatch the
///   transform spec builds is inlined from a template, so its callee is the
///   template's line in the spec and its caller is the matched op -- the node.
/// - `loc(fused[A, B])`, with or without `<metadata>`: each member in order.
/// - `#locN`: resolved through `aliases` (nested aliases too).
pub(crate) fn describe_location(text: &str, aliases: &BTreeMap<String, String>) -> String {
    let mut names = Vec::new();
    let mut positions = Vec::new();
    read_location(text.trim(), aliases, &mut names, &mut positions, 0);
    names
        .into_iter()
        .next()
        .or_else(|| positions.into_iter().next())
        .unwrap_or_else(|| "unknown".to_string())
}

fn read_location(
    text: &str,
    aliases: &BTreeMap<String, String>,
    names: &mut Vec<String>,
    positions: &mut Vec<String>,
    depth: usize,
) {
    // Aliases can chain; a cycle is malformed, and this stops on it.
    if depth > 64 {
        return;
    }
    let text = text.trim();
    if let Some(inner) = text.strip_prefix("loc(").and_then(|t| t.strip_suffix(')')) {
        return read_location(inner, aliases, names, positions, depth + 1);
    }
    if let Some(rest) = text.strip_prefix('#') {
        let end = rest
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        if let Some(body) = aliases.get(&text[..end + 1]) {
            read_location(body, aliases, names, positions, depth + 1);
        }
        return;
    }
    if let Some(inner) = text
        .strip_prefix("callsite(")
        .and_then(|t| t.strip_suffix(')'))
    {
        if let Some((callee, caller)) = split_top_level_at(inner) {
            read_location(caller, aliases, names, positions, depth + 1);
            read_location(callee, aliases, names, positions, depth + 1);
        }
        return;
    }
    if let Some(rest) = text.strip_prefix("fused") {
        let rest = rest.trim_start();
        let rest = if rest.starts_with('<') {
            match balanced(rest, '<', '>') {
                Some(meta) => rest[meta.len() + 2..].trim_start(),
                None => return,
            }
        } else {
            rest
        };
        if let Some(members) = balanced(rest, '[', ']') {
            for member in top_level_split(members, ',') {
                read_location(member, aliases, names, positions, depth + 1);
            }
        }
        return;
    }
    if let Some(quoted) = text.strip_prefix('"') {
        let Some(close) = closing_quote(quoted) else {
            return;
        };
        let string = quoted[..close].replace("\\\"", "\"");
        let after = quoted[close + 1..].trim_start();
        if let Some(numbers) = after.strip_prefix(':') {
            let digits: String = numbers
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == ':')
                .collect();
            positions.push(if digits.is_empty() {
                string
            } else {
                format!("{string}:{digits}")
            });
        } else {
            if !string.is_empty() && !names.contains(&string) {
                names.push(string);
            }
            if let Some(child) = after.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
                read_location(child, aliases, names, positions, depth + 1);
            }
        }
    }
}

/// The index of the `"` closing a string whose opening quote was already
/// consumed, honouring `\"`.
fn closing_quote(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some(i),
            _ => i += 1,
        }
    }
    None
}

/// Splits `CALLEE at CALLER` at the ` at ` outside any quotes or brackets.
fn split_top_level_at(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let (mut depth, mut in_string, mut i) = (0i32, false, 0usize);
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\\' {
                i += 1;
            } else if c == b'"' {
                in_string = false;
            }
        } else {
            match c {
                b'"' => in_string = true,
                b'(' | b'[' | b'<' | b'{' => depth += 1,
                b')' | b']' | b'>' | b'}' => depth -= 1,
                b' ' if depth == 0 && text[i..].starts_with(" at ") => {
                    return Some((&text[..i], &text[i + 4..]));
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// The first `@name` or `@"name"` in `text`, without the `@` or quotes.
///
/// The quoted spelling is not a corner case: IREE names a dispatch
/// executable after its source function, and an ONNX import's entry point is
/// commonly `torch-jit-export$async`, whose `-` forces MLIR to quote the
/// symbol.
pub(crate) fn symbol_name(text: &str) -> Option<String> {
    let start = text.find('@')? + 1;
    let rest = &text[start..];
    if let Some(quoted) = rest.strip_prefix('"') {
        let end = quoted.find('"')?;
        return Some(quoted[..end].to_string());
    }
    let end = rest
        .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$' || c == '.'))
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

pub(crate) fn unquote(value: &str) -> String {
    let Some(rest) = value.strip_prefix('"') else {
        return value.to_string();
    };
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => break,
            },
            other => out.push(other),
        }
    }
    out
}

/// `6 : i64` -> 6.
pub(crate) fn leading_integer(value: &str) -> i64 {
    let digits: String = value
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().unwrap_or(0)
}

/// The text between `open` and its matching `close`, given `text` starts at
/// or before the `open`. Skips string literals so a bracket inside one does
/// not count.
pub(crate) fn balanced(text: &str, open: char, close: char) -> Option<&str> {
    let start = text.find(open)?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in text[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            c if c == open => depth += 1,
            c if c == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start + open.len_utf8()..start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Every `open`..`close` group at the top nesting level of `text`.
pub(crate) fn top_level_groups(text: &str, open: char, close: char) -> Vec<&str> {
    let mut groups = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        let Some(offset) = text[cursor..].find(open) else {
            break;
        };
        let start = cursor + offset;
        let Some(group) = balanced(&text[start..], open, close) else {
            break;
        };
        // `group` excludes both delimiters; resume past the closing one.
        cursor = start + open.len_utf8() + group.len() + close.len_utf8();
        groups.push(group);
    }
    groups
}

/// Splits `text` on `separator`, ignoring separators inside brackets,
/// parentheses, braces or string literals.
pub(crate) fn top_level_split(text: &str, separator: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut start = 0usize;
    for (i, c) in text.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            c if c == separator && depth == 0 => {
                parts.push(&text[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&text[start..]);
    parts
}

impl fmt::Display for Decision {
    /// The one-candidate form COMPILER_ROADMAP.md section 3 spells out:
    /// where it came from, where it went, and the decisive reason.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let precision = if self.precision.is_empty() {
            String::new()
        } else {
            format!(" [{}]", self.precision)
        };
        match self.decision.as_str() {
            "direct" => writeln!(
                f,
                "  {} at {} -> Rocket, direct{precision}",
                self.kind, self.location
            )?,
            "tiled" => writeln!(
                f,
                "  {} at {} -> Rocket, tiled into {} hardware job(s), {} column tile(s){precision}",
                self.kind, self.location, self.jobs, self.columns
            )?,
            "deferred" => writeln!(
                f,
                "  {} at {} -> deferred to runtime planning{precision}",
                self.kind, self.location
            )?,
            _ => writeln!(
                f,
                "  {} at {} -> CPU [{}]{precision}",
                self.kind, self.location, self.status
            )?,
        }
        if self.layout.is_empty() {
            writeln!(f, "      {}", self.shape)?;
        } else {
            writeln!(f, "      {} {}", self.layout, self.shape)?;
        }
        if crate::precision::is_downgrade(self) {
            writeln!(
                f,
                "      int8 requested by the model; this runs at {}",
                if self.precision.is_empty() {
                    "an unrecorded precision"
                } else {
                    &self.precision
                }
            )?;
        }
        let explanation = self.limit_explanation();
        if !explanation.is_empty() {
            writeln!(f, "      {explanation}")?;
        }
        if !self.detail.is_empty() {
            writeln!(f, "      {}", self.detail)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One line, exactly as the plugin's attribute prints on a `util.func`
    /// whose ONNX-imported name has to be quoted.
    const IR: &str = r#"
#loc3 = loc("mnv2.mlir":166:11)
  util.func public @"torch-jit-export$async"(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub, rocket.plan_decisions = [{columns = 1 : i64, decision = "tiled", detail = "cbuf 11/1, tiles 6, columns 1", jobs = 6 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "none", loc = loc("mnv2.mlir":134:10), precision = "fp16", shape = "226x226 Cin 3 Cout 32 k3x3 s2", status = "ok"}, {columns = 0 : i64, decision = "cpu", detail = "input channels must be 1..=512, not 960", jobs = 0 : i64, kind = "depthwise_conv2d", layout = "nchw", limit = "validation", loc = #loc3, precision = "fp16", shape = "9x9 Cin 960 Cout 960 k3x3 s1", status = "unvalidated_configuration"}]} {
    util.return %arg0 : !hal.buffer_view
  }
"#;

    #[test]
    fn every_field_of_every_candidate_is_read() {
        let record = DecisionRecord::scan(IR);
        assert_eq!(record.decisions.len(), 2);
        let first = &record.decisions[0];
        assert_eq!(first.function, "torch-jit-export$async");
        assert_eq!(first.kind, "dense_conv2d");
        assert_eq!(first.layout, "nhwc");
        assert_eq!(first.shape, "226x226 Cin 3 Cout 32 k3x3 s2");
        assert_eq!(first.precision, "fp16");
        assert_eq!(first.decision, "tiled");
        assert_eq!(first.status, "ok");
        assert_eq!(first.limit, "none");
        assert_eq!(first.detail, "cbuf 11/1, tiles 6, columns 1");
        assert_eq!(first.jobs, 6);
        assert_eq!(first.columns, 1);
        assert_eq!(first.location, "mnv2.mlir:134:10");
        assert!(first.accepted());
    }

    /// The contractions that were not candidates are read from their own
    /// array on the same header, and kept out of the candidate counts
    /// (ISSUES.md P12).
    #[test]
    fn uncovered_contractions_are_read_apart_from_the_candidates() {
        let ir = r#"
#loc9 = loc("/inner/layers.0/self_attn/MatMul")
  util.func public @main_graph$async(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {rocket.plan_decisions = [{columns = 12 : i64, decision = "tiled", detail = "cbuf 3/9, tiles 12, columns 12", jobs = 12 : i64, kind = "matmul", layout = "row_major", limit = "none", loc = loc("/inner/layers.0/self_attn/k_proj/MatMul"), precision = "fp16", shape = "1500x384 x 384x384", status = "ok"}], rocket.plan_uncovered = [{decision = "cpu", detail = "no matcher reads linalg.conv_1d_nwc_wcf; the convolution path takes 2-D NHWC and NCHW convolutions", kind = "conv_1d_nwc_wcf", limit = "semantics", loc = loc("/inner/conv1/Conv"), shape = "1x3002x80 x 3x80x384 -> 1x3000x384", status = "no_matcher"}, {decision = "cpu", detail = "no matcher reads linalg.batch_matmul", kind = "batch_matmul", limit = "semantics", loc = #loc9, shape = "6x1500x64 x 6x64x1500 -> 6x1500x1500", status = "no_matcher"}]} {
    util.return %arg0 : !hal.buffer_view
  }
"#;
        let record = DecisionRecord::scan(ir);
        assert_eq!(record.decisions.len(), 1);
        assert_eq!(record.accepted(), 1);
        assert_eq!(record.uncovered.len(), 2);
        let conv = &record.uncovered[0];
        assert_eq!(conv.function, "main_graph$async");
        assert_eq!(conv.kind, "conv_1d_nwc_wcf");
        assert_eq!(conv.shape, "1x3002x80 x 3x80x384 -> 1x3000x384");
        assert_eq!(conv.status, "no_matcher");
        assert_eq!(conv.limit, "semantics");
        assert_eq!(conv.location, "/inner/conv1/Conv");
        assert!(!conv.accepted());
        assert_eq!(
            record.uncovered[1].location,
            "/inner/layers.0/self_attn/MatMul"
        );
        assert_eq!(record.of_function("main_graph$async").uncovered.len(), 2);
        assert_eq!(record.of_function("other").uncovered.len(), 0);
    }

    /// The `detail` string carries commas and the shape summary carries
    /// `x`; splitting the dictionary naively on `,` would tear both apart.
    #[test]
    fn a_comma_inside_a_detail_string_does_not_end_the_field() {
        let record = DecisionRecord::scan(IR);
        assert_eq!(
            record.decisions[1].detail,
            "input channels must be 1..=512, not 960"
        );
        assert_eq!(record.decisions[1].shape, "9x9 Cin 960 Cout 960 k3x3 s1");
    }

    /// A location MLIR chose to print as an alias must still name a file.
    #[test]
    fn an_aliased_location_is_resolved() {
        let record = DecisionRecord::scan(IR);
        assert_eq!(record.decisions[1].location, "mnv2.mlir:166:11");
    }

    /// A name-preserving import (`tools/import_onnx.py`) gives each op its
    /// ONNX node's name; the audit has to print that, inline or aliased, and
    /// whether or not the name carries a child location.
    #[test]
    fn an_onnx_node_name_is_the_location() {
        let ir = r#"
#loc7 = loc("/features/features.1/conv/conv.0/conv.0.0/Conv"(#loc2))
  util.func public @main_graph(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {rocket.plan_decisions = [{columns = 1 : i64, decision = "direct", detail = "cbuf 2/10", jobs = 1 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "none", loc = loc("/features/features.0/features.0.0/Conv"), precision = "fp16", shape = "226x226 Cin 3 Cout 32 k3x3 s2", status = "ok"}, {columns = 1 : i64, decision = "direct", detail = "cbuf 2/10", jobs = 1 : i64, kind = "depthwise_conv2d", layout = "nhwc", limit = "none", loc = #loc7, precision = "fp16", shape = "114x114 Cin 32 Cout 32 k3x3 s1", status = "ok"}]} {
    util.return %arg0 : !hal.buffer_view
  }
"#;
        let record = DecisionRecord::scan(ir);
        assert_eq!(
            record.decisions[0].location,
            "/features/features.0/features.0.0/Conv"
        );
        assert_eq!(
            record.decisions[1].location,
            "/features/features.1/conv/conv.0/conv.0.0/Conv"
        );
    }

    fn describe(text: &str, aliases: &[(&str, &str)]) -> String {
        let aliases = aliases
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        describe_location(text, &aliases)
    }

    /// The shape of a dispatch the transform spec builds: inlined from a
    /// template, so a call site whose callee is the spec's line and whose
    /// caller is the matched op's node name, each behind an alias.
    #[test]
    fn a_call_site_names_its_caller_not_the_template() {
        let aliases = [
            (
                "#loc3",
                r#"loc("/tmp/rocket_conv2d_transform_spec.mlir":6236:18)"#,
            ),
            (
                "#loc7",
                r#"loc("/features/features.3/conv/conv.0/conv.0.0/Conv_quant")"#,
            ),
            ("#loc8", "loc(callsite(#loc3 at #loc7))"),
        ];
        assert_eq!(
            describe("#loc8", &aliases),
            "/features/features.3/conv/conv.0/conv.0.0/Conv_quant"
        );
        assert_eq!(
            describe("loc(callsite(#loc3 at #loc7))", &aliases),
            "/features/features.3/conv/conv.0/conv.0.0/Conv_quant"
        );
        // Inline, no aliases.
        assert_eq!(
            describe(r#"loc(callsite("spec.mlir":1:2 at "/proj/Conv"))"#, &[]),
            "/proj/Conv"
        );
        // A caller with no name falls back to the first file position.
        assert_eq!(
            describe(r#"loc(callsite("spec.mlir":1:2 at "m.mlir":9:4))"#, &[]),
            "m.mlir:9:4"
        );
    }

    #[test]
    fn names_fused_locations_and_positions_read_as_before() {
        assert_eq!(describe(r#"loc("m.mlir":42:7)"#, &[]), "m.mlir:42:7");
        assert_eq!(
            describe(r#"loc("/a/Conv"(#loc2))"#, &[("#loc2", "loc(unknown)")]),
            "/a/Conv"
        );
        assert_eq!(
            describe(r#"loc(fused["m.mlir":1:1, "/a/Relu"])"#, &[]),
            "/a/Relu",
            "a name anywhere in a fused location beats a position"
        );
        assert_eq!(
            describe(
                r#"loc(fused<"meta">[#loc4, "/b/Add"])"#,
                &[("#loc4", r#"loc("/a/Conv")"#)]
            ),
            "/a/Conv"
        );
        assert_eq!(describe("loc(unknown)", &[]), "unknown");
        assert_eq!(describe("#loc404", &[]), "unknown");
        assert_eq!(describe(r#"loc("odd \"name\"")"#, &[]), r#"odd "name""#);
    }

    #[test]
    fn a_cycle_of_aliases_ends() {
        assert_eq!(
            describe("#loc1", &[("#loc1", "loc(#loc2)"), ("#loc2", "loc(#loc1)")]),
            "unknown"
        );
    }

    #[test]
    fn the_counts_separate_candidates_from_hardware_jobs() {
        let record = DecisionRecord::scan(IR);
        assert_eq!(record.decisions.len(), 2);
        assert_eq!(record.accepted(), 1);
        assert_eq!(record.count_of("cpu"), 1);
        // Six jobs from one accepted candidate: one dispatch, six jobs.
        assert_eq!(record.hardware_jobs(), 6);
        assert_eq!(record.not_accepted().count(), 1);
    }

    #[test]
    fn a_refusal_prints_its_class_and_the_planners_own_message() {
        let text = record_text(&DecisionRecord::scan(IR).decisions[1]);
        assert!(
            text.contains("depthwise_conv2d at mnv2.mlir:166:11 -> CPU"),
            "{text}"
        );
        assert!(text.contains("[unvalidated_configuration]"), "{text}");
        assert!(
            text.contains("validation policy: register-representable, not measured"),
            "{text}"
        );
        assert!(
            text.contains("input channels must be 1..=512, not 960"),
            "{text}"
        );
    }

    #[test]
    fn a_module_with_no_candidates_reads_as_empty() {
        assert!(DecisionRecord::scan("util.func public @f() { util.return }").is_empty());
    }

    fn record_text(decision: &Decision) -> String {
        decision.to_string()
    }
}
