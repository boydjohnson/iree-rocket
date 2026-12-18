//! Selection-time decisions reconciled with final placement.
//!
//! COMPILER_ROADMAP.md section 3. Two records are taken from one compile,
//! at the two phases where each is true:
//!
//!   * the **decision record** (`decisions.rs`) at the end of preprocessing,
//!     where every convolution and matmul candidate is still an op and the
//!     shared planner has just been asked about it;
//!   * the **placement report** (`report.rs`) at `executable-targets`, where
//!     the dispatches those candidates actually became exist.
//!
//! Neither alone answers "why is this operation not on the NPU". The
//! decision record knows the planner's and the admission envelope's reasons
//! but not whether a matcher went on to claim the op; the placement report
//! knows what ran where but nothing about why. Reconciling them is what
//! separates the three cases a reader cares about: the planner refused, the
//! envelope has no evidence, or both said yes and a *matcher* still declined
//! -- which is a semantic or fusion gap in the transform spec, and the only
//! one of the three that this repository can close without new hardware
//! measurements.
//!
//! What the reconciliation deliberately does not do is claim a per-op
//! identity between the two records. A Rocket dispatch has no per-op name --
//! the transform spec splices a handful of fixed executables across every
//! matched shape -- and a CPU dispatch's name encodes its own loop ranges,
//! not the candidate's logical shape. So the join is by count and by op
//! *kind*, and every statement below is one those two support. The per-node
//! view is the node table (`nodes.rs`), which joins by the ONNX node names
//! the dispatches' locations carry instead.

use crate::layout::LayoutRecord;
use std::fmt;

use crate::{decisions::DecisionRecord, quantize::QuantizeRecord, report::PlacementReport};

/// How the two records line up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reconciliation {
    pub candidates: usize,
    pub accepted: usize,
    pub hardware_jobs: i64,
    pub rocket_dispatches: usize,
    pub cpu_dispatches: usize,
    pub contraction_cpu_dispatches: usize,
    /// Contraction-shaped ops that were never candidates (ISSUES.md P12):
    /// no matcher reads their op kind, so the planner was never asked.
    pub uncovered: usize,
}

impl Reconciliation {
    /// Accepted candidates with no Rocket dispatch site to account for them.
    /// A floor, not a total: it assumes every Rocket site belongs to a
    /// candidate, which over-counts sites only when a pooling or element-wise
    /// matcher also claimed something.
    pub fn unclaimed(&self) -> usize {
        self.accepted.saturating_sub(self.rocket_dispatches)
    }

    /// Rocket dispatch sites beyond the accepted convolutions and matmuls:
    /// the pooling and element-wise matchers, which the decision record does
    /// not cover.
    pub fn beyond_candidates(&self) -> usize {
        self.rocket_dispatches.saturating_sub(self.accepted)
    }
}

pub struct PlacementAudit {
    pub decisions: DecisionRecord,
    pub layout: LayoutRecord,
    pub placement: PlacementReport,
    /// The `"node_placement"` member `--place` adds, already rendered
    /// (`placement::Resolution::to_json`).
    pub node_placement_json: Option<String>,
    /// What `--quantize-ranges` quantized, one line per tap.
    pub quantize: QuantizeRecord,
    /// Every ONNX node and the dispatches that run it (`nodes.rs`); one
    /// table per shape-set body.
    pub nodes: Vec<crate::nodes::NodeTable>,
    /// The node table was drawn with each node's decisions and layout edges
    /// (`rocket audit` through its front end): the text keeps only totals,
    /// and the candidates, contractions and edges no node carries.
    pub merged: bool,
}

impl PlacementAudit {
    pub fn new(
        decisions: DecisionRecord,
        layout: LayoutRecord,
        placement: PlacementReport,
    ) -> Self {
        PlacementAudit {
            decisions,
            layout,
            placement,
            node_placement_json: None,
            nodes: Vec::new(),
            merged: false,
            quantize: QuantizeRecord::default(),
        }
    }

    /// `--strict-layout`: every edge between two Rocket dispatches must be
    /// packed. A dense one names the identity's failing condition, which is
    /// the padding decision COMPILER_ROADMAP.md 6.2 leaves open.
    pub fn strict_layout_failure(&self) -> Option<String> {
        if self.layout.is_empty() {
            return Some(
                "--strict-layout: no rocket.layout_decisions record was found, so no edge \
                 could be checked. Either the module holds no Rocket dispatch, or \
                 rocket-assign-layout did not run."
                    .to_string(),
            );
        }
        // A shape set's bodies share every location, so name the body.
        let several = self.layout.functions().len() > 1;
        let dense: Vec<String> = self
            .layout
            .dense_npu_edges()
            .map(|edge| {
                let line = format!("{edge}").trim_end().to_string();
                if several {
                    format!("{line} in @{}", edge.function)
                } else {
                    line
                }
            })
            .collect();
        if dense.is_empty() {
            return None;
        }
        Some(format!(
            "--strict-layout: {} NPU -> NPU edge(s) left dense:\n{}",
            dense.len(),
            dense.join("\n")
        ))
    }

    pub fn reconciliation(&self) -> Reconciliation {
        Reconciliation {
            candidates: self.decisions.decisions.len(),
            accepted: self.decisions.accepted(),
            hardware_jobs: self.decisions.hardware_jobs(),
            rocket_dispatches: self.placement.rocket_dispatches(),
            cpu_dispatches: self.placement.cpu_dispatches(),
            contraction_cpu_dispatches: self.placement.contraction_cpu_dispatches(),
            uncovered: self.decisions.uncovered.len(),
        }
    }

    /// The strict-offload verdict: `None` when every convolution and matmul
    /// candidate reached the NPU, otherwise the reason it did not.
    ///
    /// Documented scope. This fails on (a) any candidate the planner, the
    /// admission envelope or the op's own form ruled out, (b) any
    /// contraction-shaped op that was never a candidate at all (a Conv1d no
    /// rewrite lowered, a `batch_matmul`), (c) any accepted candidate with no
    /// Rocket dispatch site to account for it, and (d) any CPU dispatch whose
    /// export name says it is running a convolution or a matmul. It cannot see an operation IREE fused into a larger
    /// element-wise dispatch, which leaves no named evidence anywhere in the
    /// module -- so a pass here means "nothing left that this compile can
    /// observe on the CPU", not a proof.
    ///
    /// An empty decision record is itself a failure: with nothing to check
    /// against, a silent pass would be the worst possible answer.
    /// `--strict-precision`: every candidate the model asked for at int8 must
    /// be planned at an int8 rung.
    pub fn strict_precision_failure(&self) -> Option<String> {
        crate::precision::strict_failure(&self.decisions)
    }

    pub fn strict_offload_failure(&self) -> Option<String> {
        if self.decisions.is_empty() && self.decisions.uncovered.is_empty() {
            return Some(
                "--strict-offload: no rocket.plan_decisions record was found, so no candidate \
                 could be checked. Either the module holds no convolution or matmul, or \
                 rocket-plan-candidates did not run."
                    .to_string(),
            );
        }
        let mut problems = Vec::new();
        let per_function = self.decisions.functions().len() > 1;
        for decision in self
            .decisions
            .not_accepted()
            .filter(|d| d.limit != "placement")
        {
            problems.push(format!(
                "  {} at {}{} -> {} [{}]: {}",
                decision.kind,
                decision.location,
                if per_function {
                    format!(" in @{}", decision.function)
                } else {
                    String::new()
                },
                decision.decision,
                decision.status,
                decision.detail
            ));
        }
        for uncovered in self.decisions.unplaced_uncovered() {
            problems.push(format!(
                "  {} at {}{} -> CPU [{}], not a candidate: {}",
                uncovered.kind,
                uncovered.location,
                if per_function {
                    format!(" in @{}", uncovered.function)
                } else {
                    String::new()
                },
                uncovered.status,
                uncovered.detail
            ));
        }
        let reconciliation = self.reconciliation();
        if reconciliation.unclaimed() > 0 {
            problems.push(format!(
                "  {} accepted candidate(s) reached no Rocket dispatch site; no matcher in the \
                 transform spec claimed them",
                reconciliation.unclaimed()
            ));
        }
        for executable in self.placement.contraction_cpu_executables() {
            problems.push(format!(
                "  {} ({} CPU dispatch site(s)) is running {}",
                executable.name,
                executable.dispatches,
                executable.kinds().join(", ")
            ));
        }
        if problems.is_empty() {
            return None;
        }
        // Findings, not candidates: a candidate that was refused and the CPU
        // dispatch that ended up running it are two lines about one
        // operation, and calling that "two candidates" would be wrong.
        Some(format!(
            "--strict-offload: offload is incomplete, {} finding(s):\n{}",
            problems.len(),
            problems.join("\n")
        ))
    }

    /// The machine-readable form. Hand-rolled rather than pulling in a
    /// serializer: the shapes are flat and the escaping is the whole of the
    /// work.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n  \"candidates\": [\n");
        for (i, decision) in self.decisions.decisions.iter().enumerate() {
            let comma = if i + 1 == self.decisions.decisions.len() {
                ""
            } else {
                ","
            };
            out.push_str(&format!(
                "    {{\"function\": {}, \"kind\": {}, \"layout\": {}, \"shape\": {}, \
                 \"precision\": {}, \"decision\": {}, \"status\": {}, \"limit\": {}, \
                 \"detail\": {}, \"hardware_jobs\": {}, \"columns\": {}, \"location\": {}, \
                 \"requested_precision\": {}}}{comma}\n",
                json_string(&decision.function),
                json_string(&decision.kind),
                json_string(&decision.layout),
                json_string(&decision.shape),
                json_string(&decision.precision),
                json_string(&decision.decision),
                json_string(&decision.status),
                json_string(&decision.limit),
                json_string(&decision.detail),
                decision.jobs,
                decision.columns,
                json_string(&decision.location),
                json_string(&decision.requested),
            ));
        }
        out.push_str("  ],\n  \"uncovered\": [\n");
        for (i, uncovered) in self.decisions.uncovered.iter().enumerate() {
            let comma = if i + 1 == self.decisions.uncovered.len() {
                ""
            } else {
                ","
            };
            out.push_str(&format!(
                "    {{\"function\": {}, \"kind\": {}, \"shape\": {}, \"decision\": {}, \
                 \"status\": {}, \"limit\": {}, \"detail\": {}, \"location\": {}}}{comma}\n",
                json_string(&uncovered.function),
                json_string(&uncovered.kind),
                json_string(&uncovered.shape),
                json_string(&uncovered.decision),
                json_string(&uncovered.status),
                json_string(&uncovered.limit),
                json_string(&uncovered.detail),
                json_string(&uncovered.location),
            ));
        }
        let r = self.reconciliation();
        out.push_str("  ],\n  \"summary\": {");
        out.push_str(&format!(
            "\"candidates\": {}, \"direct\": {}, \"tiled\": {}, \"cpu\": {}, \"deferred\": {}, \
             \"hardware_jobs\": {}, \"uncovered\": {}",
            r.candidates,
            self.decisions.count_of("direct"),
            self.decisions.count_of("tiled"),
            self.decisions.count_of("cpu"),
            self.decisions.count_of("deferred"),
            r.hardware_jobs,
            r.uncovered,
        ));
        out.push_str("},\n  \"placement\": {\n");
        out.push_str(&format!(
            "    \"rocket\": {{\"executables\": {}, \"dispatch_sites\": {}}},\n",
            self.placement.rocket_executables.len(),
            r.rocket_dispatches
        ));
        out.push_str(&format!(
            "    \"cpu\": {{\"executables\": {}, \"dispatch_sites\": {}, \
             \"contraction_dispatch_sites\": {}}}\n",
            self.placement.cpu_executables.len(),
            r.cpu_dispatches,
            r.contraction_cpu_dispatches
        ));
        out.push_str("  },\n  \"reconciliation\": {");
        out.push_str(&format!(
            "\"accepted\": {}, \"rocket_dispatch_sites\": {}, \"unclaimed\": {}, \
             \"rocket_dispatch_sites_beyond_candidates\": {}, \
             \"contraction_cpu_dispatch_sites\": {}",
            r.accepted,
            r.rocket_dispatches,
            r.unclaimed(),
            r.beyond_candidates(),
            r.contraction_cpu_dispatches,
        ));
        out.push_str("},\n  \"layout\": {");
        out.push_str(&format!(
            "\"npu_edges\": {}, \"packed_npu_edges\": {}, \"cube_only_sites\": {}, \"edges\": [\n",
            self.layout.npu_edges().count(),
            self.layout.packed_npu_edges(),
            self.layout.cube_only_sites(),
        ));
        for (i, edge) in self.layout.edges.iter().enumerate() {
            let comma = if i + 1 == self.layout.edges.len() {
                ""
            } else {
                ","
            };
            out.push_str(&format!(
                "    {{\"function\": {}, \"site\": {}, \"kind\": {}, \"binding\": {}, \
                 \"producer\": {}, \"verdict\": {}, \"reason\": {}, \"location\": {}}}{comma}\n",
                json_string(&edge.function),
                json_string(&edge.site),
                json_string(&edge.kind),
                edge.binding,
                json_string(&edge.producer),
                json_string(&edge.verdict),
                json_string(&edge.reason),
                json_string(&edge.location),
            ));
        }
        out.push_str("  ]}");
        if let Some(nodes) = &self.node_placement_json {
            out.push_str(",\n");
            out.push_str(nodes);
        }
        if !self.nodes.is_empty() {
            out.push_str(",\n");
            out.push_str(&crate::nodes::to_json(&self.nodes));
        }
        if !self.quantize.is_empty() {
            out.push_str(",\n");
            out.push_str(&self.quantize.to_json());
        }
        out.push_str("\n}\n");
        out
    }
}

pub(crate) fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl fmt::Display for PlacementAudit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = self.reconciliation();
        // What the node table already shows, when it was drawn with it.
        let shown = self.merged.then(|| crate::nodes::attributed(&self.nodes));
        let listed = |set: fn(&crate::nodes::Attributed) -> &std::collections::HashSet<usize>,
                      i: usize| {
            shown.as_ref().is_none_or(|a| !set(a).contains(&i))
        };
        let candidate = |i| listed(|a| &a.candidates, i);
        let uncovered_listed = |i| listed(|a| &a.uncovered, i);
        let edge_listed = |i| listed(|a| &a.edges, i);
        let in_table = if self.merged {
            "; each is on its node's row in the table above"
        } else {
            ""
        };
        if !self.quantize.is_empty() {
            write!(f, "{}", self.quantize)?;
        }
        if self.decisions.is_empty() {
            writeln!(
                f,
                "Placement decisions: none recorded (no convolution or matmul candidate, or \
                 rocket-plan-candidates did not run)."
            )?;
        } else {
            let functions = self.decisions.functions();
            if functions.len() > 1 {
                writeln!(
                    f,
                    "Placement decisions ({} candidate(s) at selection time, in {} functions: a \
                     shape set's bodies share every location, so each candidate is listed \
                     under its own{in_table}):",
                    r.candidates,
                    functions.len()
                )?;
                for function in functions {
                    let own = self.decisions.of_function(function);
                    writeln!(
                        f,
                        "  @{function}: {} candidate(s), {} direct, {} tiled, {} cpu, {} \
                         deferred; {} hardware job(s) planned",
                        own.decisions.len(),
                        own.count_of("direct"),
                        own.count_of("tiled"),
                        own.count_of("cpu"),
                        own.count_of("deferred"),
                        own.hardware_jobs(),
                    )?;
                    for (_, decision) in self
                        .decisions
                        .decisions
                        .iter()
                        .enumerate()
                        .filter(|(i, d)| d.function == *function && candidate(*i))
                    {
                        write!(f, "{decision}")?;
                    }
                }
            } else {
                writeln!(
                    f,
                    "Placement decisions ({} candidate(s) at selection time{in_table}):",
                    r.candidates
                )?;
                for (_, decision) in self
                    .decisions
                    .decisions
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| candidate(*i))
                {
                    write!(f, "{decision}")?;
                }
            }
            writeln!(
                f,
                "  {} direct, {} tiled, {} cpu, {} deferred; {} hardware job(s) planned",
                self.decisions.count_of("direct"),
                self.decisions.count_of("tiled"),
                self.decisions.count_of("cpu"),
                self.decisions.count_of("deferred"),
                r.hardware_jobs,
            )?;
            if let Some(summary) = crate::precision::summary(&self.decisions) {
                write!(f, "{summary}")?;
            }
        }
        if self.decisions.uncovered.is_empty() {
            if !self.decisions.is_empty() {
                writeln!(
                    f,
                    "Contraction-shaped ops that are not candidates: none (every convolution and \
                     matmul-shaped op above was offered to the planner)."
                )?;
            }
        } else {
            writeln!(
                f,
                "Contraction-shaped ops that are not candidates ({}): no matcher reads their op \
                 kind, so the planner was never asked and they run on the CPU{in_table}:",
                r.uncovered
            )?;
            let several = self.decisions.functions().len() > 1;
            for (_, uncovered) in self
                .decisions
                .uncovered
                .iter()
                .enumerate()
                .filter(|(i, _)| uncovered_listed(*i))
            {
                if several {
                    writeln!(f, "  @{}:", uncovered.function)?;
                }
                write!(f, "{uncovered}")?;
            }
        }
        writeln!(f)?;
        if self.merged {
            write!(f, "{}", self.placement.counts())?;
        } else {
            write!(f, "{}", self.placement)?;
        }
        writeln!(f)?;
        writeln!(f, "Reconciliation:")?;
        let deferred = self.decisions.count_of("deferred");
        if deferred > 0 {
            writeln!(
                f,
                "  {} accepted candidate(s) ({deferred} deferred to runtime planning) -> {} Rocket \
                 dispatch site(s) running at least {} hardware job(s)",
                r.accepted, r.rocket_dispatches, r.hardware_jobs
            )?;
        } else {
            writeln!(
                f,
                "  {} accepted candidate(s) -> {} Rocket dispatch site(s) running {} hardware job(s)",
                r.accepted, r.rocket_dispatches, r.hardware_jobs
            )?;
        }
        if r.unclaimed() > 0 {
            writeln!(
                f,
                "  at least {} accepted candidate(s) reached no Rocket dispatch: the planner and \
                 the admission envelope both said yes, so a matcher in the transform spec \
                 declined them",
                r.unclaimed()
            )?;
        }
        if r.beyond_candidates() > 0 {
            writeln!(
                f,
                "  {} Rocket dispatch site(s) beyond the convolution and matmul candidates: the \
                 pooling and element-wise matchers, which this record does not cover",
                r.beyond_candidates()
            )?;
        }
        writeln!(
            f,
            "  {} CPU dispatch site(s), {} of them convolution- or matmul-shaped",
            r.cpu_dispatches, r.contraction_cpu_dispatches
        )?;
        if r.uncovered > 0 {
            writeln!(
                f,
                "  {} contraction-shaped op(s) were never candidates (listed above); they are \
                 among the CPU sites, or fused into them",
                r.uncovered
            )?;
        }
        for executable in self.placement.contraction_cpu_executables() {
            writeln!(
                f,
                "    - {} ({} site(s)): {}",
                executable.name,
                executable.dispatches,
                executable.kinds().join(", ")
            )?;
        }
        writeln!(f)?;
        if self.layout.is_empty() {
            writeln!(
                f,
                "Layout: none recorded (no Rocket dispatch, or rocket-assign-layout did not run)."
            )?;
        } else {
            let summary = |layout: &LayoutRecord| {
                let npu = layout.npu_edges().count();
                let packed = layout.packed_npu_edges();
                format!(
                    "{npu} NPU -> NPU edge(s): {packed} packed, {} dense; {} dispatch(es) read \
                     only through their cube; {} edge(s) fed from the CPU or an argument",
                    npu - packed,
                    layout.cube_only_sites(),
                    layout.edges.len() - npu,
                )
            };
            let functions = self.layout.functions();
            if functions.len() > 1 {
                // A shape set: the bodies share every ONNX location, so each
                // body's edges are listed under it, the way its candidates are.
                writeln!(
                    f,
                    "Layout ({}, in {} functions{in_table}):",
                    summary(&self.layout),
                    functions.len()
                )?;
                for function in functions {
                    let own = self.layout.of_function(function);
                    writeln!(f, "  @{function}: {}", summary(&own))?;
                    for (_, edge) in self.layout.edges.iter().enumerate().filter(|(i, e)| {
                        e.function == *function && e.npu_to_npu() && edge_listed(*i)
                    }) {
                        write!(f, "  {edge}")?;
                    }
                }
            } else {
                writeln!(f, "Layout ({}{in_table}):", summary(&self.layout))?;
                for (_, edge) in self
                    .layout
                    .edges
                    .iter()
                    .enumerate()
                    .filter(|(i, e)| e.npu_to_npu() && edge_listed(*i))
                {
                    write!(f, "{edge}")?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A preprocessing-phase function carrying three decisions: one tiled
    /// and accepted, one the planner refused, one the admission envelope
    /// declined.
    const DECISIONS_IR: &str = r#"
  util.func public @main(%arg0: tensor<1xf16>) -> tensor<1xf16> attributes {rocket.plan_decisions = [{columns = 1 : i64, decision = "tiled", detail = "cbuf 11/1, tiles 6, columns 1", jobs = 6 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "none", loc = loc("m.mlir":10:3), precision = "fp16", shape = "226x226 Cin 3 Cout 32 k3x3 s2", status = "ok"}, {columns = 0 : i64, decision = "cpu", detail = "output height disagrees with the input", jobs = 0 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "shape", loc = loc("m.mlir":20:3), precision = "fp16", shape = "225x225 Cin 32 Cout 32 k3x3 s1", status = "invalid_shape"}, {columns = 0 : i64, decision = "cpu", detail = "input channels must be 1..=512, not 960", jobs = 0 : i64, kind = "depthwise_conv2d", layout = "nchw", limit = "validation", loc = loc("m.mlir":30:3), precision = "fp16", shape = "9x9 Cin 960 Cout 960 k3x3 s1", status = "unvalidated_configuration"}]} {
    util.return %arg0 : tensor<1xf16>
  }
"#;

    /// The matching `executable-targets` module: one Rocket dispatch site
    /// and one CPU convolution.
    const PLACEMENT_IR: &str = r#"
  hal.executable private @rocket_dynamic_executable attributes {rocket.final = "rocket"} {
    hal.executable.variant public @rocket_dynamic_conv2d_v1 target(<"rocket", "rocket-flatbuffer-v1">) {
      hal.executable.export public @rocket_dynamic_conv2d ordinal(0) layout(#layout) {
      }
    }
  }
  hal.executable private @main$async_dispatch_9 attributes {rocket.final = "cpu"} {
    hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64">) {
      hal.executable.export public @main$async_dispatch_9_conv_9x9x960x3x3_f16xf16xf32 ordinal(0) layout(#layout) {
      }
    }
  }
  util.func public @main$async() {
    %0 = stream.cmd.execute with() {
      stream.cmd.dispatch @rocket_dynamic_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d() {
      }
    } => !stream.timepoint
    %1 = stream.cmd.execute with() {
      stream.cmd.dispatch @main$async_dispatch_9::@embedded_elf_arm_64::@main$async_dispatch_9_conv_9x9x960x3x3_f16xf16xf32() {
      }
    } => !stream.timepoint
    util.return
  }
"#;

    fn audit() -> PlacementAudit {
        PlacementAudit::new(
            DecisionRecord::scan(DECISIONS_IR),
            LayoutRecord::default(),
            PlacementReport::scan(PLACEMENT_IR),
        )
    }

    /// A symbolic model: the one candidate was admitted with `?` spatial
    /// extents and left to the runtime to plan, and a Rocket site claimed it.
    const DEFERRED_IR: &str = r#"
  util.func public @main(%arg0: tensor<1xf16>) -> tensor<1xf16> attributes {rocket.plan_decisions = [{columns = 0 : i64, decision = "deferred", detail = "dynamic extents; admitted, the runtime plans this at dispatch", jobs = 0 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "none", loc = loc("m.mlir":10:3), precision = "fp16", shape = "?x? Cin 3 Cout 32 k3x3 s2", status = "dynamic"}]} {
    util.return %arg0 : tensor<1xf16>
  }
"#;

    /// Deferred is accepted: it owes a Rocket site, the site it got is not
    /// "beyond the candidates" (which would blame pooling and element-wise),
    /// and `--strict-offload` does not fail on it.
    #[test]
    fn a_deferred_candidate_is_accounted_as_accepted() {
        let rocket_only = PLACEMENT_IR
            .split("  hal.executable private @main$async_dispatch_9")
            .next()
            .unwrap()
            .to_string()
            + "  util.func public @main$async() {\n    %0 = stream.cmd.execute with() {\n      \
               stream.cmd.dispatch @rocket_dynamic_executable::@rocket_dynamic_conv2d_v1::@rocket_dynamic_conv2d() {\n      }\n    } => !stream.timepoint\n    util.return\n  }\n";
        let audit = PlacementAudit::new(
            DecisionRecord::scan(DEFERRED_IR),
            LayoutRecord::default(),
            PlacementReport::scan(&rocket_only),
        );
        let r = audit.reconciliation();
        assert_eq!(r.accepted, 1);
        assert_eq!(r.rocket_dispatches, 1);
        assert_eq!(r.unclaimed(), 0);
        assert_eq!(r.beyond_candidates(), 0);
        assert_eq!(audit.strict_offload_failure(), None);
        let text = audit.to_string();
        assert!(
            text.contains("1 accepted candidate(s) (1 deferred to runtime planning) -> 1 Rocket"),
            "{text}"
        );
        assert!(text.contains("?x? Cin 3 Cout 32 k3x3 s2"), "{text}");
    }

    #[test]
    fn the_three_counts_stay_separate() {
        let r = audit().reconciliation();
        assert_eq!(r.candidates, 3);
        assert_eq!(r.accepted, 1);
        // One dispatch site, six hardware jobs behind it: the distinction
        // section 3 asks the report to keep.
        assert_eq!(r.rocket_dispatches, 1);
        assert_eq!(r.hardware_jobs, 6);
        assert_eq!(r.unclaimed(), 0);
        assert_eq!(r.beyond_candidates(), 0);
        assert_eq!(r.contraction_cpu_dispatches, 1);
    }

    /// Drawn with the node table, the audit leaves out what a row carries --
    /// here the tiled candidate -- and keeps the rest and every total.
    #[test]
    fn a_merged_audit_lists_only_what_no_node_carries() {
        let mut audit = audit();
        audit.nodes = vec![crate::nodes::NodeTable {
            body: None,
            fallback: "cpu".to_string(),
            rows: vec![crate::nodes::Row {
                name: "/stem/Conv".to_string(),
                op_type: "Conv".to_string(),
                ran_on: crate::sections::Effective {
                    device: crate::sections::RanOn::Npu,
                    folded: false,
                    guessed: false,
                },
                constant: false,
                sites: vec![],
                decisions: vec![crate::nodes::NodeDecision {
                    candidate: Some(0),
                    uncovered: None,
                    lines: vec![],
                }],
                layout: vec![],
            }],
            unattributed: vec![],
        }];
        audit.merged = true;
        let text = audit.to_string();
        assert!(!text.contains("-> Rocket, tiled into 6"), "{text}");
        assert!(text.contains("-> CPU [invalid_shape] [fp16]"), "{text}");
        assert!(
            text.contains("each is on its node's row in the table above"),
            "{text}"
        );
        assert!(text.contains("dispatch site(s) -> rocket\n"), "{text}");
        assert!(
            !text.contains(" dispatch site(s))\n"),
            "no executable list: {text}"
        );
    }

    #[test]
    fn each_refusal_names_its_limit_class() {
        let text = audit().to_string();
        assert!(text.contains("-> CPU [invalid_shape] [fp16]"), "{text}");
        assert!(
            text.contains("the operation is malformed on its own terms"),
            "{text}"
        );
        assert!(
            text.contains("validation policy: register-representable, not measured"),
            "{text}"
        );
        assert!(
            text.contains("dense_conv2d at m.mlir:10:3 -> Rocket, tiled into 6 hardware job(s)"),
            "{text}"
        );
    }

    #[test]
    fn a_cpu_convolution_is_named_in_the_reconciliation() {
        let text = audit().to_string();
        assert!(
            text.contains("1 CPU dispatch site(s), 1 of them convolution- or matmul-shaped"),
            "{text}"
        );
        assert!(
            text.contains("main$async_dispatch_9 (1 site(s)): conv"),
            "{text}"
        );
    }

    /// The case the reconciliation exists for: the planner and the envelope
    /// both accepted, and no Rocket dispatch site came of it. Only the two
    /// records together can say that.
    #[test]
    fn an_accepted_candidate_with_no_dispatch_is_reported_as_a_matcher_gap() {
        let audit = PlacementAudit::new(
            DecisionRecord::scan(DECISIONS_IR),
            LayoutRecord::default(),
            PlacementReport::scan(""),
        );
        assert_eq!(audit.reconciliation().unclaimed(), 1);
        let text = audit.to_string();
        assert!(
            text.contains("at least 1 accepted candidate(s) reached no Rocket dispatch"),
            "{text}"
        );
        assert!(
            text.contains("a matcher in the transform spec declined them"),
            "{text}"
        );
    }

    #[test]
    fn strict_offload_names_every_candidate_that_stayed_behind() {
        let failure = audit()
            .strict_offload_failure()
            .expect("two refusals and a CPU convolution must fail strict offload");
        assert!(
            failure.contains("offload is incomplete, 3 finding(s)"),
            "{failure}"
        );
        assert!(
            failure.contains("m.mlir:20:3 -> cpu [invalid_shape]"),
            "{failure}"
        );
        assert!(
            failure.contains("m.mlir:30:3 -> cpu [unvalidated_configuration]"),
            "{failure}"
        );
        assert!(failure.contains("main$async_dispatch_9"), "{failure}");
    }

    /// Nothing to check against is a failure, not a pass.
    #[test]
    fn strict_offload_refuses_an_empty_record() {
        let audit = PlacementAudit::new(
            DecisionRecord::default(),
            LayoutRecord::default(),
            PlacementReport::scan(""),
        );
        let failure = audit.strict_offload_failure().expect("must not pass");
        assert!(
            failure.contains("no rocket.plan_decisions record"),
            "{failure}"
        );
    }

    #[test]
    fn a_fully_offloaded_module_passes_strict_offload() {
        const ACCEPTED: &str = r#"
  util.func public @main() attributes {rocket.plan_decisions = [{columns = 1 : i64, decision = "direct", detail = "cbuf 6/6", jobs = 1 : i64, kind = "matmul", layout = "row_major", limit = "none", loc = loc("m.mlir":4:3), precision = "fp16", shape = "197x768 x 768x768", status = "ok"}]} {
    util.return
  }
  hal.executable private @rocket_matmul_executable attributes {rocket.final = "rocket"} {
    hal.executable.variant public @v target(<"rocket", "rocket-flatbuffer-v1">) {
      hal.executable.export public @rocket_matmul ordinal(0) layout(#layout) {
      }
    }
  }
  util.func public @main$async() {
    %0 = stream.cmd.execute with() {
      stream.cmd.dispatch @rocket_matmul_executable::@v::@rocket_matmul() {
      }
    } => !stream.timepoint
    util.return
  }
"#;
        let audit = PlacementAudit::new(
            DecisionRecord::scan(ACCEPTED),
            LayoutRecord::default(),
            PlacementReport::scan(ACCEPTED),
        );
        assert_eq!(audit.strict_offload_failure(), None);
    }

    /// Whisper-tiny before P12: every candidate accepted and claimed, which
    /// read as total coverage, while its two Conv1d's -- never candidates --
    /// ran on the CPU. The audit names them, the JSON lists them, and
    /// --strict-offload fails on them.
    const UNCOVERED_IR: &str = r#"
  util.func public @main() attributes {rocket.plan_decisions = [{columns = 1 : i64, decision = "direct", detail = "cbuf 6/6", jobs = 1 : i64, kind = "matmul", layout = "row_major", limit = "none", loc = loc("/k_proj/MatMul"), precision = "fp16", shape = "1500x384 x 384x384", status = "ok"}], rocket.plan_uncovered = [{decision = "cpu", detail = "no matcher reads linalg.conv_1d_nwc_wcf", kind = "conv_1d_nwc_wcf", limit = "semantics", loc = loc("/inner/conv1/Conv"), shape = "1x3002x80 x 3x80x384 -> 1x3000x384", status = "no_matcher"}]} {
    util.return
  }
  hal.executable private @rocket_matmul_executable attributes {rocket.final = "rocket"} {
    hal.executable.variant public @v target(<"rocket", "rocket-flatbuffer-v1">) {
      hal.executable.export public @rocket_matmul ordinal(0) layout(#layout) {
      }
    }
  }
  hal.executable private @main$async_dispatch_1 attributes {rocket.final = "cpu"} {
    hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64">) {
      hal.executable.export public @main$async_dispatch_1_conv_3000x384x3x80_f32xf16xf32 ordinal(0) layout(#layout) {
      }
    }
  }
  util.func public @main$async() {
    %0 = stream.cmd.execute with() {
      stream.cmd.dispatch @rocket_matmul_executable::@v::@rocket_matmul() {
      }
      stream.cmd.dispatch @main$async_dispatch_1::@embedded_elf_arm_64::@main$async_dispatch_1_conv_3000x384x3x80_f32xf16xf32() {
      }
    } => !stream.timepoint
    util.return
  }
"#;

    fn uncovered_audit() -> PlacementAudit {
        PlacementAudit::new(
            DecisionRecord::scan(UNCOVERED_IR),
            LayoutRecord::default(),
            PlacementReport::scan(UNCOVERED_IR),
        )
    }

    #[test]
    fn a_contraction_that_was_never_a_candidate_is_named() {
        let audit = uncovered_audit();
        let r = audit.reconciliation();
        assert_eq!((r.candidates, r.accepted, r.unclaimed()), (1, 1, 0));
        assert_eq!(r.uncovered, 1);
        let text = audit.to_string();
        assert!(
            text.contains("Contraction-shaped ops that are not candidates (1)"),
            "{text}"
        );
        assert!(
            text.contains("conv_1d_nwc_wcf at /inner/conv1/Conv -> CPU [no_matcher]"),
            "{text}"
        );
        assert!(
            text.contains("      1x3002x80 x 3x80x384 -> 1x3000x384\n"),
            "{text}"
        );
        assert!(
            text.contains("1 contraction-shaped op(s) were never candidates"),
            "{text}"
        );

        let json = audit.to_json();
        assert!(
            json.contains(
                "\"uncovered\": [\n    {\"function\": \"main\", \"kind\": \"conv_1d_nwc_wcf\""
            ),
            "{json}"
        );
        assert!(json.contains("\"uncovered\": 1}"), "{json}");

        let strict = audit.strict_offload_failure().expect("must not pass");
        assert!(
            strict.contains(
                "conv_1d_nwc_wcf at /inner/conv1/Conv -> CPU [no_matcher], not a candidate"
            ),
            "{strict}"
        );
    }

    /// A clean record says so in words, so "no line about it" never has to
    /// be read as coverage.
    #[test]
    fn full_coverage_is_stated() {
        let text = audit().to_string();
        assert!(
            text.contains("Contraction-shaped ops that are not candidates: none"),
            "{text}"
        );
        assert!(audit().to_json().contains("\"uncovered\": [\n  ],"));
    }

    /// A contraction a --place rule put on the CPU is placed, not a gap.
    #[test]
    fn a_placed_uncovered_contraction_does_not_fail_strict_offload() {
        let mut audit = uncovered_audit();
        let placed = std::collections::HashMap::from([(
            "/inner/conv1/Conv".to_string(),
            "cpu nodes: /inner/conv*".to_string(),
        )]);
        audit.decisions.mark_placed(&placed);
        let strict = audit.strict_offload_failure().unwrap_or_default();
        assert!(!strict.contains("not a candidate"), "{strict}");
    }

    #[test]
    fn the_json_carries_every_field_and_the_reconciliation() {
        let json = audit().to_json();
        assert!(json.contains("\"kind\": \"depthwise_conv2d\""), "{json}");
        assert!(json.contains("\"limit\": \"validation\""), "{json}");
        assert!(json.contains("\"precision\": \"fp16\""), "{json}");
        assert!(json.contains("\"hardware_jobs\": 6"), "{json}");
        assert!(json.contains("\"location\": \"m.mlir:30:3\""), "{json}");
        assert!(
            json.contains("\"contraction_cpu_dispatch_sites\": 1"),
            "{json}"
        );
        // Every `"` in a detail string has to survive the round trip.
        assert!(!json.contains("\n\"detail\""), "{json}");
    }

    /// A shape set at preprocessing: both bodies carry the same ONNX
    /// location, and only the function tells their candidates apart.
    const SHAPE_SET_IR: &str = r#"
  util.func private @main_graph$224x224$async(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {rocket.plan_decisions = [{columns = 1 : i64, decision = "direct", detail = "cbuf 6/6", jobs = 1 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "none", loc = loc("/layer4/Conv"), precision = "int8_requant", shape = "7x7 Cin 512 Cout 512 k3x3 s1", status = "ok"}]} {
    util.return %arg0 : !hal.buffer_view
  }
  util.func private @main_graph$160x192$async(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {rocket.plan_decisions = [{columns = 0 : i64, decision = "cpu", detail = "too narrow", jobs = 0 : i64, kind = "dense_conv2d", layout = "nhwc", limit = "validation", loc = loc("/layer4/Conv"), precision = "int8_requant", shape = "5x6 Cin 512 Cout 512 k3x3 s1", status = "unvalidated_configuration"}]} {
    util.return %arg0 : !hal.buffer_view
  }
"#;

    #[test]
    fn a_shape_sets_candidates_are_listed_under_their_body() {
        let set = PlacementAudit::new(
            DecisionRecord::scan(SHAPE_SET_IR),
            LayoutRecord::default(),
            PlacementReport::scan(PLACEMENT_IR),
        );
        assert_eq!(
            set.decisions.functions(),
            ["main_graph$224x224$async", "main_graph$160x192$async"]
        );
        let text = set.to_string();
        assert!(
            text.contains("Placement decisions (2 candidate(s) at selection time, in 2 functions"),
            "{text}"
        );
        let first = text
            .find(
                "  @main_graph$224x224$async: 1 candidate(s), 1 direct, 0 tiled, 0 cpu, 0 deferred",
            )
            .expect(&text);
        let second = text
            .find(
                "  @main_graph$160x192$async: 1 candidate(s), 0 direct, 0 tiled, 1 cpu, 0 deferred",
            )
            .expect(&text);
        let direct = text
            .find("dense_conv2d at /layer4/Conv -> Rocket, direct")
            .expect(&text);
        let cpu = text
            .find("dense_conv2d at /layer4/Conv -> CPU [unvalidated_configuration]")
            .expect(&text);
        assert!(first < direct && direct < second && second < cpu, "{text}");
        // The total still covers both bodies.
        assert!(
            text.contains("  1 direct, 0 tiled, 1 cpu, 0 deferred;"),
            "{text}"
        );
        let strict = set.strict_offload_failure().expect("one refused");
        assert!(
            strict.contains(
                "dense_conv2d at /layer4/Conv in @main_graph$160x192$async -> cpu \
                 [unvalidated_configuration]"
            ),
            "{strict}"
        );
        // One function: no headers, no function in the findings.
        let text = audit().to_string();
        assert!(!text.contains("  @main:"), "{text}");
        assert!(!audit().strict_offload_failure().unwrap().contains(" in @"));
    }

    /// A shape set at the flow phase: each body's layout record on its own
    /// function, at the same ONNX location.
    const SHAPE_SET_LAYOUT_IR: &str = r#"
  util.func private @main_graph$224x224$async(%arg0: tensor<1xf16>) -> tensor<1xf16> attributes {rocket.layout_decisions = [{edge = "output", kind = "pooling", loc = loc("/maxpool/MaxPool"), packed_readers = 1 : i64, reason = "", site = "pool_exec::pool", verdict = "cube"}, {binding = 0 : i64, edge = "input", kind = "conv2d", loc = loc("/layer1/Conv"), producer = "pool_exec::pool", reason = "geometries identical", site = "conv_exec::conv", verdict = "packed"}]} {
    util.return %arg0 : tensor<1xf16>
  }
  util.func private @main_graph$128_224x128_224$async(%arg0: tensor<1xf16>) -> tensor<1xf16> attributes {rocket.layout_decisions = [{edge = "output", kind = "pooling", loc = loc("/maxpool/MaxPool"), packed_readers = 0 : i64, reason = "", site = "pool_exec::pool", verdict = "cube"}, {binding = 0 : i64, edge = "input", kind = "conv2d", loc = loc("/layer1/Conv"), producer = "pool_exec::pool", reason = "producer surfaces 52 pixels apart, consumer packs at 49", site = "conv_exec::conv", verdict = "dense"}]} {
    util.return %arg0 : tensor<1xf16>
  }
"#;

    #[test]
    fn a_shape_sets_layout_edges_are_listed_under_their_body() {
        let set = PlacementAudit::new(
            DecisionRecord::default(),
            LayoutRecord::scan(SHAPE_SET_LAYOUT_IR),
            PlacementReport::scan(PLACEMENT_IR),
        );
        assert_eq!(
            set.layout.functions(),
            [
                "main_graph$224x224$async",
                "main_graph$128_224x128_224$async"
            ]
        );
        let text = set.to_string();
        assert!(
            text.contains(
                "Layout (2 NPU -> NPU edge(s): 1 packed, 1 dense; 1 dispatch(es) read only \
                 through their cube; 0 edge(s) fed from the CPU or an argument, in 2 functions):"
            ),
            "{text}"
        );
        let first = text
            .find("  @main_graph$224x224$async: 1 NPU -> NPU edge(s): 1 packed, 0 dense; 1 dispatch(es)")
            .expect(&text);
        let second = text
            .find("  @main_graph$128_224x128_224$async: 1 NPU -> NPU edge(s): 0 packed, 1 dense; 0 dispatch(es)")
            .expect(&text);
        let packed = text
            .find("    pool_exec::pool -> conv_exec::conv[0] (conv2d): packed @ /layer1/Conv")
            .expect(&text);
        let dense = text
            .find("    pool_exec::pool -> conv_exec::conv[0] (conv2d): dense: producer surfaces 52")
            .expect(&text);
        assert!(
            first < packed && packed < second && second < dense,
            "{text}"
        );
        let strict = set.strict_layout_failure().expect("one dense edge");
        assert!(
            strict.ends_with("@ /layer1/Conv in @main_graph$128_224x128_224$async"),
            "{strict}"
        );
        // One function: no per-function headers, no function in the finding.
        let one = PlacementAudit::new(
            DecisionRecord::default(),
            LayoutRecord::scan(SHAPE_SET_LAYOUT_IR).of_function("main_graph$128_224x128_224$async"),
            PlacementReport::scan(PLACEMENT_IR),
        );
        let text = one.to_string();
        assert!(
            text.contains("Layout (1 NPU -> NPU edge(s): 0 packed, 1 dense;"),
            "{text}"
        );
        assert!(!text.contains("  @main_graph"), "{text}");
        assert!(!one.strict_layout_failure().unwrap().contains(" in @"));
    }
}
