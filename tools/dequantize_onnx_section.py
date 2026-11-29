#!/usr/bin/env python3
"""Writes the QDQ model a `--place` float section computes, for ONNX Runtime.

`rocket-compiler --place 'npu fp16 SELECTOR'` on a QDQ model runs the
selected nodes in float: it removes every QuantizeLinear -> DequantizeLinear
pair *inside* the section, meaning a pair whose Q reads a selected node and
whose DQ is read only by selected nodes. Pairs on the section's boundary stay
(agent-docs/device-placement-design.md, Phase 3). This applies the same rule
to the ONNX graph, so ONNX Runtime can run the model the compiler built. It
is the reference for the Phase 3 gate.

The selected nodes come from the compile's own report, so the two cannot
disagree on which nodes a rule picked:

    rocket-compiler audit --input model.mlir --place 'npu fp16 ...' \\
        --report-json report.json
    tools/dequantize_onnx_section.py model.onnx report.json -o mixed.onnx

Every node in `node_placement` with `fp16` or `f32` numerics is in a float
section. Needs `onnx`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def float_nodes(report: Path) -> set[str]:
    placement = json.loads(report.read_text())["node_placement"]
    return {entry["node"] for entry in placement if entry["numerics"] in ("fp16", "f32")}


def remove_internal_pairs(model, floats: set[str]) -> int:
    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output}
    readers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)
    graph_outputs = {o.name for o in graph.output}

    def in_float(node) -> bool:
        return (
            node is not None
            and node.op_type not in ("QuantizeLinear", "DequantizeLinear")
            and node.name in floats
        )

    removed = 0
    drop = set()
    rename: dict[str, str] = {}
    for dq in graph.node:
        if dq.op_type != "DequantizeLinear":
            continue
        q = producer.get(dq.input[0])
        if q is None or q.op_type != "QuantizeLinear" or not in_float(producer.get(q.input[0])):
            continue
        users = readers.get(dq.output[0], [])
        if not users or dq.output[0] in graph_outputs or not all(in_float(u) for u in users):
            continue
        rename[dq.output[0]] = q.input[0]
        drop.add(id(dq))
        removed += 1
        if all(id(r) in drop or r is dq for r in readers.get(q.output[0], [])) and (
            q.output[0] not in graph_outputs
        ):
            drop.add(id(q))
    kept = [node for node in graph.node if id(node) not in drop]
    for node in kept:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    del graph.node[:]
    graph.node.extend(kept)
    return removed


def main(argv: list[str]) -> int:
    import onnx

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path, help="--report-json of the --place compile")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)

    model = onnx.load(str(args.model))
    floats = float_nodes(args.report)
    removed = remove_internal_pairs(model, floats)
    onnx.checker.check_model(model)
    onnx.save(model, str(args.output))
    print(f"{len(floats)} node(s) in float sections; {removed} Q -> DQ pair(s) removed -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
