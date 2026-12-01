#!/usr/bin/env python3
# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Write a rocket-quantize ranges file from ONNX Runtime's own calibration.

The gate for the in-compiler quantizer (agent-docs/int8-matmul-plan.md,
Phase 0): give `rocket-quantize` exactly the ranges `quantize_static` used,
and the model it writes must be the one ORT wrote. ORT saves those ranges
with `quantize_static(..., calibration_cache_path=CACHE)` (its TensorsData
as JSON); this maps each tap of a `rocket-quantize-taps` list to its ONNX
tensor and writes the ranges file `compile --quantize-ranges` reads.

    python tools/ort_ranges.py MODEL.onnx TAPS.json CACHE.json OUT.ranges.json

MODEL is the ONNX file the import was made from (its `rocket.source_onnx`).
A tap names its op by type and ordinal in graph order, and a slot
(`input<N>`, `result0`), exactly as `rocket-compiler calibrate` maps it.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import onnx


def tensor_of(graph, tap) -> str:
    nodes = [n for n in graph.node if n.op_type == tap["op"]]
    if tap["ordinal"] >= len(nodes):
        raise SystemExit(f"tap {tap['index']}: no {tap['op']} #{tap['ordinal']} ({len(nodes)} in the graph)")
    node = nodes[tap["ordinal"]]
    if tap.get("name") and node.name != tap["name"]:
        raise SystemExit(f"tap {tap['index']}: {tap['op']} #{tap['ordinal']} is {node.name!r}, not {tap['name']!r}")
    slot = tap["slot"]
    if slot.startswith("input"):
        return node.input[int(slot[len("input"):])]
    if slot == "result0":
        return node.output[0]
    raise SystemExit(f"tap {tap['index']}: slot {slot!r} has no ORT tensor (only input<N> and result0)")


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    model_path, taps_path, cache_path, out_path = sys.argv[1:]
    graph = onnx.load(model_path, load_external_data=False).graph
    taps = json.load(open(taps_path))
    cache = json.load(open(cache_path))["data"]
    entries = []
    for tap in taps["taps"]:
        name = tensor_of(graph, tap)
        if name not in cache:
            raise SystemExit(f"tap {tap['index']}: ORT calibrated no tensor {name!r}")
        low = np.float32(cache[name]["lowest"]["data"][0])
        high = np.float32(cache[name]["highest"]["data"][0])
        entries.append({"index": tap["index"], "tensor": name, "min": float(low), "max": float(high)})
    out = {
        "version": 1,
        "fingerprint": taps["fingerprint"],
        "options": taps["options"],
        "source": "onnxruntime quantize_static calibration cache (tools/ort_ranges.py)",
        "inputs": 0,
        "taps": entries,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {len(entries)} tap range(s) to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
