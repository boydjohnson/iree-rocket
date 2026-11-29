#!/usr/bin/env python3
"""Splice static specializations of one model into one module: the Phase 4 gate.

agent-docs/runtime-shapes-design.md, "Phase 4 gate: what a shape set costs".
This script is the prototype that measurement was built with. It is not the
shape-set feature, and it only handles a model with a single NCHW input.

Inputs are **input-level** modules, one per shape, from the same ONNX file:

    tools/import_onnx.py --dim height=224 --dim width=224 ... model.onnx
    iree-compile --compile-to=input --iree-input-type=onnx \
        --mlir-print-debuginfo model.mlir -o model.224x224.input.mlir

At that level each module holds an ABI stub `@main_graph` and its body
`@main_graph$async`, which is already `#util.inline.never`. Each body becomes
`@main_<H>x<W>$async`. Then there are two modes:

- `--entry-per-shape` gives one public stub per shape, `@main_<H>x<W>`.
- `--dispatch` gives one public `@main_graph`. It reads `hal.buffer_view.dim`
  [2] and [3] and calls the matching body. The last shape is the fallback, so
  an unlisted shape fails the fallback's ABI shape assert (`INVALID_ARGUMENT
  ... expected shape 1x3x160x192`).

Both modes feed `rocket-compiler compile --input` unchanged.

The weights stay as each body's inline `arith.constant dense<"0x...">`, so the
spliced .mlir carries one textual copy per shape. IREE stores them once in
the .vmfb: identical constants fold by value, and rocket-pack-weights packs
108 ResNet50 dispatches into the bytes it packs 54 into.

**Splice here, below torch.** Dispatching inside the torch function, with an
`scf.if` around calls to private torch functions, gets the bodies inlined
into the `scf.if` arms. `noinline` does not survive torch-mlir's pipeline, and
`no_inline` gets the callee dropped. In the arms, IREE's const-expr analysis
widens each weight's user to the `scf.if` (ConstExpr.cpp,
`tryExpandToUseOrUseParent`), which is not constant. So no weight transpose is
hoisted, rocket-pack-weights finds "non-constant weights" for every
dispatch, the transposes run on the CPU at every call, and int8 ResNet50 grows
from 25.8 to 37.2 MB.

usage: shape_set_splice.py OUT (--entry-per-shape | --dispatch) IN.mlir...
"""
import argparse
import re

SIG = "(!hal.buffer_view, !hal.fence, !hal.fence) -> !hal.buffer_view"


def read(path):
    lines = open(path).read().rstrip("\n").split("\n")
    if not (lines[0].startswith("module") and lines[-1].startswith("} loc(")):
        raise SystemExit(f"{path}: not one top-level module as printed by iree-compile")
    try:
        i_a = next(i for i, l in enumerate(lines) if l.startswith("  util.func public @main_graph$async("))
        i_s = next(i for i, l in enumerate(lines) if l.startswith("  util.func public @main_graph("))
    except StopIteration:
        raise SystemExit(f"{path}: no @main_graph / @main_graph$async (not --compile-to=input output?)")
    if not i_a < i_s or any(l.startswith("  util.") for l in lines[1:i_a]):
        raise SystemExit(f"{path}: unexpected top-level ops before @main_graph$async")
    m = re.search(r"tensor<1x3x(\d+)x(\d+)xf32>", "\n".join(lines[i_a:i_s]))
    if not m:
        raise SystemExit(f"{path}: no static 1x3xHxW f32 input")
    return lines[0], lines[1:i_s], m.group(1), m.group(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--entry-per-shape", action="store_true")
    mode.add_argument("--dispatch", action="store_true")
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args()

    modattr, bodies, specs = None, [], []
    for path in a.inputs:
        attr, body, h, w = read(path)
        if modattr is None:
            modattr = attr
        if attr != modattr:
            raise SystemExit(f"{path}: module attributes differ from {a.inputs[0]}")
        name = f"main_{h}x{w}"
        if name in [s[2] for s in specs]:
            raise SystemExit(f"{path}: {h}x{w} given twice")
        specs.append((h, w, name))
        text = "\n".join(body).replace("@main_graph$async", f"@{name}$async")
        if a.dispatch:
            text = text.replace(f"util.func public @{name}$async(", f"util.func private @{name}$async(", 1)
        bodies.append(text)

    pre = [
        "    %fnull = util.null : !hal.fence",
        "    %cm1 = arith.constant -1 : i32",
        "    %c0 = arith.constant 0 : index",
        "    %dev = hal.devices.get %c0 : !hal.device",
        '    %fence = hal.fence.create device(%dev : !hal.device) flags("None") : !hal.fence',
    ]
    post = ['    %status = hal.fence.await until([%fence]) timeout_millis(%cm1) flags("None") : i32']
    stub = "util.func public @{}(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {{iree.abi.stub}} {{"
    out = []
    if a.entry_per_shape:
        for _, _, name in specs:
            out += ["  " + stub.format(name)] + pre
            out += [f"    %r = util.call @{name}$async(%arg0, %fnull, %fence) : {SIG}"] + post
            out += ["    util.return %r : !hal.buffer_view", "  }"]
    else:
        out += ["  " + stub.format("main_graph")] + pre
        out += ["    %h = hal.buffer_view.dim<%arg0 : !hal.buffer_view>[2] : index",
                "    %w = hal.buffer_view.dim<%arg0 : !hal.buffer_view>[3] : index"]

        def emit(i, ind):
            h, w, name = specs[i]
            call = f"{ind}%r{i} = util.call @{name}$async(%arg0, %fnull, %fence) : {SIG}"
            if i == len(specs) - 1:
                return [call], f"%r{i}"
            inner, v = emit(i + 1, ind + "  ")
            return [
                f"{ind}%ch{i} = arith.constant {h} : index",
                f"{ind}%cw{i} = arith.constant {w} : index",
                f"{ind}%eh{i} = arith.cmpi eq, %h, %ch{i} : index",
                f"{ind}%ew{i} = arith.cmpi eq, %w, %cw{i} : index",
                f"{ind}%e{i} = arith.andi %eh{i}, %ew{i} : i1",
                f"{ind}%s{i} = scf.if %e{i} -> (!hal.buffer_view) {{",
                "  " + call,
                f"{ind}  scf.yield %r{i} : !hal.buffer_view",
                f"{ind}}} else {{",
            ] + inner + [f"{ind}  scf.yield {v} : !hal.buffer_view", f"{ind}}}"], f"%s{i}"

        lines, v = emit(0, "    ")
        out += lines + post + [f"    util.return {v} : !hal.buffer_view", "  }"]

    with open(a.out, "w") as f:
        f.write("\n".join([modattr] + bodies + out + ["} loc(unknown)"]) + "\n")
    print(a.out, [s[2] for s in specs], "dispatch" if a.dispatch else "entry per shape")


if __name__ == "__main__":
    main()
