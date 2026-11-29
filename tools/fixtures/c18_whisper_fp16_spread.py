#!/usr/bin/env python3
"""ISSUES.md C18 reproducer: Whisper-tiny's fp16 max |err| is one element's noise.

The survey scored Whisper-tiny's encoder fp16 CPU arm at max |err| 0.76 against
the f32 ONNX Runtime oracle, and its NPU arm at 0.30 (0.096 after P12). That
looked like the CPU arm being the less accurate one. It is not: every fp16
arm's worst element is the same one, token 534 channel 354, and how far off it
lands depends on which way the fp16 roundings happen to fall. This script
shows that with one backend and one compiled module, by moving the input, not
the code:

  1. Host IREE CPU on the **f32** import, against ORT f32. This is the CPU
     codegen with fp16 taken out. It must match (max |err| under 1e-3; it was
     1e-4 on the host and 3e-4 on the board's A76 when C18 was closed).
  2. Host IREE CPU on the **fp16** import, against the f32 oracle, at the
     surveyed input and at `--perturbations` copies of it with 1% of the
     elements moved by one f16 ulp, a different input that is just as valid
     (the oracle is recomputed for each). ORT's own fp16 run of the same graph
     is printed beside it.

What it found at C18 (host, 2026-11-29, the defaults): IREE's max |err|
ranged 0.025-0.568 over seven inputs, at (534, 354) in five of them; ORT's
fp16 run ranged 0.33-1.36, at that element in six of them (on the surveyed
input its worst is token 1283, which an IREE input nudge also turns up);
IREE's mean |err| stayed at 0.00178-0.00183 throughout.
The gate is the part that should not move: the f32 import is exact, and the
fp16 mean |err| is stable (every input within 10% of the surveyed one, and
under 3e-3). The max |err| spread is printed, not gated.

Inputs come from a `tools/model_survey.py` work directory for
`whisper_tiny_encoder` (fp16 run, f32 oracle): `<stem>.fp16.pinned.onnx`,
`<stem>.f32.onnx` and `<stem>.fp16.input_features.bin`. Needs onnx,
onnxruntime, numpy, `iree-import-onnx`, and a host `iree-compile` and
`iree-run-module` (found as for c14_half_layernorm.py). About five minutes on
a 16-core host, half of it compiling (the modules are cached in --work-dir).

    tools/fixtures/c18_whisper_fp16_spread.py \\
        --survey-dir survey/X/whisper_tiny_encoder --work-dir /tmp/c18
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from c14_half_layernorm import tool  # noqa: E402

STEM = "whisper_tiny_encoder"
SHAPE = (1, 80, 3000)
TOKEN, CHANNEL = 534, 354


def compile_host(onnx_path: Path, work: Path, args) -> Path:
    mlir = work / f"{onnx_path.stem}.mlir"
    vmfb = work / f"{onnx_path.stem}.vmfb"
    if not vmfb.exists():
        subprocess.run([args.iree_import_onnx, str(onnx_path), "-o", str(mlir)], check=True)
        subprocess.run(
            [
                args.iree_compile,
                str(mlir),
                "--iree-hal-target-device=local",
                "--iree-hal-local-target-device-backends=llvm-cpu",
                "--iree-llvmcpu-target-cpu=host",
                "-o",
                str(vmfb),
            ],
            check=True,
        )
    return vmfb


def run_iree(vmfb: Path, x, work: Path, element: str, args, np):
    x_bin, out = work / "input.bin", work / "output.npy"
    x.tofile(x_bin)
    subprocess.run(
        [
            args.iree_run_module,
            f"--module={vmfb}",
            "--device=local-task",
            "--function=main_graph",
            # Raw bytes: --input=@x.npy would read the npy header as data.
            f"--input={'x'.join(map(str, SHAPE))}x{element}=@{x_bin}",
            f"--output=@{out}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return np.load(out)[0].astype(np.float64)


def nudge(x0, fraction: float, rng, np):
    """`x0` with `fraction` of its elements moved one f16 ulp up or down."""
    x = x0.copy()
    bits = x.view(np.uint16)
    picked = rng.random(x.shape) < fraction
    bits[picked] += rng.choice(np.array([1, 0xFFFF], dtype=np.uint16), int(picked.sum()))
    return x


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survey-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--perturbations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--iree-compile")
    parser.add_argument("--iree-run-module")
    parser.add_argument("--iree-import-onnx", default=os.environ.get("IREE_IMPORT_ONNX"))
    args = parser.parse_args()
    args.iree_compile = tool("iree-compile", args.iree_compile)
    args.iree_run_module = tool("iree-run-module", args.iree_run_module)
    args.iree_import_onnx = args.iree_import_onnx or shutil.which("iree-import-onnx")
    if not args.iree_import_onnx:
        raise SystemExit("error: no iree-import-onnx; pass --iree-import-onnx")

    import numpy as np
    import onnxruntime as ort

    fp16_onnx = args.survey_dir / f"{STEM}.fp16.pinned.onnx"
    f32_onnx = args.survey_dir / f"{STEM}.f32.onnx"
    x0 = np.fromfile(args.survey_dir / f"{STEM}.fp16.input_features.bin", dtype=np.float16).reshape(SHAPE)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    options = ort.SessionOptions()
    # ORT's own fp16 answer moves with its thread count (C18: max |err| 0.59
    # at one thread, 1.36 at eight, same input); pin it so reruns agree.
    options.intra_op_num_threads = 1
    oracle = ort.InferenceSession(str(f32_onnx), options, providers=["CPUExecutionProvider"])
    ort_fp16 = ort.InferenceSession(str(fp16_onnx), options, providers=["CPUExecutionProvider"])
    vmfb16 = compile_host(fp16_onnx, args.work_dir, args)
    vmfb32 = compile_host(f32_onnx, args.work_dir, args)

    def reference(x):
        return oracle.run(None, {"input_features": x.astype(np.float32)})[0][0].astype(np.float64)

    ok = True
    ref0 = reference(x0)
    f32_err = np.abs(run_iree(vmfb32, x0.astype(np.float32), args.work_dir, "f32", args, np) - ref0).max()
    f32_ok = f32_err < 1e-3
    ok &= f32_ok
    print(f"f32 import, IREE host CPU vs ORT f32: max |err| {f32_err:.2e}  {'ok' if f32_ok else 'FAIL (want < 1e-3)'}")
    print()
    print(f"fp16 import vs the f32 oracle; ({TOKEN}, {CHANNEL}) is the element every surveyed arm was worst at")
    print("| input | IREE max |err| at (token, ch) | IREE at elem | IREE mean |err| | ORT fp16 max |err| | ORT at elem |")
    print("|---|---|---|---|---|---|")
    rng = np.random.default_rng(args.seed)
    means, maxima = [], []
    for i in range(args.perturbations + 1):
        x = x0 if i == 0 else nudge(x0, 0.01, rng, np)
        ref = ref0 if i == 0 else reference(x)
        iree = np.abs(run_iree(vmfb16, x, args.work_dir, "f16", args, np) - ref)
        theirs = np.abs(ort_fp16.run(None, {"input_features": x})[0][0].astype(np.float64) - ref)
        where = np.unravel_index(iree.argmax(), iree.shape)
        means.append(iree.mean())
        maxima.append(iree.max())
        print(
            f"| {'as surveyed' if i == 0 else f'nudged {i}'} | {iree.max():.3f} at {tuple(int(w) for w in where)} "
            f"| {iree[TOKEN, CHANNEL]:.3f} | {iree.mean():.5f} | {theirs.max():.3f} | {theirs[TOKEN, CHANNEL]:.3f} |"
        )
    spread = max(abs(m / means[0] - 1) for m in means)
    mean_ok = spread < 0.10 and max(means) < 3e-3
    ok &= mean_ok
    print()
    print(f"IREE max |err| over these inputs: {min(maxima):.3f} - {max(maxima):.3f} (printed, not gated)")
    print(
        f"IREE mean |err|: {min(means):.5f} - {max(means):.5f}, within {spread:.1%} of the surveyed input  "
        f"{'ok' if mean_ok else 'FAIL (want within 10% and < 3e-3)'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
