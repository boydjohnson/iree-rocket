#!/usr/bin/env python3
"""The GPU + CPU board gate: GPU sections beside a CPU fallback.

`rocket-compiler --gpu --cpu --place 'gpu ...'` puts the nodes a rule names
on the Mali (through Vulkan) and leaves everything else on the CPU
(agent-docs/device-placement-design.md, Phase 4, contract 3's "gpu + cpu"
row). This gate builds one small ONNX model four ways and runs each on the
board:

    cpu            everything on llvm-cpu                    --cpu
    gpu            everything on vulkan-spirv                --gpu
    gpu_softmax    the softmax in the middle on the GPU      --gpu --cpu --place 'gpu op: Softmax'
    gpu_tail       the last convolution (the graph output)   --gpu --cpu --place 'gpu nodes: /conv2/*'
                   on the GPU
    npu_cpu        conv1 on the NPU, the rest on the CPU     --npu --cpu --place 'cpu nodes: /conv2/*'
    npu_gpu_cpu    conv1 on the NPU, the softmax on the GPU, --npu --gpu --cpu
                   conv2 on the CPU                          --place 'gpu op: Softmax' --place 'cpu nodes: /conv2/*'

`npu_gpu_cpu` is held to `npu_cpu`, which differs from it only by where the
softmax runs.

The model is Conv 3x3 -> Softmax over channels -> Conv 1x1, in f32, so a GPU
section has a CPU producer, a CPU consumer, or the graph output on either
side. Every arm must match ONNX Runtime, and each mixed arm must also match
the single-device arm of whichever device ran each half: `gpu_softmax`
differs from `cpu` only by the GPU's softmax, so it is held to `cpu`'s
tolerance against the oracle, not a looser one.

Each mixed arm's placement is read off the audit, not assumed: the GPU
section's dispatches on `vulkan-spirv` and the rest on the CPU. A module
that silently left everything on one device would otherwise pass.

Run with the GPU as the lead device (`--device=vulkan://... --device=
local-task`): `iree-run-module` allocates the module's buffers from it, and
the Vulkan HAL refuses another driver's buffers while local-task maps
Vulkan's. That needs patch 0001 as it is now: local-task maps every dispatch
binding with `IREE_HAL_MEMORY_ACCESS_ANY`, which the first version of the
patch neither invalidated nor flushed, so the CPU read stale lines and the
GPU never saw what the CPU wrote (a CPU convolution off by 4.4).

    .venv/bin/python tools/gpu_cpu_section_gate.py --board orangepi \\
        --compiler-lib <vulkan+rocket libIREECompiler.so> \\
        --board-runtime iree-build/host-aarch64/build-vulkan/iree/tools/iree-run-module

Needs `onnx`, `onnxruntime` and `numpy`, and IREE's Python compiler package
for the import (tools/import_onnx.py).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mixed_device_gate import (  # noqa: E402
    capture_both,
    command_text,
    discover_gpu_device,
    run,
    ssh_run,
)

STEM = "conv_softmax_conv"
CONV1 = "/conv1/Conv"
SOFTMAX = "/softmax/Softmax"
CONV2 = "/conv2/Conv"


@dataclass(frozen=True)
class Arm:
    name: str
    flags: tuple[str, ...]
    # The device each node must run on, read off the audit's per-node table
    # (only printed with rules); empty for the single-device arms, which the
    # executable summary checks instead.
    expect: dict[str, str]
    devices: str  # "cpu", "gpu", "gpu+cpu", "npu+cpu" or "npu+gpu+cpu"
    # The arm whose output it must match tightly: the same placement but for
    # the GPU section. The NPU arms run their convolutions in fp16, so against
    # ONNX Runtime they get the NPU tolerance; against each other they share
    # the NPU half and differ only by the GPU's softmax.
    reference: str = "cpu"


ARMS = (
    Arm("cpu", ("--cpu",), {}, "cpu"),
    Arm("gpu", ("--gpu",), {}, "gpu"),
    Arm("gpu_softmax", ("--gpu", "--cpu", "--place", "gpu op: Softmax"),
        {CONV1: "cpu", SOFTMAX: "gpu", CONV2: "cpu"}, "gpu+cpu"),
    Arm("gpu_tail", ("--gpu", "--cpu", "--place", "gpu nodes: /conv2/*"),
        {CONV1: "cpu", SOFTMAX: "cpu", CONV2: "gpu"}, "gpu+cpu"),
    Arm("npu_cpu", ("--npu", "--cpu", "--place", "cpu nodes: /conv2/*"),
        {CONV1: "npu", SOFTMAX: "cpu", CONV2: "cpu"}, "npu+cpu", reference=""),
    Arm("npu_gpu_cpu",
        ("--npu", "--gpu", "--cpu", "--place", "gpu op: Softmax", "--place", "cpu nodes: /conv2/*"),
        {CONV1: "npu", SOFTMAX: "gpu", CONV2: "cpu"}, "npu+gpu+cpu", reference="npu_cpu"),
)


def build_model(path: Path, channels: int, hw: int, seed: int) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((channels, channels, 3, 3)) * 0.05).astype(np.float32)
    b1 = (rng.standard_normal(channels) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((channels, channels, 1, 1)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal(channels) * 0.1).astype(np.float32)
    nodes = [
        helper.make_node(
            "Conv", ["x", "w1", "b1"], ["c1"], name=CONV1, pads=[1, 1, 1, 1],
            kernel_shape=[3, 3],
        ),
        helper.make_node("Softmax", ["c1"], ["s"], name=SOFTMAX, axis=1),
        helper.make_node("Conv", ["s", "w2", "b2"], ["y"], name=CONV2, kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        STEM,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, channels, hw, hw])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, channels, hw, hw])],
        initializer=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(b1, "b1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(b2, "b2"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def placement(report: str) -> dict[str, list[str]]:
    """Backend label -> ONNX node names its dispatches name, from the audit's
    per-node table (`NODE  OP  RULE  runs on DEVICE`)."""
    ran: dict[str, list[str]] = {}
    for line in report.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] in (CONV1, SOFTMAX, CONV2) and "runs" in parts:
            device = parts[parts.index("runs") + 2]
            ran.setdefault(device, []).append(parts[0])
    return ran


def sites(report: str) -> dict[str, int]:
    """Backend label -> dispatch sites, from the audit's executable summary;
    labels with none left out. The report folds every non-Rocket backend into
    one label, `llvm-cpu+vulkan-spirv` for a mixed module, so which node ran
    where comes from the per-node table instead (`placement`)."""
    out: dict[str, int] = {}
    for line in report.splitlines():
        stripped = line.strip()
        if "dispatch site(s) -> " not in stripped:
            continue
        count = int(stripped.split("executable(s),")[1].split("dispatch site(s)")[0])
        if count:
            out[stripped.rsplit("-> ", 1)[1]] = count
    return out


SITE_LABELS = {
    "cpu": {"cpu"},
    "gpu": {"vulkan-spirv"},
    "gpu+cpu": {"llvm-cpu+vulkan-spirv"},
    "npu+cpu": {"rocket", "cpu"},
    "npu+gpu+cpu": {"rocket", "llvm-cpu+vulkan-spirv"},
}


def boundaries(report: str) -> str:
    """The audit's boundary summary: tensors that cross and bytes per inference."""
    for line in report.splitlines():
        if line.startswith("Device boundaries"):
            return line.split("(", 1)[1].split(";", 1)[0]
    return "none (no rules)"


def check_placement(arm: Arm, report: str) -> str | None:
    found = sites(report)
    if set(found) != SITE_LABELS[arm.devices]:
        return f"expected dispatches on {sorted(SITE_LABELS[arm.devices])}, the audit has {found}"
    ran = {node: device for device, nodes in placement(report).items() for node in nodes}
    if arm.expect and ran != arm.expect:
        return f"expected {arm.expect}, the audit says {ran}"
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--board", required=True)
    parser.add_argument("--remote-dir", default="gpu-cpu-sections")
    parser.add_argument(
        "--compiler-lib",
        type=Path,
        default=os.environ.get("IREE_COMPILER_LIB"),
        help="libIREECompiler.so with vulkan-spirv and rocket, and this branch's plugin",
    )
    parser.add_argument(
        "--rocket-compiler", type=Path, default=REPO / "target/release/rocket-compiler"
    )
    parser.add_argument(
        "--board-runtime",
        type=Path,
        default=REPO / "iree-build/host-aarch64/build-vulkan/iree/tools/iree-run-module",
        help="aarch64 iree-run-module built with ROCKET_WITH_VULKAN=ON and patch 0001",
    )
    parser.add_argument(
        "--linker",
        default=str(REPO / "iree-build/build/tools/iree-lld"),
        help="iree-lld for the llvm-cpu halves; a fresh compiler tree has none",
    )
    parser.add_argument("--gpu-device-uri", default=None)
    parser.add_argument("--cpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--hw", type=int, default=56)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--repeats", type=int, default=3, help="unpinned wall-time runs per arm")
    parser.add_argument("--work-dir", type=Path, default=None)
    # f32 throughout: the GPU and CPU differ in summation order and exp().
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    # The NPU arms' convolutions run in fp16, against an f32 oracle; the same
    # bound tools/mixed_device_gate.py uses.
    parser.add_argument("--npu-atol", type=float, default=2e-3)
    parser.add_argument("--npu-rtol", type=float, default=2e-2)
    args = parser.parse_args()
    if not args.compiler_lib:
        raise SystemExit("--compiler-lib (or IREE_COMPILER_LIB) is required")
    if args.linker and not Path(args.linker).exists():
        args.linker = ""
    return args


def main() -> None:
    args = parse_args()
    work = args.work_dir or Path(
        subprocess.run(["mktemp", "-d"], check=True, capture_output=True, text=True).stdout.strip()
    )
    work.mkdir(parents=True, exist_ok=True)
    model = work / f"{STEM}.onnx"
    build_model(model, args.channels, args.hw, args.seed)
    imported = work / "imported"
    run([sys.executable, str(REPO / "tools/import_onnx.py"), str(model), "--out-dir", str(imported)])
    mlir = imported / f"{STEM}.mlir"
    manifest = json.loads((imported / f"{STEM}.inputs.json").read_text())
    oracle = np.load(imported / f"{STEM}.oracle.npy")

    env = dict(os.environ, IREE_COMPILER_LIB=str(args.compiler_lib))
    linker = [f"--iree-flag=--iree-llvmcpu-embedded-linker-path={args.linker}"] if args.linker else []
    failures: list[str] = []
    built: list[Arm] = []
    crossings: dict[str, str] = {}
    for arm in ARMS:
        vmfb = work / f"{STEM}_{arm.name}.vmfb"
        # Every arm: constant evaluation JIT-compiles host code even when the
        # module itself has no llvm-cpu executable.
        cpu_flags = linker
        run(
            [str(args.rocket_compiler), "compile", f"--input={mlir}", f"--output={vmfb}",
             *arm.flags, *cpu_flags],
            env=env,
        )
        report = capture_both(
            [str(args.rocket_compiler), "audit", f"--input={mlir}", *arm.flags, *cpu_flags],
            env=env,
        )
        (work / f"{arm.name}.audit.txt").write_text(report)
        crossings[arm.name] = boundaries(report)
        problem = check_placement(arm, report)
        if problem:
            failures.append(f"{arm.name}: {problem}")
            print(f"{arm.name}: PLACEMENT {problem}", file=sys.stderr)
        built.append(arm)

    remote = args.remote_dir
    ssh_run(args.board, f"mkdir -p {shlex.quote(remote)}")
    staged = [args.board_runtime, *(imported / e["file"] for e in manifest),
              *(work / f"{STEM}_{a.name}.vmfb" for a in built)]
    run(["scp", "-q", *(str(p) for p in staged), f"{args.board}:{remote}/"])
    runtime = args.board_runtime.name
    gpu_uri = args.gpu_device_uri or discover_gpu_device(args.board, runtime, remote)
    print(f"GPU: {gpu_uri}")

    inputs = []
    for e in manifest:
        shape = "x".join(str(d) for d in e["shape"])
        dtype = {"float32": "f32", "float16": "f16"}[e["dtype"]]
        inputs.append(f"--input={shape}x{dtype}=@{e['file']}")

    def devices(arm: Arm) -> list[str]:
        topology = [f"--task_topology_cpu_ids={args.cpu_ids}"]
        # The GPU leads whenever it is there: the Vulkan HAL refuses another
        # driver's buffers, and the Rocket HAL and local-task take Vulkan's.
        return {
            "cpu": ["--device=local-task", *topology],
            "gpu": [f"--device={gpu_uri}"],
            "gpu+cpu": [f"--device={gpu_uri}", "--device=local-task", *topology],
            "npu+cpu": ["--device=rocket", "--device=local-task", *topology],
            "npu+gpu+cpu": [f"--device={gpu_uri}", "--device=rocket", "--device=local-task",
                            *topology],
        }[arm.devices]

    outputs: dict[str, np.ndarray] = {}
    walls: dict[str, list[float]] = {}
    for arm in built:
        out = f"{arm.name}.out.npy"
        command = [f"./{runtime}", f"--module={STEM}_{arm.name}.vmfb", f"--function={STEM}",
                   *devices(arm), *inputs, f"--output=@{out}"]
        script = f"cd {shlex.quote(remote)} && {command_text(command)} >/dev/null; echo __rc=$?"
        print(f"$ ssh {args.board} {script!r}", flush=True)
        done = subprocess.run(["ssh", args.board, script], capture_output=True, text=True)
        rc = next((int(l.split("=", 1)[1]) for l in done.stdout.splitlines() if l.startswith("__rc=")), 255)
        if rc != 0:
            failures.append(f"{arm.name}: did not run (exit {rc}): {done.stderr.strip()[:400]}")
            continue
        local = work / out
        run(["scp", "-q", f"{args.board}:{remote}/{out}", str(local)])
        outputs[arm.name] = np.load(local)
        times = []
        for _ in range(args.repeats):
            start = time.monotonic()
            subprocess.run(["ssh", args.board, f"cd {shlex.quote(remote)} && {command_text(command[:-1])} >/dev/null"],
                           check=True, capture_output=True)
            times.append((time.monotonic() - start) * 1000)
        walls[arm.name] = times

    def compare(a: str, b: str, reference: np.ndarray, other: np.ndarray, npu: bool) -> None:
        atol, rtol = (args.npu_atol, args.npu_rtol) if npu else (args.atol, args.rtol)
        err = float(np.abs(other.astype(np.float64) - reference).max())
        bad = int((~np.isclose(other, reference, atol=atol, rtol=rtol)).sum())
        verdict = "ok" if bad == 0 else "FAIL"
        print(f"  {a:12s} vs {b:12s} max|err| {err:.3g}  mismatches {bad}  "
              f"(atol {atol} rtol {rtol})  {verdict}")
        if bad:
            failures.append(f"{a} vs {b}: {bad} mismatches, max|err| {err:.3g}")

    print("\nresults:")
    for arm in built:
        if arm.name in outputs:
            compare(arm.name, "ort", oracle, outputs[arm.name], "npu" in arm.devices)
    for arm in built:
        if arm.devices in ("cpu", "gpu") or not arm.reference:
            continue
        if arm.name in outputs and arm.reference in outputs:
            compare(arm.name, arm.reference, outputs[arm.reference], outputs[arm.name], False)
    print("\ndevice boundaries, from the audit:")
    for name, text in crossings.items():
        print(f"  {name:12s} {text}")
    print("\nrough wall time per process (ms, unpinned, ssh round trip included):")
    for name, times in walls.items():
        print(f"  {name:12s} {' '.join(f'{t:.0f}' for t in times)}")
    if failures:
        print("\nFAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        sys.exit(1)
    print("\nall arms ran, placed as asked, and match")


if __name__ == "__main__":
    main()
