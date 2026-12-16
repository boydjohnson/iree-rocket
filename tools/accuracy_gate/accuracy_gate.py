#!/usr/bin/env python3
# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""ImageNet-1k accuracy gate for the quantized (and fp16) classifier paths.

Every earlier quantization result in this repo was calibrated and checked on
synthetic inputs against onnxruntime on the *same* quantized model: that tests
"do we match ORT", never "is the model still good". This measures top-1/top-5
on real ImageNet validation images, with real calibration, and splits the
loss so each part lands somewhere:

    arm       runs on   what it measures
    f32.ort   host      the baseline; checked against torchvision's own top-1
    V.ort     host      what quantization recipe V costs (ORT's int8 kernels)
    V.npu     board     what our lowering costs on top (ties away from zero,
                        the lossy skip, the quantized classifier)
    V.cpu     board     the same module compiled --no-offload: a second integer
                        implementation, so an NPU-only loss is visible even
                        where ORT itself disagrees

Stages (each skips work whose output already exists):

    prepare   download the validation split, choose disjoint eval and
              calibration subsets, write eval.f32 / calib.npy preprocessed
              with the weights' own torchvision transform
    quantize  build each variant's .onnx from the fp32 model
    ort       run every .onnx in onnxruntime on eval.f32 -> logits
    compile   import + rocket compile, NPU and --no-offload arms;
              for the `rc_*` variants, import the prepared model,
              `rocket calibrate` it and compile with
              --quantize-ranges (the documented int8 path)
    board     eval_classifier on the board for every compiled arm -> logits
    score     the table: accuracy, paired deltas with 95% intervals,
              agreement between arms

Logits are raw f32 files of N x 1000, written in eval order, so a prefix of
an interrupted run still scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))


def main_checkout() -> Path:
    """The main checkout, where `survey/` and the shared builds live.

    From a worktree, ROOT is the worktree, which has neither.
    """
    common = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return Path(common).parent if common else ROOT


MAIN = main_checkout()

import model_survey as survey  # noqa: E402  (board plumbing, reused as-is)
from imagenet_preprocess import describe, eval_transform, preprocess  # noqa: E402

DATASET = "ILSVRC/imagenet-1k"
IMAGE_SHAPE = (3, 224, 224)
CLASSES = 1000

# The stock ORT recipes the BYO survey measured, plus our own tool's.
VARIANTS: dict[str, dict] = {
    # The fp32 model compiled as-is: its NPU arm is the fp16 path (convs are
    # demoted per op), its CPU arm plain f32.
    "f32": {"kind": "source"},
    # The tool quantizes per channel by default since 2026-11-28; the
    # per-tensor variants pin the old behaviour so they stay what they measure.
    "ours": {"kind": "tool", "flags": ["--no-per-channel"]},
    "ours_cls": {"kind": "tool", "flags": ["--no-per-channel", "--quantize-classifier"]},
    "ours_skip_cls": {
        "kind": "tool",
        "flags": ["--no-per-channel", "--quantize-residual-skip", "--quantize-classifier"],
    },
    "ours_pc": {"kind": "tool", "flags": ["--per-channel"]},
    "ours_cls_pc": {"kind": "tool", "flags": ["--per-channel", "--quantize-classifier"]},
    "ours_skip_cls_pc": {
        "kind": "tool",
        "flags": ["--per-channel", "--quantize-residual-skip", "--quantize-classifier"],
    },
    "ort_qdq": {"kind": "ort", "per_channel": False},
    "ort_qdq_pc": {"kind": "ort", "per_channel": True},
    # The documented path (agent-docs/quantize-in-compiler-design.md, Phase
    # 2): tools/quantize_prepare.py, then `rocket calibrate` at its
    # default thread count and `compile --quantize-ranges`. The same recipe
    # as the `ours_*` variant named in "reference", calibrated by
    # onnxruntime's C API instead of from Python. There is no quantized
    # .onnx, so no ORT arm; score compares them with the reference's NPU arm.
    "rc_cls": {"kind": "compiler", "options": ["classifier"], "per_tensor": True, "reference": "ours_cls"},
    "rc_skip_cls": {
        "kind": "compiler", "options": ["residual-skip", "classifier"], "per_tensor": True,
        "reference": "ours_skip_cls",
    },
    "rc_cls_pc": {"kind": "compiler", "options": ["classifier"], "per_tensor": False, "reference": "ours_cls_pc"},
    "rc_skip_cls_pc": {
        "kind": "compiler", "options": ["residual-skip", "classifier"], "per_tensor": False,
        "reference": "ours_skip_cls_pc",
    },
}

MODELS: dict[str, dict] = {
    "resnet50": {
        "weights": "ResNet50_Weights.DEFAULT",
        # torchvision's published acc@1 / acc@5 for these weights (all 50000).
        "published": (80.858, 95.434),
        "onnx": MAIN / "survey/quant-byo-2026-11-27/resnet50.f32.onnx",
        "variants": [
            "f32", "ours", "ours_skip_cls", "ours_pc", "ours_skip_cls_pc", "ort_qdq", "ort_qdq_pc",
            "rc_skip_cls", "rc_skip_cls_pc",
        ],
    },
    "mobilenet_v2": {
        "weights": "MobileNet_V2_Weights.DEFAULT",
        "published": (72.154, 90.822),
        "onnx": MAIN / "survey/quant-byo-2026-11-27/mobilenet_v2.f32.onnx",
        "variants": [
            "f32", "ours", "ours_cls", "ours_pc", "ours_cls_pc", "ort_qdq", "ort_qdq_pc",
            "rc_cls", "rc_cls_pc",
        ],
    },
}

ARMS = {"npu": [], "cpu": ["--no-offload"]}


def image_bytes() -> int:
    return int(np.prod(IMAGE_SHAPE)) * 4


def eval_images(work: Path) -> np.ndarray:
    raw = np.memmap(work / "eval.f32", dtype=np.float32, mode="r")
    return raw.reshape(-1, *IMAGE_SHAPE)


def manifest(work: Path) -> dict:
    path = work / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `prepare` first")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# prepare


_TRANSFORM = None


def _init_worker(weights: str) -> None:
    global _TRANSFORM
    _TRANSFORM = eval_transform(weights)


def _decode(data: bytes) -> np.ndarray:
    import io

    from PIL import Image

    return preprocess(Image.open(io.BytesIO(data)), _TRANSFORM)


def stage_prepare(args: argparse.Namespace) -> None:
    import multiprocessing

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, snapshot_download

    work: Path = args.work
    work.mkdir(parents=True, exist_ok=True)
    if (work / "manifest.json").exists():
        print(f"{work}/manifest.json present, skipping prepare")
        return

    # --weights prepares a work dir for one other model's own transform (the
    # same calibration and evaluation images; int8-matmul-plan.md Phase 3).
    weights_list = {args.weights} if args.weights else {MODELS[m]["weights"] for m in MODELS}
    transforms = {w: describe(eval_transform(w)) for w in weights_list}
    if len(set(transforms.values())) != 1:
        # Every model shares eval.f32; a model with its own transform would
        # need its own copy, which nothing here builds yet.
        raise SystemExit(f"the models' transforms differ: {transforms}")
    weights = sorted(weights_list)[0]

    revision = HfApi().dataset_info(DATASET).sha
    print(f"downloading {DATASET}@{revision[:12]} validation split")
    local = Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=revision,
            allow_patterns=["data/validation-*.parquet", "classes.py"],
        )
    )
    shards = sorted((local / "data").glob("validation-*.parquet"))
    print(f"  {len(shards)} shard(s) in {local}")

    # Canonical order: shard order, then row order, fixed by the revision.
    paths: list[str] = []
    labels: list[int] = []
    for shard in shards:
        table = pq.read_table(shard, columns=["image", "label"])
        paths += [row["path"] for row in table.column("image").to_pylist()]
        labels += table.column("label").to_pylist()
        del table
    total = len(labels)
    print(f"  {total} validation images")

    # Calibration: every 50th image, so it spans the split; evaluation: an
    # even stride over everything else. Disjoint by construction.
    calib_pool = [i for i in range(total) if i % 50 == 25]
    calib = calib_pool[: args.calib_count]
    rest = [i for i in range(total) if i % 50 != 25]
    stride = max(1, len(rest) // args.eval_count)
    chosen = rest[::stride][: args.eval_count]
    wanted = {i: ("eval", k) for k, i in enumerate(chosen)}
    wanted.update({i: ("calib", k) for k, i in enumerate(calib)})

    # Headerless f32, the layout the board runner maps.
    eval_out = np.memmap(
        work / "eval.f32.tmp", mode="w+", dtype=np.float32,
        shape=(len(chosen), *IMAGE_SHAPE),
    )
    calib_out = np.zeros((len(calib), *IMAGE_SHAPE), dtype=np.float32)

    index = 0
    done = 0
    with multiprocessing.Pool(args.jobs, _init_worker, (weights,)) as pool:
        for shard in shards:
            table = pq.read_table(shard, columns=["image"])
            images = table.column("image").to_pylist()
            del table
            picks = [
                (index + r, img["bytes"])
                for r, img in enumerate(images)
                if (index + r) in wanted
            ]
            index += len(images)
            del images
            for (global_index, _), array in zip(
                picks, pool.imap(_decode, [b for _, b in picks], chunksize=16)
            ):
                which, k = wanted[global_index]
                (eval_out if which == "eval" else calib_out)[k] = array
                done += 1
            print(f"  {done}/{len(wanted)} preprocessed", flush=True)

    eval_out.flush()
    del eval_out
    (work / "eval.f32.tmp").rename(work / "eval.f32")
    np.save(work / "calib.npy", calib_out)
    np.save(work / "eval.labels.npy", np.asarray([labels[i] for i in chosen], np.int64))
    (work / "eval.paths.txt").write_text("".join(paths[i] + "\n" for i in chosen))
    (work / "calib.paths.txt").write_text("".join(paths[i] + "\n" for i in calib))
    (work / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "revision": revision,
                "split": "validation",
                "total": total,
                "eval_count": len(chosen),
                "eval_stride": stride,
                "calib_count": len(calib),
                "calib_rule": "index % 50 == 25, first calib_count",
                "transform": transforms[weights],
                "image_shape": list(IMAGE_SHAPE),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(chosen)} eval and {len(calib)} calibration images to {work}")


# --------------------------------------------------------------------------
# quantize


def onnx_path(work: Path, model: str, variant: str) -> Path:
    if VARIANTS[variant]["kind"] == "compiler":
        # Every compiler variant quantizes the one prepared float model.
        return work / model / f"{model}.prepared.onnx"
    return work / model / f"{model}.{variant}.onnx"


def calib_dir(work: Path) -> Path:
    """calib.npy as one .npy per image, for `rocket calibrate`."""
    return work / "calib"


def ranges_path(work: Path, model: str, variant: str) -> Path:
    # The tap list depends on the options, not on per-tensor vs per-channel,
    # so variants that differ only there share one file.
    options = "_".join(o.replace("-", "_") for o in VARIANTS[variant]["options"]) or "none"
    return work / model / f"{model}.{options}.ranges.json"


def quantize_flags(variant: str) -> list[str]:
    spec = VARIANTS[variant]
    flags = [f"--quantize-{o}" for o in spec["options"]]
    return flags + (["--quantize-per-tensor"] if spec["per_tensor"] else [])


def quantize_ort(source: Path, out: Path, calib: np.ndarray, per_channel: bool) -> None:
    """ORT's `quantize_static` with every default, as the BYO survey ran it."""
    import onnx
    from onnxruntime.quantization import quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from quantize_onnx_int8 import ArrayCalibrationReader, pin_batch

    pinned = out.parent / f".{out.stem}.pinned.onnx"
    prepared = out.parent / f".{out.stem}.prepared.onnx"
    model = pin_batch(onnx.load(source))
    onnx.save(model, pinned)
    quant_pre_process(str(pinned), str(prepared), skip_symbolic_shape=False)
    quantize_static(
        str(prepared),
        str(out),
        ArrayCalibrationReader(model.graph.input[0].name, calib),
        per_channel=per_channel,
    )
    pinned.unlink(missing_ok=True)
    prepared.unlink(missing_ok=True)


def stage_quantize(args: argparse.Namespace) -> None:
    import onnx

    from quantize_onnx_int8 import pin_batch

    work: Path = args.work
    calib_path = work / "calib.npy"
    calib = np.load(calib_path)
    wanted = {v for m in args.models for v in variants_for(args, m)}
    if any(VARIANTS[v]["kind"] == "compiler" for v in wanted) and not calib_dir(work).exists():
        from quantize_prepare import write_samples

        write_samples(calib, [1, *IMAGE_SHAPE], calib_dir(work), "npy", calib_path.name)
    for model in args.models:
        spec = MODELS[model]
        (work / model).mkdir(parents=True, exist_ok=True)
        for variant in variants_for(args, model):
            out = onnx_path(work, model, variant)
            if out.exists():
                print(f"  {out.name} present, skipping")
                continue
            kind = VARIANTS[variant]["kind"]
            print(f"== {model} {variant} ({kind})", flush=True)
            if kind == "compiler":
                from quantize_prepare import prepare

                prepare(spec["onnx"], out)
            elif kind == "source":
                onnx.save(pin_batch(onnx.load(spec["onnx"])), out)
            elif kind == "ort":
                quantize_ort(spec["onnx"], out, calib, VARIANTS[variant]["per_channel"])
            else:
                log = out.with_suffix(".quantize.log")
                with log.open("w") as handle:
                    subprocess.run(
                        [
                            sys.executable,
                            str(TOOLS / "quantize_onnx_int8.py"),
                            "--input", str(spec["onnx"]),
                            "--output", str(out),
                            "--calibration-npy", str(calib_path),
                            *VARIANTS[variant]["flags"],
                        ],
                        check=True, stdout=handle, stderr=subprocess.STDOUT,
                    )


def variants_for(args: argparse.Namespace, model: str) -> list[str]:
    allowed = MODELS[model]["variants"]
    if not args.variants:
        return allowed
    return [v for v in args.variants if v in allowed]


# --------------------------------------------------------------------------
# ort


def logits_path(work: Path, model: str, variant: str, arm: str) -> Path:
    return work / model / f"{model}.{variant}.{arm}.logits.f32"


def stage_ort(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    work: Path = args.work
    images = eval_images(work)
    count = len(images) if args.count is None else min(args.count, len(images))
    for model in args.models:
        for variant in variants_for(args, model):
            if VARIANTS[variant]["kind"] == "compiler":
                continue  # no quantized .onnx to run
            out = logits_path(work, model, variant, "ort")
            if out.exists() and out.stat().st_size == count * CLASSES * 4:
                print(f"  {out.name} present, skipping")
                continue
            options = ort.SessionOptions()
            options.intra_op_num_threads = args.threads
            session = ort.InferenceSession(
                str(onnx_path(work, model, variant)), options,
                providers=["CPUExecutionProvider"],
            )
            name = session.get_inputs()[0].name
            print(f"== {model} {variant} in onnxruntime, {count} image(s)", flush=True)
            with out.open("wb") as handle:
                for i in range(count):
                    (logits,) = session.run(None, {name: images[i : i + 1]})[:1]
                    handle.write(np.asarray(logits, np.float32).reshape(-1).tobytes())
                    if (i + 1) % 1000 == 0:
                        print(f"  {i + 1}/{count}", flush=True)


# --------------------------------------------------------------------------
# compile


def vmfb_path(work: Path, model: str, variant: str, arm: str) -> Path:
    return work / model / f"{model}.{variant}.{arm}.vmfb"


def stage_compile(args: argparse.Namespace) -> None:
    work: Path = args.work
    for model in args.models:
        for variant in variants_for(args, model):
            source = onnx_path(work, model, variant)
            mlir = source.with_suffix(".mlir")
            if not mlir.exists():
                survey.run(
                    [
                        sys.executable, str(TOOLS / "import_onnx.py"), str(source),
                        "--out-dir", str(source.parent), "--skip-oracle",
                    ]
                )
            quantize: list[str] = []
            if VARIANTS[variant]["kind"] == "compiler":
                ranges = ranges_path(work, model, variant)
                if not ranges.exists():
                    calibrate(args, mlir, source, ranges, VARIANTS[variant]["options"])
                quantize = ["--quantize-ranges", str(ranges), *quantize_flags(variant)]
            for arm, flags in ARMS.items():
                vmfb = vmfb_path(work, model, variant, arm)
                if vmfb.exists():
                    print(f"  {vmfb.name} present, skipping")
                    continue
                log = vmfb.with_suffix(".log")
                command = [
                    str(args.rocket), "compile", str(mlir),
                    "--iree-compiler-lib", str(args.compiler_lib),
                    "--transform-spec", str(args.transform_spec),
                    "--output", str(vmfb),
                    "--llvmcpu-target-triple", "aarch64-linux-gnu",
                    "--report-json", str(vmfb.with_suffix(".report.json")),
                    *quantize, *flags, *args.compiler_flag,
                ]
                print(f"  $ {survey.command_text(command)}", flush=True)
                with log.open("w") as handle:
                    code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
                if code != 0:
                    vmfb.unlink(missing_ok=True)
                    print(f"  FAILED ({code}), see {log}", flush=True)


def calibrate(args: argparse.Namespace, mlir: Path, prepared: Path, out: Path, options: list[str]) -> None:
    """`rocket calibrate` at its default (1-thread) setting."""
    from quantize_prepare import onnxruntime_library

    lib = args.onnxruntime_lib or onnxruntime_library()
    if lib is None:
        raise SystemExit("no libonnxruntime.so: pass --onnxruntime-lib")
    command = [
        str(args.rocket), "calibrate", str(mlir),
        "--iree-compiler-lib", str(args.compiler_lib),
        "--onnxruntime-lib", str(lib),
        "--onnx", str(prepared),
        "--calibration-inputs", str(calib_dir(args.work)),
        "--output", str(out),
        *(f"--quantize-{o}" for o in options),
    ]
    print(f"  $ {survey.command_text(command)}", flush=True)
    subprocess.run(command, check=True)


# --------------------------------------------------------------------------
# board


def stage_board(args: argparse.Namespace) -> None:
    work: Path = args.work
    host, remote = args.host, survey.remote_path(args.remote_dir)
    runner = args.runner
    payload = [runner, args.runtime_lib, work / "eval.f32"]
    jobs = []
    for model in args.models:
        for variant in variants_for(args, model):
            for arm in args.arms:
                vmfb = vmfb_path(work, model, variant, arm)
                if vmfb.exists():
                    payload.append(vmfb)
                    jobs.append((model, variant, arm, vmfb))
    survey.sync(host, remote, payload)

    total = manifest(work)["eval_count"]
    dims = "1x" + "x".join(str(d) for d in IMAGE_SHAPE)
    for model, variant, arm, vmfb in jobs:
        # The --no-offload arms run 10-50x slower than the NPU ones, so they
        # get a shorter prefix; scoring compares any two arms on the images
        # both ran.
        limit = args.cpu_count if arm == "cpu" else args.count
        count = total if limit is None else min(limit, total)
        out = logits_path(work, model, variant, arm)
        if out.exists() and out.stat().st_size == count * CLASSES * 4:
            print(f"  {out.name} present, skipping")
            continue
        survey.wait_for_quiet_npu(host)
        name = out.name
        times = f"{model}.{variant}.{arm}.times.u64"
        command = [
            f"./{runner.name}",
            *(["--cpu-only"] if arm == "cpu" else []),
            f"--cpu-ids={args.cpu_ids}",
            f"--count={count}",
            vmfb.name, "module.main_graph", "eval.f32", dims, name, times,
        ]
        remote_command = f"cd {shlex.quote(remote)} && chmod +x {runner.name} && " + survey.command_text(command)
        print(f"== {model} {variant} {arm}", flush=True)
        code, text = survey.capture_both(["ssh", host, remote_command])
        print("  " + text.strip().replace("\n", "\n  ")[-1500:], flush=True)
        # Fetch whatever was written, even on failure: a prefix still scores.
        for remote_name, local in ((name, out), (times, out.with_name(times))):
            subprocess.run(["scp", "-q", f"{host}:{remote}/{remote_name}", str(local)], check=False)
        if code != 0:
            print(f"  FAILED ({code}); {out.name} holds the prefix that ran", flush=True)


# --------------------------------------------------------------------------
# score


def load_logits(path: Path, limit: int) -> np.ndarray | None:
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.float32)
    rows = min(len(data) // CLASSES, limit)
    return data[: rows * CLASSES].reshape(rows, CLASSES)


def paired(a_right: np.ndarray, b_right: np.ndarray) -> tuple[float, float, int, int]:
    """b minus a in percentage points, its 95% half-width, and the flips."""
    n = len(a_right)
    lost = int(np.sum(a_right & ~b_right))
    gained = int(np.sum(~a_right & b_right))
    delta = (gained - lost) / n
    var = ((gained + lost) / n - delta**2) / n
    return 100 * delta, 100 * 1.96 * math.sqrt(max(var, 0.0)), lost, gained


def stage_score(args: argparse.Namespace) -> None:
    work: Path = args.work
    labels = np.load(work / "eval.labels.npy")
    report: dict = {"manifest": manifest(work), "models": {}}
    lines: list[str] = []
    for model in args.models:
        spec = MODELS[model]
        arms: dict[str, np.ndarray] = {}
        for variant in variants_for(args, model):
            for arm in ("ort", "npu", "cpu"):
                logits = load_logits(logits_path(work, model, variant, arm), len(labels))
                if logits is not None and len(logits):
                    arms[f"{variant}.{arm}"] = logits
        if not arms:
            continue
        # Each arm keeps its own length (the CPU arms run a shorter prefix);
        # a comparison between two arms uses the images both ran.
        top1 = {k: v.argmax(1) for k, v in arms.items()}
        top5 = {k: np.argsort(-v, axis=1)[:, :5] for k, v in arms.items()}
        right = {k: top1[k] == labels[: len(top1[k])] for k in arms}

        def pair(a: str, b: str) -> tuple[float, float, int, int, float, int]:
            m = min(len(top1[a]), len(top1[b]))
            d, h, lost, gained = paired(right[a][:m], right[b][:m])
            agree = 100 * float(np.mean(top1[a][:m] == top1[b][:m]))
            return d, h, lost, gained, agree, m

        lines.append(f"\n## {model} (torchvision publishes "
                     f"{spec['published'][0]:.2f} / {spec['published'][1]:.2f} on all 50000)\n")
        lines.append("| arm | N | top-1 | top-5 | vs f32.ort (pp, 95%) | vs own .ort (pp, 95%) | top-1 agree w/ own .ort | agree w/ own .cpu (N) | vs reference (pp, 95%; agree; logits equal) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        rows = {}
        for key in arms:
            variant, arm = key.rsplit(".", 1)
            n = len(top1[key])
            y = labels[:n]
            acc1 = 100 * right[key].mean()
            acc5 = 100 * float(np.mean((top5[key] == y[:, None]).any(1)))
            row = {"n": n, "top1": acc1, "top5": acc5}
            cells = [key, str(n), f"{acc1:.2f}", f"{acc5:.2f}"]
            if "f32.ort" in right and key != "f32.ort":
                d, h, lost, gained, _, m = pair("f32.ort", key)
                row["vs_f32"] = {"n": m, "pp": d, "ci95": h, "lost": lost, "gained": gained}
                cells.append(f"{d:+.2f} ± {h:.2f} (-{lost}/+{gained})")
            else:
                cells.append("")
            own = f"{variant}.ort"
            if arm != "ort" and own in right:
                d, h, lost, gained, agree, m = pair(own, key)
                row["vs_own_ort"] = {"n": m, "pp": d, "ci95": h, "lost": lost, "gained": gained, "agree": agree}
                cells += [f"{d:+.2f} ± {h:.2f}", f"{agree:.2f}%"]
            else:
                cells += ["", ""]
            cpu = f"{variant}.cpu"
            if arm == "npu" and cpu in top1:
                _, _, _, _, agree, m = pair(cpu, key)
                row["agree_cpu"] = {"n": m, "agree": agree}
                cells.append(f"{agree:.2f}% ({m})")
            else:
                cells.append("")
            ref = f"{VARIANTS[variant].get('reference')}.{arm}"
            if ref in right:
                d, h, lost, gained, agree, m = pair(ref, key)
                same = int(np.sum(np.all(
                    arms[ref][:m].view(np.uint32) == arms[key][:m].view(np.uint32), axis=1)))
                row["vs_reference"] = {
                    "reference": ref, "n": m, "pp": d, "ci95": h, "lost": lost, "gained": gained,
                    "agree": agree, "logits_equal": same,
                }
                cells.append(f"{ref}: {d:+.2f} ± {h:.2f} (-{lost}/+{gained}); {agree:.2f}%; {same}/{m}")
            else:
                cells.append("")
            times = logits_path(work, model, variant, arm).with_name(f"{model}.{variant}.{arm}.times.u64")
            if times.exists():
                t = np.fromfile(times, dtype=np.uint64)
                if len(t):
                    row["median_ms"] = float(np.median(t)) / 1e6
            rows[key] = row
            lines.append("| " + " | ".join(cells) + " |")
        report["models"][model] = {"arms": rows}

    text = "\n".join(lines) + "\n"
    print(text)
    (work / "score.md").write_text(text)
    (work / "score.json").write_text(json.dumps(report, indent=2) + "\n")


# --------------------------------------------------------------------------


def main() -> None:
    scratch = Path(os.environ.get("ACCURACY_GATE_WORK", MAIN / "survey/accuracy-gate"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["prepare", "quantize", "ort", "compile", "board", "score", "all"])
    parser.add_argument("--work", type=Path, default=scratch)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS))
    parser.add_argument("--count", type=int, help="score/run only the first N eval images")
    # prepare
    parser.add_argument("--eval-count", type=int, default=10000)
    parser.add_argument("--calib-count", type=int, default=500)
    parser.add_argument("--weights", metavar="ENUM.MEMBER|timm:MODEL",
                        help="prepare: preprocess with these torchvision weights' transform "
                        "instead of the gate's models' (e.g. ViT_B_16_Weights.DEFAULT), "
                        "or a timm model's own (timm:mobilenetv1_100.ra4_e3600_r224_in1k), "
                        "into a work dir of its own")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    # ort
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    # compile
    parser.add_argument("--rocket", type=Path, default=ROOT / "tools/rocket",
                        help="the `rocket` command (default: this checkout's, with the "
                        "extension cargo built)")
    parser.add_argument("--compiler-lib", type=Path, default=MAIN / "iree-build/build/lib/libIREECompiler.so")
    parser.add_argument("--transform-spec", type=Path,
                        default=ROOT / "rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir")
    parser.add_argument("--onnxruntime-lib", type=Path,
                        help="libonnxruntime.so for the rc_* variants' calibrate "
                        "(default: this Python's onnxruntime)")
    parser.add_argument("--compiler-flag", action="append", default=[],
                        help="extra `rocket compile` flag, e.g. "
                        "--iree-flag=--iree-llvmcpu-embedded-linker-path=...; repeatable")
    # board
    parser.add_argument("--host", default="orangepi")
    parser.add_argument("--remote-dir", default="~/acc-gate")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--cpu-ids", default="4-7")
    parser.add_argument("--cpu-count", type=int, default=2000,
                        help="eval images for the --no-offload arms (default 2000)")
    parser.add_argument("--runner", type=Path, help="aarch64 eval_classifier")
    parser.add_argument("--runtime-lib", type=Path, help="aarch64 libiree_rocket_runtime.so.314")
    args = parser.parse_args()

    stages = ["prepare", "quantize", "ort", "compile", "board", "score"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "board" and not (args.runner and args.runtime_lib):
            raise SystemExit("board needs --runner and --runtime-lib")
        globals()[f"stage_{stage}"](args)


if __name__ == "__main__":
    main()
