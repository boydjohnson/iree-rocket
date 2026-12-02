#!/usr/bin/env python3
# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Prepare a float ONNX model for int8 quantization inside rocket-compiler.

This is the Python step that stays when rocket-compiler quantizes
(agent-docs/quantize-in-compiler-design.md). It does two jobs, and does not
quantize anything:

  1. **The prepared model.** It pins the batch to 1, then runs onnxruntime's
     `quant_pre_process` (symbolic shape inference and ORT's basic graph
     optimizations). That is the model you import, calibrate and compile.
     `tools/onnx_prepare.py` does it, the same helper
     `tools/import_onnx.py --for-int8` calls, so both write the same bytes.
     The output is byte-identical to what
     `tools/quantize_onnx_int8.py --keep-prepared` writes, so ranges and
     modules made from it match the Python-quantized reference.

  2. **The calibration inputs**, written as one `.npy` per sample for
     `rocket-compiler calibrate --calibration-inputs`. The sources are:
     - a directory of images, preprocessed with a torchvision weights enum's
       own eval transform (`--torchvision-weights`, the transform
       `tools/imagenet_preprocess.py` shares with the accuracy gate);
     - an already-preprocessed `[N, ...]` array (`--calibration-npy`);
     - random inputs (`--synthetic-calibration`), for bring-up only.
     Any other preprocessing can write the `.npy` files itself: one float32
     sample per file, of the model's input shape, read in name order.
     Without `--input`/`--output` it writes only these, for `rocket-compiler
     compile --data-type int8 --calibration-file` on an
     `import_onnx.py --for-int8` import, which prepares the model itself:

    tools/quantize_prepare.py --calibration-dir images/ \\
      --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out m/calib
    tools/import_onnx.py m.f32.onnx --out-dir m --for-int8
    rocket-compiler compile --input m/m.f32.mlir --output m.int8.vmfb \\
      --data-type int8 --calibration-file m/calib --llvmcpu-target-triple aarch64-linux-gnu

The whole recipe with calibration as its own step:

    tools/quantize_prepare.py --input m.f32.onnx --output m/m.prepared.onnx \\
      --calibration-dir images/ --torchvision-weights ResNet50_Weights.DEFAULT \\
      --calibration-out m/calib
    tools/import_onnx.py m/m.prepared.onnx --out-dir m --skip-oracle
    rocket-compiler calibrate --input m/m.prepared.mlir --onnx m/m.prepared.onnx \\
      --calibration-inputs m/calib --output m/m.ranges.json
    rocket-compiler compile --input m/m.prepared.mlir --quantize-ranges m/m.ranges.json \\
      --output m.int8.vmfb --llvmcpu-target-triple aarch64-linux-gnu

`calibrate` loads onnxruntime's C library. This tool prints where this
Python's copy is, for `--onnxruntime-lib` or `$ORT_DYLIB_PATH`.

Needs onnx, onnxruntime and numpy; `--calibration-dir` also needs Pillow and
torchvision.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The model half lives in onnx_prepare, which import_onnx.py --for-int8 shares.
from onnx_prepare import pin_batch, prepare  # noqa: E402,F401


# What `rocket-quantize-prepare --help` shows. The module docstring above is
# the developer's account; this is the user's.
HELP_USAGE = """%(prog)s [-h] [--calibration-out DIR]
       [--calibration-dir IMAGES | --calibration-npy ARRAY |
        --calibration-text FILE | --synthetic-calibration N]
       [--calibration-count N] [--torchvision-weights ENUM.MEMBER]
       [--tokenizer NAME] [--sequence-length N]
       [--input INPUT] [--output OUTPUT] [--print-onnxruntime-lib]"""

HELP_DESCRIPTION = """\
Write the calibration samples that `rocket-compiler compile --data-type int8
--calibration-file DIR` reads. It does not quantize anything: rocket-compiler
does that, from these samples.

Calibration needs a few hundred representative inputs, preprocessed exactly as
the model expects. Pick one source:
  --calibration-dir      a directory of images, preprocessed with a
                         torchvision model's eval transform
                         (--torchvision-weights; needs pillow, torchvision)
  --calibration-text     one sample per line, tokenized for a transformer's
                         integer inputs (--tokenizer, --sequence-length;
                         needs transformers)
  --calibration-npy      an array you already preprocessed
  --synthetic-calibration  random inputs, for bring-up only: the model runs,
                         but its accuracy means nothing
Each sample is one .npy in --calibration-out, or one .npz holding every array
the tokenizer returns. For any other preprocessing, write the .npy files
yourself: one float32 sample per file, in the model's input shape, read in
name order.

--input and --output also write the prepared model (batch pinned to 1,
onnxruntime's quant_pre_process applied). You need it only to calibrate as a
separate step with `rocket-compiler calibrate`; `rocket-import-onnx
--for-int8` prepares the model itself, to the same bytes.
"""

HELP_EPILOG = """\
examples:
  # images, for a torchvision classifier
  rocket-quantize-prepare --calibration-dir images/ \\
      --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out m/calib
  rocket-import-onnx m.f32.onnx --out-dir m --for-int8
  rocket-compiler compile --input m/m.f32.mlir --output m.int8.vmfb \\
      --data-type int8 --calibration-file m/calib

  # text, for a BERT-style model imported at sequence length 128
  rocket-quantize-prepare --calibration-text sentences.txt \\
      --tokenizer google-bert/bert-base-uncased --sequence-length 128 \\
      --calibration-out bert/calib

  # calibration as its own step
  rocket-quantize-prepare --input m.f32.onnx --output m/m.prepared.onnx \\
      --calibration-dir images/ --torchvision-weights ResNet50_Weights.DEFAULT \\
      --calibration-out m/calib
  rocket-import-onnx m/m.prepared.onnx --out-dir m --skip-oracle
  rocket-compiler calibrate --input m/m.prepared.mlir --onnx m/m.prepared.onnx \\
      --calibration-inputs m/calib --output m/m.ranges.json
  rocket-compiler compile --input m/m.prepared.mlir \\
      --quantize-ranges m/m.ranges.json --output m.int8.vmfb
"""

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def input_shape(model: onnx.ModelProto) -> tuple[str, list[int]]:
    initializers = {init.name for init in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in initializers]
    if len(inputs) != 1:
        raise SystemExit(
            f"the model has {len(inputs)} inputs; rocket-compiler calibrate "
            "takes single-input models only"
        )
    value = inputs[0]
    if value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise SystemExit(f"input {value.name} is not float32")
    return value.name, [d.dim_value for d in value.type.tensor_type.shape.dim]


def image_samples(directory: Path, count: int, weights: str) -> np.ndarray:
    from PIL import Image

    from imagenet_preprocess import describe, preprocess, torchvision_transform

    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"no images found under {directory}")
    paths = paths[:count]
    transform = torchvision_transform(weights)
    print(f"preprocessing {len(paths)} image(s) from {directory} as {weights}: {describe(transform)}")
    return np.stack([preprocess(Image.open(p), transform) for p in paths])


def synthetic_samples(count: int, shape: list[int]) -> np.ndarray:
    """Standard-normal inputs: a model that runs, with meaningless accuracy."""
    rng = np.random.default_rng(20260830)
    return rng.standard_normal((count, *shape[1:])).astype(np.float32)


def refuse_stale(out: Path) -> None:
    stale = sorted([*out.glob("*.npy"), *out.glob("*.npz")]) if out.is_dir() else []
    if stale:
        raise SystemExit(f"{out} already holds {len(stale)} .npy/.npz file(s); calibrate reads them all")


# The manifest `rocket-compiler` reads beside the `.npy` files to record where
# its calibration inputs came from (`calibration_source` in the ranges file;
# agent-docs/compile-issues.md issue 7). Its name and `source` values are the
# contract: `images`, `npy` or `synthetic`.
MANIFEST = "calibration.json"


def write_samples(
    samples: np.ndarray, shape: list[int], out: Path, source: str, detail: str
) -> None:
    if list(samples.shape[1:]) != shape[1:]:
        raise SystemExit(
            f"calibration samples are {list(samples.shape[1:])} per sample; "
            f"the model's input is {shape}"
        )
    refuse_stale(out)
    out.mkdir(parents=True, exist_ok=True)
    width = max(5, len(str(len(samples) - 1)))
    for i in range(len(samples)):
        np.save(out / f"calib_{i:0{width}d}.npy", samples[i : i + 1].astype(np.float32))
    manifest = {"version": 1, "source": source, "detail": detail, "count": len(samples)}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(samples)} calibration input(s) to {out} ({source})")


def write_text_samples(text: Path, tokenizer_name: str, length: int, count: int, out: Path) -> None:
    """One `.npz` per line of |text|: what |tokenizer_name| returns for it,
    padded and truncated to |length|, every array int64 `[1, length]`, named
    as the tokenizer names it (`numpy.savez`, which `calibrate` reads by
    model input name)."""
    from transformers import AutoTokenizer

    lines = [line.strip() for line in text.read_text(encoding="utf-8").splitlines() if line.strip()][:count]
    if not lines:
        raise SystemExit(f"{text}: no non-empty lines")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    # Without its vocabulary files (a cache holding only the model, read
    # offline), transformers builds a tokenizer of just the special tokens,
    # which turns every word into [UNK] without a warning.
    if len(tokenizer) < 1000:
        raise SystemExit(
            f"tokenizer {tokenizer_name!r} has only {len(tokenizer)} tokens: its vocabulary files are "
            "probably missing from the Hugging Face cache (HF_HUB_OFFLINE set?), and every word "
            "would calibrate as [UNK]. Fetch them once online."
        )
    refuse_stale(out)
    out.mkdir(parents=True, exist_ok=True)
    width = max(5, len(str(len(lines) - 1)))
    for i, line in enumerate(lines):
        encoded = tokenizer(line, padding="max_length", truncation=True, max_length=length, return_tensors="np")
        arrays = {name: np.asarray(value, dtype=np.int64) for name, value in encoded.items()}
        np.savez(out / f"calib_{i:0{width}d}.npz", **arrays)
    manifest = {"version": 1, "source": "text", "detail": tokenizer_name, "count": len(lines)}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(lines)} calibration input(s) to {out} (text: {tokenizer_name}, {sorted(arrays)})")


def onnxruntime_library() -> Path | None:
    import onnxruntime

    capi = Path(onnxruntime.__file__).resolve().parent / "capi"
    found = sorted(capi.glob("libonnxruntime.so*"))
    return found[-1] if found else None


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rocket-quantize-prepare",
        # Written out because Python 3.13 changed how argparse wraps the
        # mutually exclusive sources, and docs/cli must not depend on that.
        usage=HELP_USAGE,
        description=HELP_DESCRIPTION,
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    samples = parser.add_argument_group("calibration samples")
    samples.add_argument(
        "--calibration-out",
        type=Path,
        metavar="DIR",
        help="write the calibration samples here, for `compile --calibration-file DIR` "
        "or `calibrate --calibration-inputs DIR`",
    )
    source = samples.add_mutually_exclusive_group()
    source.add_argument("--calibration-dir", type=Path, metavar="IMAGES", help="a directory of calibration images")
    source.add_argument(
        "--calibration-npy",
        type=Path,
        metavar="ARRAY",
        help="an already-preprocessed float32 .npy array, [N, ...the input's dims "
        "without the batch]",
    )
    source.add_argument(
        "--calibration-text",
        type=Path,
        metavar="FILE",
        help="a text file, one sample per non-empty line, tokenized with --tokenizer "
        "into one .npz per sample (input_ids, attention_mask, ...)",
    )
    source.add_argument(
        "--synthetic-calibration",
        type=int,
        metavar="N",
        help="N random inputs, shaped from --input's model; for bring-up only, never "
        "for judging accuracy",
    )
    samples.add_argument(
        "--calibration-count",
        type=int,
        default=500,
        metavar="N",
        help="with --calibration-dir or --calibration-text: use the first N images or lines (default 500)",
    )
    images = parser.add_argument_group("image samples")
    images.add_argument(
        "--torchvision-weights",
        metavar="ENUM.MEMBER",
        help="with --calibration-dir: preprocess with these weights' eval transform, "
        "e.g. ResNet50_Weights.DEFAULT",
    )
    text = parser.add_argument_group("text samples")
    text.add_argument(
        "--tokenizer",
        metavar="NAME",
        help="with --calibration-text: a Hugging Face tokenizer, e.g. google-bert/bert-base-uncased",
    )
    text.add_argument(
        "--sequence-length",
        type=int,
        metavar="N",
        help="with --calibration-text: pad and truncate every sample to N tokens, the length "
        "the model was exported or imported at",
    )
    prepared = parser.add_argument_group("the prepared model, for calibrating as its own step")
    prepared.add_argument("--input", type=Path, help="the float32 .onnx model to prepare")
    prepared.add_argument("--output", type=Path, help="the prepared .onnx to write")
    parser.add_argument(
        "--print-onnxruntime-lib",
        action="store_true",
        help="print this Python's libonnxruntime.so and exit; rocket-compiler finds it "
        "on its own, so this is for a rocket-compiler from outside the wheel "
        "(--onnxruntime-lib or $ORT_DYLIB_PATH)",
    )
    args = parser.parse_args()

    if args.print_onnxruntime_lib:
        lib = onnxruntime_library()
        if lib is None:
            raise SystemExit("this onnxruntime has no libonnxruntime.so under capi/")
        print(lib)
        return
    inputs_only = not (args.input or args.output)
    if inputs_only and not args.calibration_out:
        parser.error("--input and --output are required, unless --calibration-out only writes the calibration inputs")
    if bool(args.input) != bool(args.output):
        parser.error("--input and --output go together")
    if inputs_only and args.synthetic_calibration:
        parser.error("--synthetic-calibration takes its shape from the model: pass --input and --output")
    has_source = args.calibration_dir or args.calibration_npy or args.synthetic_calibration or args.calibration_text
    if args.calibration_text and not (args.tokenizer and args.sequence_length):
        parser.error("--calibration-text needs --tokenizer and --sequence-length")
    if bool(args.calibration_out) != bool(has_source):
        parser.error("--calibration-out goes with one of --calibration-dir, --calibration-npy, --synthetic-calibration")
    if args.calibration_dir and not args.torchvision_weights:
        parser.error(
            "--calibration-dir needs --torchvision-weights; for any other preprocessing, "
            "write the .npy files yourself or pass --calibration-npy"
        )

    if args.calibration_out:
        refuse_stale(args.calibration_out)
    shape = None
    if not inputs_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"pinning batch to 1 and running quant_pre_process: {args.input} -> {args.output}")
        model = prepare(args.input, args.output)
        name, shape = input_shape(model)
        print(f"input {name}: {shape}")

    if args.calibration_out and args.calibration_text:
        write_text_samples(
            args.calibration_text, args.tokenizer, args.sequence_length, args.calibration_count, args.calibration_out
        )
    elif args.calibration_out:
        if args.calibration_dir:
            samples = image_samples(args.calibration_dir, args.calibration_count, args.torchvision_weights)
            source, detail = "images", args.torchvision_weights
        elif args.calibration_npy:
            samples = np.load(args.calibration_npy)
            print(f"{len(samples)} sample(s) from {args.calibration_npy}")
            source, detail = "npy", args.calibration_npy.name
        else:
            samples = synthetic_samples(args.synthetic_calibration, shape)
            source, detail = "synthetic", "random inputs; accuracy is meaningless"
            print(
                f"WARNING: {len(samples)} RANDOM calibration inputs. The model will run, "
                "but its accuracy is meaningless.",
                file=sys.stderr,
            )
        # Without a model (`import_onnx.py --for-int8` prepares it), each
        # sample's shape is its own; `compile --calibration-file` checks it
        # against the model input.
        write_samples(samples, shape or [1, *samples.shape[1:]], args.calibration_out, source, detail)

    lib = onnxruntime_library()
    if lib is not None:
        print(f"onnxruntime library for calibrate: {lib}")


if __name__ == "__main__":
    main()
