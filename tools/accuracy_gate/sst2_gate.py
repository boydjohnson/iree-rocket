#!/usr/bin/env python3
# Copyright 2026 The iree-rocket Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""SST-2 accuracy gate for transformer int8 (agent-docs/int8-matmul-plan.md,
Phase 2): BERT-base fine-tuned on SST-2 (`tools/export_onnx.py
bert_base_sst2`), scored on SST-2's 872 validation sentences.

Arms: f32 onnxruntime; onnxruntime's own int8 (`quantize_static` QDQ, S8S8,
per-channel, MatMul and Gemm, calibrated on the same samples ours is); and
any compiled module run on the board (`rocket-compiler compile --data-type
int8 --quantize-matmul --calibration-file WORK/calib`, or the f32 import).

    sst2_gate.py data  --work W [--calibration-count 500]
    sst2_gate.py host  --work W --model bert_base_sst2.f32.onnx
    sst2_gate.py board --work W --name ours --vmfb ours.vmfb [--host orangepi] [--runner PATH]
    sst2_gate.py score --work W

`data` takes calibration sentences from the *training* split (its first N)
and never from validation. Needs onnx, onnxruntime, numpy, pyarrow,
transformers and huggingface_hub; `board` needs ssh/scp to the board and an
`iree-run-module` there.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TOKENIZER = "textattack/bert-base-uncased-SST-2"
LENGTH = 128


def sst2_split(split: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("stanfordnlp/sst2", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(path).to_pydict()
    return table["sentence"], table["label"]


def stage_data(args) -> None:
    from quantize_prepare import write_text_samples
    from transformers import AutoTokenizer

    work: Path = args.work
    work.mkdir(parents=True, exist_ok=True)
    train, _ = sst2_split("train")
    calib_text = work / "calib.txt"
    calib_text.write_text("\n".join(s.strip() for s in train[: args.calibration_count]) + "\n")
    write_text_samples(calib_text, TOKENIZER, LENGTH, args.calibration_count, work / "calib")

    sentences, labels = sst2_split("validation")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    encoded = tokenizer(sentences, padding="max_length", truncation=True, max_length=LENGTH, return_tensors="np")
    ids = np.asarray(encoded["input_ids"], np.int64)
    mask = np.asarray(encoded["attention_mask"], np.int64)
    np.save(work / "val_ids.npy", ids)
    np.save(work / "val_mask.npy", mask)
    np.save(work / "val_labels.npy", np.asarray(labels, np.int64))
    print(f"validation: {len(labels)} sentences, {int(np.sum(labels))} positive")


def ort_logits(model: Path, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    out = [session.run(None, {"input_ids": ids[i : i + 1], "attention_mask": mask[i : i + 1]})[0] for i in range(len(ids))]
    return np.concatenate(out).astype(np.float32)


def stage_host(args) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    work: Path = args.work
    ids, mask = np.load(work / "val_ids.npy"), np.load(work / "val_mask.npy")
    np.save(work / "logits.f32_ort.npy", ort_logits(args.model, ids, mask))
    print("f32 onnxruntime: done")

    calib = sorted((work / "calib").glob("*.npz"))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            path = next(self.it, None)
            if path is None:
                return None
            z = np.load(path)
            return {"input_ids": z["input_ids"], "attention_mask": z["attention_mask"]}

    qdq = work / "bert_base_sst2.ort_qdq.onnx"
    quantize_static(
        str(args.model), str(qdq), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
        calibration_cache_path=str(work / "ort_cache.json"),
    )
    np.save(work / "logits.int8_ort.npy", ort_logits(qdq, ids, mask))
    print(f"int8 onnxruntime ({len(calib)} calibration samples): done")


def stage_board(args) -> None:
    work: Path = args.work
    ids, mask = np.load(work / "val_ids.npy"), np.load(work / "val_mask.npy")
    local = work / "board_inputs"
    local.mkdir(exist_ok=True)
    for i in range(len(ids)):
        ids[i : i + 1].tofile(local / f"ids{i}.bin")
        mask[i : i + 1].tofile(local / f"mask{i}.bin")
    remote = f"sst2-gate/{args.name}"
    subprocess.run(["ssh", args.host, f"mkdir -p {remote}/out"], check=True)
    subprocess.run(["scp", "-q", "-r", str(local), str(args.vmfb), f"{args.host}:{remote}/"], check=True)
    vmfb = Path(args.vmfb).name
    loop = (
        f"cd {remote} && for i in $(seq 0 {len(ids) - 1}); do "
        f"{args.runner} --module={vmfb} --function=main_graph --device=rocket --device=local-task "
        f"--task_topology_cpu_ids=4,5,6,7 --input=1x{LENGTH}xi64=@board_inputs/ids$i.bin "
        f"--input=1x{LENGTH}xi64=@board_inputs/mask$i.bin --output=@out/$i.npy >/dev/null 2>&1 "
        f"|| {{ echo failed at $i; exit 1; }}; done; echo ran {len(ids)}"
    )
    subprocess.run(["ssh", args.host, loop], check=True)
    pulled = work / f"board_{args.name}"
    pulled.mkdir(exist_ok=True)
    subprocess.run(["scp", "-q", "-r", f"{args.host}:{remote}/out/.", str(pulled)], check=True)
    logits = np.concatenate([np.load(pulled / f"{i}.npy").reshape(1, -1) for i in range(len(ids))])
    np.save(work / f"logits.{args.name}.npy", logits.astype(np.float32))
    print(f"{args.name}: {len(ids)} logits")


def stage_score(args) -> None:
    work: Path = args.work
    labels = np.load(work / "val_labels.npy")
    ref = np.load(work / "logits.f32_ort.npy")
    rows = {}
    for path in sorted(work.glob("logits.*.npy")):
        name = path.name[len("logits.") : -len(".npy")]
        logits = np.load(path)
        pred = logits.argmax(1)
        rows[name] = {
            "accuracy": float((pred == labels).mean()),
            "agree_f32": float((pred == ref.argmax(1)).mean()),
            "max_abs_logit_diff_f32": float(np.abs(logits - ref).max()),
        }
    print(f"{'arm':<16} {'accuracy':>9} {'agree f32':>10} {'max|dlogit|':>12}")
    for name, r in rows.items():
        print(f"{name:<16} {r['accuracy'] * 100:8.2f}% {r['agree_f32'] * 100:9.2f}% {r['max_abs_logit_diff_f32']:12.4f}")
    (work / "score.json").write_text(json.dumps(rows, indent=1) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("data")
    d.add_argument("--work", type=Path, required=True)
    d.add_argument("--calibration-count", type=int, default=500)
    h = sub.add_parser("host")
    h.add_argument("--work", type=Path, required=True)
    h.add_argument("--model", type=Path, required=True)
    b = sub.add_parser("board")
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--vmfb", type=Path, required=True)
    b.add_argument("--host", default="orangepi")
    b.add_argument("--runner", default="./iree-run-module", help="iree-run-module on the board, relative to the arm's directory")
    s = sub.add_parser("score")
    s.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    {"data": stage_data, "host": stage_host, "board": stage_board, "score": stage_score}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
