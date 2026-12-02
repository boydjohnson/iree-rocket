# `rocket-quantize-prepare`

Writes the calibration samples `rocket-compiler compile --data-type int8
--calibration-file` reads, and can write the prepared model for the
calibrate-separately recipe. It does not quantize anything:
[`rocket-compiler`](rocket-compiler.md) does.

Calibration needs a few hundred representative inputs, preprocessed exactly
as the model expects. This command makes them from:

| Source | Option | Needs, besides the wheel |
|---|---|---|
| A directory of images, with a torchvision model's own eval transform | `--calibration-dir IMAGES --torchvision-weights ENUM.MEMBER` | `pillow`, `torchvision` |
| Lines of text, tokenized for a transformer's integer inputs | `--calibration-text FILE --tokenizer NAME --sequence-length N` | `transformers` |
| An array you already preprocessed, `[N, ...input dims]` | `--calibration-npy ARRAY` | |
| Random inputs, for bring-up only (accuracy is meaningless) | `--synthetic-calibration N` | |

Samples go to `--calibration-out DIR`: one `.npy` per sample, or one `.npz`
per sample for text, holding every array the tokenizer returns. It uses the
first 500 images or lines unless `--calibration-count` says otherwise. If your
preprocessing is something else, write the files yourself: one float32 sample
per `.npy`, of the model's input shape, read in name order.

## Typical use

```sh
# Images, for a torchvision classifier
rocket-quantize-prepare --calibration-dir images/ \
    --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out model/calib
rocket-import-onnx model.f32.onnx --out-dir model --for-int8
rocket-compiler compile --input model/model.f32.mlir --output model.int8.vmfb \
    --data-type int8 --calibration-file model/calib

# Text, for a BERT-style model at sequence length 128
rocket-quantize-prepare --calibration-text sentences.txt \
    --tokenizer google-bert/bert-base-uncased --sequence-length 128 \
    --calibration-out bert/calib
```

`--input model.onnx --output model.prepared.onnx` also writes the prepared
model (batch pinned to 1, onnxruntime's `quant_pre_process` applied). You
need that only to calibrate as a separate step with `rocket-compiler
calibrate`; `rocket-import-onnx --for-int8` prepares the model itself, with
the same bytes.

`--print-onnxruntime-lib` prints this Python's `libonnxruntime.so`. The
wheel's `rocket-compiler` already finds it on its own.

## Names in the help text

The help calls this command `quantize_prepare.py` (its source file).
Installed from the wheel:

| The help says | You run |
|---|---|
| `tools/quantize_prepare.py`, `quantize_prepare.py` | `rocket-quantize-prepare` |
| `tools/import_onnx.py`, `import_onnx.py` | `rocket-import-onnx` |

The help's examples also pass `--llvmcpu-target-triple aarch64-linux-gnu`,
which is `rocket-compiler`'s default and can be left out. Its other
`tools/*.py` and `agent-docs/` references are files in the
[repository](https://github.com/boydjohnson/iree-rocket).

## Full help

The `--help` output of the installed command, verbatim.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-quantize-prepare`

```text
usage: quantize_prepare.py [-h] [--input INPUT] [--output OUTPUT]
                           [--calibration-out DIR]
                           [--calibration-dir IMAGES | --calibration-npy ARRAY | --calibration-text FILE | --synthetic-calibration N]
                           [--torchvision-weights ENUM.MEMBER]
                           [--tokenizer NAME] [--sequence-length N]
                           [--calibration-count CALIBRATION_COUNT]
                           [--print-onnxruntime-lib]

Prepare a float ONNX model for int8 quantization inside rocket-compiler.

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

    tools/quantize_prepare.py --calibration-dir images/ \
      --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out m/calib
    tools/import_onnx.py m.f32.onnx --out-dir m --for-int8
    rocket-compiler compile --input m/m.f32.mlir --output m.int8.vmfb \
      --data-type int8 --calibration-file m/calib --llvmcpu-target-triple aarch64-linux-gnu

The whole recipe with calibration as its own step:

    tools/quantize_prepare.py --input m.f32.onnx --output m/m.prepared.onnx \
      --calibration-dir images/ --torchvision-weights ResNet50_Weights.DEFAULT \
      --calibration-out m/calib
    tools/import_onnx.py m/m.prepared.onnx --out-dir m --skip-oracle
    rocket-compiler calibrate --input m/m.prepared.mlir --onnx m/m.prepared.onnx \
      --calibration-inputs m/calib --output m/m.ranges.json
    rocket-compiler compile --input m/m.prepared.mlir --quantize-ranges m/m.ranges.json \
      --output m.int8.vmfb --llvmcpu-target-triple aarch64-linux-gnu

`calibrate` loads onnxruntime's C library. This tool prints where this
Python's copy is, for `--onnxruntime-lib` or `$ORT_DYLIB_PATH`.

Needs onnx, onnxruntime and numpy; `--calibration-dir` also needs Pillow and
torchvision.

options:
  -h, --help            show this help message and exit
  --input INPUT         float32 .onnx model
  --output OUTPUT       the prepared .onnx to write
  --calibration-out DIR
                        write the calibration inputs here, one .npy per sample
                        (for `rocket-compiler calibrate --calibration-inputs
                        DIR`)
  --calibration-dir IMAGES
                        a directory of calibration images
  --calibration-npy ARRAY
                        an already-preprocessed float32 array, [N, ...input
                        dims without batch]
  --calibration-text FILE
                        a text file, one calibration sample per non-empty
                        line, tokenized with --tokenizer into one .npz per
                        sample (every array the tokenizer returns: input_ids,
                        attention_mask, ...), for a transformer's int64 inputs
  --synthetic-calibration N
                        N random inputs. The model runs, but its accuracy is
                        meaningless: for bringing up the offload path, never
                        for judging accuracy
  --torchvision-weights ENUM.MEMBER
                        with --calibration-dir: preprocess with these weights'
                        eval transform, e.g. ResNet50_Weights.DEFAULT
  --tokenizer NAME      with --calibration-text: a Hugging Face tokenizer,
                        e.g. google-bert/bert-base-uncased
  --sequence-length N   with --calibration-text: pad and truncate every sample
                        to N tokens, the length the model was exported or
                        imported at
  --calibration-count CALIBRATION_COUNT
                        with --calibration-dir or --calibration-text: use the
                        first N images or lines (default 500)
  --print-onnxruntime-lib
                        print this Python's libonnxruntime.so, for `calibrate
                        --onnxruntime-lib`, and exit
```

<!-- END GENERATED HELP -->
