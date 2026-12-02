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

## Full help

The `--help` output of the installed command, verbatim.

<!-- BEGIN GENERATED HELP: tools/cli_docs.py rewrites everything down to the END marker -->

### `rocket-quantize-prepare`

```text
usage: rocket-quantize-prepare [-h] [--calibration-out DIR]
                               [--calibration-dir IMAGES | --calibration-npy ARRAY | --calibration-text FILE | --synthetic-calibration N]
                               [--calibration-count N]
                               [--torchvision-weights ENUM.MEMBER]
                               [--tokenizer NAME] [--sequence-length N]
                               [--input INPUT] [--output OUTPUT]
                               [--print-onnxruntime-lib]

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

options:
  -h, --help            show this help message and exit
  --print-onnxruntime-lib
                        print this Python's libonnxruntime.so and exit;
                        rocket-compiler finds it on its own, so this is for a
                        rocket-compiler from outside the wheel (--onnxruntime-
                        lib or $ORT_DYLIB_PATH)

calibration samples:
  --calibration-out DIR
                        write the calibration samples here, for `compile
                        --calibration-file DIR` or `calibrate --calibration-
                        inputs DIR`
  --calibration-dir IMAGES
                        a directory of calibration images
  --calibration-npy ARRAY
                        an already-preprocessed float32 .npy array, [N, ...the
                        input's dims without the batch]
  --calibration-text FILE
                        a text file, one sample per non-empty line, tokenized
                        with --tokenizer into one .npz per sample (input_ids,
                        attention_mask, ...)
  --synthetic-calibration N
                        N random inputs, shaped from --input's model; for
                        bring-up only, never for judging accuracy
  --calibration-count N
                        with --calibration-dir or --calibration-text: use the
                        first N images or lines (default 500)

image samples:
  --torchvision-weights ENUM.MEMBER
                        with --calibration-dir: preprocess with these weights'
                        eval transform, e.g. ResNet50_Weights.DEFAULT

text samples:
  --tokenizer NAME      with --calibration-text: a Hugging Face tokenizer,
                        e.g. google-bert/bert-base-uncased
  --sequence-length N   with --calibration-text: pad and truncate every sample
                        to N tokens, the length the model was exported or
                        imported at

the prepared model, for calibrating as its own step:
  --input INPUT         the float32 .onnx model to prepare
  --output OUTPUT       the prepared .onnx to write

examples:
  # images, for a torchvision classifier
  rocket-quantize-prepare --calibration-dir images/ \
      --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out m/calib
  rocket-import-onnx m.f32.onnx --out-dir m --for-int8
  rocket-compiler compile --input m/m.f32.mlir --output m.int8.vmfb \
      --data-type int8 --calibration-file m/calib

  # text, for a BERT-style model imported at sequence length 128
  rocket-quantize-prepare --calibration-text sentences.txt \
      --tokenizer google-bert/bert-base-uncased --sequence-length 128 \
      --calibration-out bert/calib

  # calibration as its own step
  rocket-quantize-prepare --input m.f32.onnx --output m/m.prepared.onnx \
      --calibration-dir images/ --torchvision-weights ResNet50_Weights.DEFAULT \
      --calibration-out m/calib
  rocket-import-onnx m/m.prepared.onnx --out-dir m --skip-oracle
  rocket-compiler calibrate --input m/m.prepared.mlir --onnx m/m.prepared.onnx \
      --calibration-inputs m/calib --output m/m.ranges.json
  rocket-compiler compile --input m/m.prepared.mlir \
      --quantize-ranges m/m.ranges.json --output m.int8.vmfb
```

<!-- END GENERATED HELP -->
