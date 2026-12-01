# One-command int8 compile: the work (2026-11-30)

Status: **done** except issue 9 (images in the compiler), which stays
deferred: issues 1-8 and 10 landed 2026-11-30 (`import_onnx.py --for-int8`,
`rocket.source_onnx`, calibration as a library call, `compile --data-type
int8 --calibration-file`, ranges reuse, calibration provenance, errors that
say what to do, the CI gate and the wheel's smoke test). This document lists the work needed
to make int8 a flag on `compile` instead of a five-command recipe. It
implements Tier 1 of [onnx-quantization-dx.md](onnx-quantization-dx.md).

## Today and the target

Today ([onnx-to-numbers.md step 9](onnx-to-numbers.md#9-int8-quantize-inside-the-compiler)):

```sh
tools/export_onnx.py vgg19 --out-dir models --precision f32
tools/quantize_prepare.py --input models/vgg19.f32.onnx --output vgg/vgg19.prepared.onnx \
    --calibration-dir calib-images/ --torchvision-weights VGG19_Weights.DEFAULT \
    --calibration-out vgg/calib
tools/import_onnx.py vgg/vgg19.prepared.onnx --out-dir vgg
"$C" calibrate --input vgg/vgg19.prepared.mlir --onnx vgg/vgg19.prepared.onnx \
    --calibration-inputs vgg/calib --output vgg/vgg19.ranges.json
"$C" compile --input vgg/vgg19.prepared.mlir --output vgg/vgg19.int8.npu.vmfb \
    --quantize-ranges vgg/vgg19.ranges.json --llvmcpu-target-triple aarch64-linux-gnu
```

Target:

```sh
tools/export_onnx.py vgg19 --out-dir models --precision f32
tools/import_onnx.py models/vgg19.f32.onnx --out-dir vgg --for-int8
"$C" compile --input vgg/vgg19.f32.mlir --output vgg/vgg19.int8.npu.vmfb \
    --data-type int8 --calibration-file calib/*.npy \
    --llvmcpu-target-triple aarch64-linux-gnu
```

Images still need one helper command to become `.npy` files (issue 9).

## What stands in the way

Three facts about the current recipe shape every issue below:

- **Calibration runs the ONNX file, not the MLIR.** `calibrate` adds a
  ReduceMin and ReduceMax per tapped tensor to a copy of the ONNX model,
  runs it in onnxruntime, and maps each tap back by op ordinal, checked
  against op type, node name and shape (`rocket-compiler/src/calibrate/mod.rs`).
  `compile --input x.mlir` has no ONNX to run.
- **The import must be of the prepared model.** The ranges file is
  fingerprinted against the tap list of one import. `quantize_prepare.py`'s
  `quant_pre_process` changes the graph, so preparing has to happen before
  import, not inside `compile`.
- **The compiler can't know a model's image preprocessing.** Each
  torchvision weights enum has its own eval transform. `.npy` is the
  compiler's input format. Images stay in Python.

## Issues

### 1. `import_onnx.py --for-int8`: prepare at import

Move `quantize_prepare.py`'s model half (batch pin, `quant_pre_process`)
into a shared helper and call it from `import_onnx.py` when `--for-int8` is
given. Write the prepared model to `<out-dir>/<stem>.prepared.onnx` and
import that.

- **Gate:** the prepared ONNX is byte-identical to what
  `quantize_prepare.py --output` writes today, for mnv2, R50 and VGG19.
- **Check:** `import_onnx.py` rewrites some graphs before importing
  (`split_skip_layernorm`, the half-precision widens, `qoperator_expand`,
  `slice_constant_gathers`). The ONNX recorded in issue 2 must be the graph
  the tap mapping was checked against. Today's recipe passes the prepared
  file to `calibrate`, which works because those rewrites are no-ops on the
  CNNs. If a rewrite does fire, record the rewritten graph instead and
  write it out.
- **Not the default yet.** Preparation changes the float graph. It should
  become the default for every import only after fp16 modules built from
  prepared imports are shown to be unchanged (or no slower and still
  exact).

`quantize_prepare.py` keeps its calibration-input half (issue 9) and
becomes a thin wrapper for the model half, so older recipes still work.

**Done (2026-11-30).** The helper is `tools/onnx_prepare.py`. The prepared
ONNX is byte-identical across `quantize_prepare.py` at 9a44fab, the
refactored one and `import_onnx.py --for-int8`, for mnv2, R50 and VGG19 f32
exports (and independent of the output's file name). None of the rewrites
fires on the three: no QOperator nodes, no contrib ops, nothing widened, no
constant-index Gather. `--for-int8` refuses `--dim`, since preparation pins
every boundary dim to 1.

### 2. Record the source ONNX in the import

`import_onnx.py` stamps the module with
`rocket.source_onnx = {path = "...", sha256 = "..."}`. The path is relative
to the `.mlir`, so an out-dir can be moved as a whole.

`compile` reads the attribute, resolves the path, and refuses on a hash
mismatch with a message naming both files. `--onnx PATH` overrides it for
imports made elsewhere. An import without the attribute and without
`--onnx` gets an error that says how to fix it (re-import, or pass
`--onnx`).

Also add the attribute to `--for-int8`-less imports. It costs nothing, and
the build record can name the model.

**Done (2026-11-30), the import half.** The recorded file is the one the
importer read: `<stem>.pinned.onnx`, or `<stem>.rewritten.onnx` when a
rewrite fired. That is the exact graph, and it lives in the out-dir. It is
`import_onnx.py`'s own re-save of the prepared model; on the three CNNs it
has the same nodes, initializers and boundary types as `<stem>.prepared.onnx`,
and `calibrate` writes byte-identical ranges from either. A shape set's
spliced module names the model given on the command line instead; each
body's own import keeps the file it read. One limit: a `.rewritten.onnx`
from the f16 widens does not load in ORT (its LayerNormFusion), so such an
import cannot be calibrated from its record. Those are fp16 models. The
hash covers the `.onnx` file only, not an external-data file beside it.
`compile` does not read the attribute yet (issues 4 and 5).

### 3. Make calibration a library call

Split `calibrate::run` (`rocket-compiler/src/calibrate/mod.rs`) into:

- a function taking an import, an ONNX path, a list of input files, the tap
  options, `--place` rules and the ORT settings, and returning a
  `RangesFile`;
- the `calibrate` subcommand, which stays as a wrapper around it (it keeps
  `--also-output` and `--save-augmented`, which `compile` doesn't need).

`compile` takes the tap options from its own `--quantize-*` and `--place`
flags. That removes today's hazard of passing the same flags twice and
having the compile refuse on a fingerprint mismatch.

The `compile` subcommand currently promises it never loads onnxruntime
(`cli.rs`: "the only subcommand that loads onnxruntime"). Keep that true
unless `--calibration-file` is given, so CI and board-side builds don't need
ORT.

### 4. `compile --data-type int8`

A flag naming the precision for the whole model: `fp16` (today's default
for a float import) and `int8`. Later `bf16` and `int16`, when each meets
the Tier 1 bar in the DX doc.

- `--data-type int8` needs exactly one of `--calibration-file` or
  `--quantize-ranges`. Without either, error out and name both.
- `--quantize-ranges` without `--data-type` keeps working (it implies
  int8), so existing scripts don't break.
- With `--place` rules that name a precision, `--data-type` is the
  default for the nodes no rule names. Reuse the section scoping from
  [device-placement-design.md](device-placement-design.md) Phase 3, which
  already quantizes only the int8 rules' nodes.
- The `--quantize-residual-skip`, `--quantize-classifier`,
  `--quantize-per-tensor` and `--quantize-exclude` options stay opt-in. See
  the open question below.

### 5. `compile --calibration-file FILE...`

One or more `.npy` paths, read in the order given. Each holds one sample of
the model's input shape, or a `[N, ...]` stack (the loader in
`calibrate/npy.rs` already accepts both from a directory). A directory is
accepted too, read in name order, for compatibility with `calibrate
--calibration-inputs`.

Also take `--onnxruntime-lib` and `--calibration-threads` (default 1, as in
`calibrate --intra-op-threads`, because thread count changes the ranges).

**Done (issues 4 and 5, 2026-11-30).** What landed, and where it differs
from the plan above:

- `--data-type {fp16,int8}`, `--calibration-file FILE...` (files or
  directories), `--onnx`, `--onnxruntime-lib`, `--calibration-threads` and
  `--ranges-out` are on `compile` and `audit` (`QuantizeArgs`). The rules
  are in `quantize::validate`; `--calibration-file` needs `--data-type
  int8`.
- The calibration sets `--quantize-ranges` to the file it will write
  (`<output>.ranges.json`, a removed temporary for `audit`, or
  `--ranges-out`), so everything after it is the `--quantize-ranges` path
  and the module is byte-identical to a separate `calibrate` then
  `compile --quantize-ranges` build. `--ranges-out` is the one piece of
  issue 6 that landed; there is no reuse yet.
- **One `libIREECompiler` per process.** `calibrate()` takes the caller's
  `Library`: its global command line can be set only once, and a second
  `Library` would shut the compiler down underneath the first. So `compile`
  sets up the library, calibrates, and only then builds the record, which
  hashes the ranges file. The ranges path reaches the plugin flags before
  the file exists, so the plugin flag uses `std::path::absolute` for a file
  not yet written.
- `rocket.source_onnx` holds the bare hex sha256; `identity::sha256_file`
  returns `sha256:<hex>`.
- A model with no taps (a transformer: no MatMul taps yet) is refused
  rather than compiled float under an int8 label.
- `--place` rules go to the calibration as they do to `calibrate --place`;
  their scoping is the existing Phase 3 path, not tested separately here.
- `tools/quantize_prepare.py` without `--input`/`--output` writes only the
  calibration inputs (issue 9's model-free mode), since `--for-int8`
  prepares the model.

### 6. Cache the ranges

Calibration means hundreds of onnxruntime runs, so re-running it on every
compile is too slow. `compile` writes `<output stem>.ranges.json` next to
the module and reuses it on the next compile when all of these match:

- the tap fingerprint (already in the file),
- the source ONNX's sha256,
- a hash over the calibration files' contents, in order,
- the onnxruntime version and thread count (already in the provenance).

Otherwise it recalibrates and overwrites. `--recalibrate` forces a fresh
run; `--ranges-out PATH` writes the file somewhere else. The build record
already hashes the ranges file, so a cached and a fresh compile record the
same thing when the ranges are the same.

**Done (2026-11-30).** Every ranges file, from `calibrate` or `compile`,
now records `onnx_sha256` and `inputs_sha256` (sha256 over each input's
sha256, one line each, in order), after `intra_op_threads`. The plugin
reads the file key by key, so it ignores them. `calibrate::calibrate_or_reuse`
lists the taps, hashes the model and inputs and loads onnxruntime for its
version, then compares the existing file (`ranges::reuse_mismatch`): version,
fingerprint, options, both hashes, onnxruntime version, machine, thread
count and tap count. On a match onnxruntime never runs and the file is left
as it is; otherwise stderr says which field differed and it recalibrates.

- The inputs' hash follows content and order, not file names, so the same
  inputs in another order recalibrate. The ranges come out the same (the
  merge is order-free), but the file, and so the module, records the order.
- `machine` includes the CPU count, so a compile under `taskset` with fewer
  CPUs recalibrates.
- A file from before the hashes, including #212's, never matches.
- `audit`'s temporary file is never reused; `calibrate` always calibrates.
- Modules built from a new ranges file differ from #212's in the record's
  `ranges` hash only, since the file has two more fields.

### 7. Record how the module was calibrated

Add the input hash, the sample count and a `synthetic` flag to the ranges
file's provenance. `quantize_prepare.py --synthetic-calibration` writes a
marker the loader recognizes. `compile` prints a warning when calibration
was synthetic, and `audit` shows it. This is item 2 of the DX doc's
follow-up list.

**Done (2026-11-30).** The input hash and sample count were already in the
file (issue 6, and `inputs`). What landed:

- `tools/quantize_prepare.py --calibration-out` writes `calibration.json`
  beside the `.npy` files for every source: `{"version": 1, "source":
  "images" | "npy" | "synthetic", "detail": ..., "count": N}`. The
  accuracy gate's `write_samples` call records `npy: calib.npy`.
- The calibration reads the manifest in each input's directory and records
  `calibration_source` in the ranges file, after `inputs_sha256`: `images:
  <weights>`, `npy: <file>`, `synthetic`, or `unmarked` for a directory
  with no manifest. Several directories join with ` + `, in order of first
  use. It is part of the reuse check, so a file from #213 recalibrates.
- `compile` and `audit` read the summary back from the ranges file they
  use, whether calibrated in that run or given with `--quantize-ranges`, and
  print a warning when any part is `synthetic`, including when the file is
  reused. `audit` prints `Calibration: N input(s) from <source>,
  onnxruntime <version>` under its quantization section and adds a
  `calibration` member to `--report-json`.
- A ranges file from before the field reads as `not recorded` and draws no
  warning.

### 8. Errors that say what to do

- **No onnxruntime:** name `--onnxruntime-lib`, `$ORT_DYLIB_PATH`, and the
  pip wheel, which bundles one.
- **An fp16 import:** `calibrate` needs every tapped tensor in f32. Say to
  re-export with `--precision f32`.
- **More than one model input:** `calibrate` supports single-input models
  only. Say so up front, before loading ORT.
- **Fewer than about 100 samples:** warn (the accuracy gate calibrates on
  500).
- **A sample whose shape or dtype doesn't match the input:** name the file.

**Done (2026-11-30).** Each case, as `compile --calibration-file` now
reports it:

- **No onnxruntime:** unchanged in substance (it already named
  `--onnxruntime-lib`, `ORT_DYLIB_PATH` and the wheel's copy). It now says
  `compile --calibration-file` as well as `calibrate`, and names
  `tools/quantize_prepare.py --print-onnxruntime-lib` and the pip wheel's
  launcher, which sets `ORT_DYLIB_PATH` itself.
- **An fp16 import:** was `element type Some(10)`. Now: "this import is
  fp16 (its input "input" is float16) ... export it as f32
  (tools/export_onnx.py --precision f32) and import that with
  tools/import_onnx.py --for-int8".
- **More than one input:** names the inputs and points a transformer at
  ORT `quantize_static` (QDQ), compiled without `--data-type`.
- **Too few samples:** below `calibrate::FEW_SAMPLES` (100), a warning.
  `compile` and `audit` read it from the ranges file's `inputs`, like the
  synthetic warning, so it also shows for a reused file or
  `--quantize-ranges`; `calibrate` prints it after writing.
- **A bad sample:** shapes print as `[1, 3, 224, 224]` (not
  `[Some(1), ...]`) with what would fit (`one sample is [1, 3, 224, 224],
  or a stack of them [N, 3, 224, 224]`), and types by name (`float64 data,
  but the model input "input" is float32`).
- **Order:** the model's input, the tap mapping and every `.npy` file are
  checked before onnxruntime is loaded, so these errors come first even
  with no onnxruntime on the machine. Each file is read once for both the
  check and the inputs' hash. A normal build is byte-identical to #214's.

### 9. Images (deferred)

Keep image preprocessing in Python. `quantize_prepare.py` keeps its
calibration half (`--calibration-dir` with `--torchvision-weights`,
`--calibration-npy`, `--synthetic-calibration`), and gets a mode that
writes `.npy` files without taking a model. A later
`--calibration-preprocess <preset>` in the compiler is possible for the
transforms we've written down, but only once there's a model and a user
that needs it.

### 10. Docs, gates, packaging

- **Byte-identity gate:** for mnv2 (`--quantize-classifier`) and R50
  (`--quantize-residual-skip --quantize-classifier`), the one-command build
  and today's five-command build produce byte-identical modules, apart
  from the build record's paths. Same for the ranges files.
- **Board:** one run of each gated module against its `--no-offload` arm.
  The modules are identical, so this confirms the gate rather than finding
  new bugs.
- **Docs:** rewrite [onnx-to-numbers.md](onnx-to-numbers.md) step 9 around
  the new command and keep the old recipe as "calibrate separately". Update
  the README's int8 paragraph and `quantize_prepare.py`'s docstring.
- **Wheel:** the pip smoke test's int8 stage
  ([rocket-compiler wheel](../pip)) switches to the new command.
- **Unit tests:** flag validation (issue 4), cache hit and miss (issue 6),
  stale-hash refusal (issue 2), file ordering (issue 5).

**Done (2026-11-30).**

- **CI gate.** `tools/check_int8_one_command.sh` runs in the `same model,
  same bytes` job on a committed fixture, `tools/fixtures/determinism/int8/`
  (tiny_cnn through `import_onnx.py --for-int8`: the `.mlir` and the
  `pinned.onnx` its `rocket.source_onnx` names), with no options and with
  `--quantize-classifier`. It fails unless the one-command ranges file and
  module equal `calibrate` + `compile --quantize-ranges`'s byte for byte, at
  least one conv is quantized, and a second compile reuses the ranges. A
  wrapper that appended one byte to the one-command module made it fail
  (`FAIL: the modules differ`). mnv2 and R50 are gated by hand rather than
  in CI, since CI exports no real model: byte-identical in #212's check.
- **Board** (orangepi, 2026-11-30, the P14 runtime): the one-command int8
  NPU module and a `--no-offload --quantize-ranges` arm from its ranges
  file, on the import's sample input. Argmax agrees across NPU, CPU and f32
  ORT on both. NPU and CPU are not bit-exact: mnv2 differs by at most 1
  output quantization step (240 of 1000 logits), R50 by at most 4 (465
  equal, 420 one step). That is the int8 path's existing rounding (the NPU
  rounds ties away from zero; the CPU arm's QDQ lowering rounds in float),
  not this work: the modules are byte-identical to the five-command
  recipe's.
- **Docs.** Step 9 of onnx-to-numbers.md, the README and
  `quantize_prepare.py`'s docstring landed with issues 4-5; `ci.md`
  describes the new step.
- **Wheel.** `pip/tests/smoke.sh`'s int8 stage is now
  `rocket-quantize-prepare --synthetic-calibration` + `rocket-import-onnx
  --for-int8` + one `compile --data-type int8 --calibration-file
  --strict-offload`. It checks that the conv is quantized, that the
  synthetic warning prints, that the ranges file is written, that a second
  compile reuses it, and that `calibrate` writes the same file. Its
  commands were run by hand with the repo's scripts; the wheel itself is
  built from a nightly, so the packaged run waits for one.
- **Unit tests** landed with each issue (149 at the end).

## Order

1. Issue 3 (library call). A refactor with no behaviour change; the
   existing `calibrate` tests cover it.
2. Issue 2 (source ONNX attribute) and issue 1 (`--for-int8`). Python only;
   gated by byte identity of the prepared ONNX.
3. Issues 4 and 5 (the flags), then issue 6 (the cache).
4. Issues 7 and 8 (provenance and errors).
5. Issue 10 (gates, docs, wheel). The byte-identity gate lands with step 3.

Issue 9 waits.

## Open questions

- **Default model-change options.** Should `--data-type int8` turn on
  `--quantize-classifier` (and `--quantize-residual-skip` for models with
  residual adds) by default? Both cost nothing measurable on ResNet50 and
  together halve its latency. The accuracy gate measured only
  `--quantize-classifier` on MobileNetV2 and neither on VGG19. Leave them
  opt-in until the gate covers more models.
- **Accepting `.onnx` directly.** `compile --input model.onnx` would remove
  the import step too, but `iree-import-onnx` is Python and the compiler is
  Rust. It would need either a subprocess call to the importer or
  torch-mlir's C++ ONNX importer. Not part of this plan.
- **Transformers.** `calibrate` doesn't tap MatMul, so `--data-type int8` on
  BERT would quantize nothing. Until MatMul taps land (DX doc follow-up 3),
  it should error out rather than produce an fp16 model labelled int8.
