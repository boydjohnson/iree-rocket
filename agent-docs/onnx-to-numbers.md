# From an ONNX model to numbers on the board

An end-to-end pass with **no local IREE build**: the compiler and the board
runtime both come from the `Nightly artifacts` workflow, so the only thing
built here is the model. Export or bring an ONNX file, import it with its
dimensions pinned and an ONNX Runtime oracle beside it, compile the offload
arm *and* its baseline, run both on the RK3588, compare against the oracle,
then time them.

The build-it-yourself path, and the reasoning behind every flag used below,
are in [`developer-tools.md`](developer-tools.md). Measured results from this
procedure are at the end.

## What it needs

| Where | What |
|---|---|
| Host | Python with `onnx`, `onnxruntime`, `numpy` (a `uv venv` is enough), and IREE's own Python compiler package (`iree-base-compiler`), installed in that Python or behind an `iree-import-onnx` on `PATH` (`tools/import_onnx.py` runs its name-keeping importer with whichever Python has it). `gh` for the artifacts, `ssh`/`scp` to the board. |
| Host | x86_64 Linux with glibc 2.39 or newer. The nightly's floor is the runner image's glibc; see `max-glibc` in the CI rundown. |
| Board | RK3588, reachable over SSH, with `/dev/accel/accel0` present and the kernel module carrying the patches in [`board-setup.md`](board-setup.md) -- on a stock module every pooling job is watchdog-killed and every timing is roughly double. Debian 13's glibc 2.41 is above the same floor. |
| Neither | A local IREE build. Nothing below runs `cmake`. |

`tools/export_onnx.py` additionally needs `torch` and `torchvision` (and
`transformers` for the BERT and BLIP entries); skip that step by bringing your
own `.onnx`. The int8 path (step 9) uses the same Python's `onnxruntime`, and
`Pillow` and `torchvision` to preprocess calibration images.

## 1. Fetch the nightly artifacts

Take them from the last *successful* nightly rather than the latest run, so a
run that lost its runner mid-build does not send you to a half-finished one:

```sh
run=$(gh run list --repo boydjohnson/iree-rocket --workflow=nightly.yml \
    --status=success --limit=1 --json databaseId -q '.[0].databaseId')
gh run download --repo boydjohnson/iree-rocket "$run" \
    -n iree-compile-x86_64 -n iree-runtime-aarch64
# Two -n flags put each artifact in its own directory; each tarball unpacks
# into that same directory name.
tar -xzf iree-compile-x86_64/iree-compile-x86_64.tar.gz
tar -xzf iree-runtime-aarch64/iree-runtime-aarch64.tar.gz
```

That is ~99 MB and ~9 MB respectively. `iree-compile-x86_64/` holds
`bin/iree-compile`, `bin/iree-lld`, `lib/libIREECompiler.so` and the
transform spec under `share/rocket/`. This checkout's `tools/rocket` compiles
with them once the extension module is built and `$ROCKET_PACKAGE_DIR` names
the directory:

```sh
cargo build -p rocket-compiler-py --release
export ROCKET_PACKAGE_DIR=$PWD/iree-compile-x86_64
```

(The `rocket-compiler` wheel bundles the same library, and its `rocket` takes
the same commands with nothing to set.) `iree-runtime-aarch64/bin/` holds
`iree-run-module` and `iree-benchmark-module` with the Rocket HAL driver
statically linked.

Each tarball carries a `VERSION.txt` naming the repo SHA, the `iree-src` pin
and the run URL. **Record it next to any number you keep** -- a measurement
without it cannot be reproduced or bisected later. Artifacts expire with the
run's retention, 14 days by default.

## 2. Get an ONNX model

From the registry, which is why a re-export is reproducible rather than
remembered:

```sh
tools/export_onnx.py mobilenet_v2 --out-dir models        # fp16, opset 17
tools/export_onnx.py resnet50 --out-dir models --precision f32
```

The registry covers `mobilenet_v2`, `resnet50`, `resnext50_32x4d`,
`wide_resnet50_2`, `vgg19`, `densenet121`, `efficientnet_b0`, `inception_v3`,
`convnext_tiny`, `vit_b_16`, `vit_l_16`, `blip`, `bert_base` and
`bert_base_384`. It writes `models/<model>.<precision>.onnx`, ONNX
Runtime-constant-folded in place.

Prefer the **f32** file when a model ships both. The transform spec demotes
convolutions and matmuls to f16 itself and restores f32 on whatever the match
loop leaves behind, so an f32 import chooses precision per operation rather
than for the whole graph, and it is the arm measured exact against the oracle.

## 3. Import it, pinned, with an oracle

```sh
tools/import_onnx.py models/mobilenet_v2.fp16.onnx --out-dir mnv2
```

Three things happen here, each of which has cost this repository a result
before: every `dim_param` is pinned, an ONNX Runtime oracle is computed
*before* the import rather than after, and the sample input is written as raw
`.bin` as well as `.npy`.

A registry export has static shapes already, so it needs no `--dim`. A model
downloaded from elsewhere usually does: `iree-import-onnx` will happily import
a graph whose batch is a `dim_param`, but the Rocket ABI fixes batch at one and
every matcher requires it, so a dynamic-batch model compiles cleanly and
offloads **nothing**. An unpinned `dim_param` is an error here rather than a
guess. Not every model leaves only batch symbolic -- ViT-B/16 as published
leaves all four input dims that way:

```sh
tools/import_onnx.py vit-base-patch16-224.onnx --out-dir vit \
    --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224
```

| `mnv2/` | What it is |
|---|---|
| `mobilenet_v2.fp16.mlir` | The import. Everything below takes this as input. |
| `mobilenet_v2.fp16.oracle.npy` | ONNX Runtime's output for the sample input, f32. The reference every run is scored against. |
| `mobilenet_v2.fp16.input.bin` | The sample input as raw bytes, which is what `--input=@file` reads. |
| `mobilenet_v2.fp16.input.npy` | The same tensor for host-side numpy work. |
| `mobilenet_v2.fp16.inputs.json` | Name, file, dtype and shape per graph input, **in the graph's own order** -- `iree-run-module` takes its inputs positionally, and a multi-input model whose arguments get swapped runs and produces plausible garbage. |

## 4. Compile both arms

An NPU-vs-CPU comparison needs a CPU arm built by the *same* pipeline, so
compile two modules from the one import. `--no-offload` (the same as `--cpu`)
makes every matcher decline and leaves the passes, the device topology and the placement pin
exactly as the offload arm sees them. A module from plain `iree-compile` is
not a baseline: it is still NCHW, because the transform spec's own
preprocessing is what makes a model NHWC, and IREE's CPU backend is **2.8x
slower** on NCHW MobileNetV2. Every NPU-vs-CPU number this repo quoted before
2026-09-04 was measured against that slower build (ISSUES.md M4).

```sh
C=tools/rocket
M=mnv2/mobilenet_v2.fp16

"$C" compile "$M.mlir" --output "$M.npu.vmfb" \
    --llvmcpu-target-triple aarch64-linux-gnu
"$C" compile "$M.mlir" --output "$M.cpu.vmfb" --no-offload \
    --llvmcpu-target-triple aarch64-linux-gnu
```

Before running anything, ask where the model went and why:

```sh
"$C" audit "$M.mlir" --report-json "$M.placement.json"
```

`audit` prints one grid row per ONNX node: its device; for a convolution or
matmul candidate, the planner's decision -- shape, precision rung, the
verdict and the decisive reason; the dispatches that run it (NPU executable,
or CPU export and the IREE microkernels it calls); and how each NPU input is
laid out. See [developer-tools.md](developer-tools.md#compiling-a-model).
Below the grid come the totals: candidates, dispatch-site counts and a
reconciliation of the two. Three counts, deliberately kept apart:
**candidates** are original operations, **dispatch sites** are what actually
ran where (the number that answers "how much of the model ran on the NPU"),
and **hardware jobs** are standalone NPU jobs, since one tiled dispatch
already runs several. A refusal names its class: `shape`, `semantics`,
`hardware` (permanent) or `validation` (nobody has measured it yet). Add
`--strict-offload` to fail the compile rather than fall back. For a model
quantized to int8 (QDQ, QOperator or `--quantize-ranges`), the audit's
`Precision:` line says how many candidates asked for int8 and lists any that
will run at fp16 instead; `--strict-precision` fails the compile on one.

To choose where a section runs rather than take the default, use the device
flags (`--npu`, `--cpu`, `--gpu`) and `--place` rules, and `--strict` to fail
on any node that fell back; see
[developer-tools.md](developer-tools.md#device-sets---place-and---strict) and
[device-placement-design.md](device-placement-design.md). To compile one model
for several input shapes, import with a shape set or a `--dim NAME=LO:HI` range
and see [runtime-shapes-design.md](runtime-shapes-design.md).

Sanity check worth running once per model: `audit "$M.mlir"
--no-offload` must report `0 dispatch site(s) -> rocket`.

## 5. Run both on the board

```sh
scp iree-runtime-aarch64/bin/iree-run-module "$M".{npu,cpu}.vmfb \
    "$M.input.bin" orangepi:~/mnv2/
ssh orangepi 'cd mnv2 && chmod +x iree-run-module && for arm in npu cpu; do
    ./iree-run-module --module=mobilenet_v2.fp16.$arm.vmfb \
      --function=main_graph --device=rocket --device=local-task \
      --task_topology_cpu_ids=4,5,6,7 \
      --input=1x3x224x224xf16=@mobilenet_v2.fp16.input.bin \
      --output=@mobilenet_v2.fp16.$arm.out.npy
done'
```

Both devices are given in both arms: the Rocket driver and IREE's own
`local-task` CPU backend, in that order, because the transform spec's device
topology expects them that way. The input flag is the typed
`shapexdtype=@file.bin` form -- IREE reads a typed operand's file as **raw
bytes**, so handing it a `.npy` shifts every element by the header and the
model quietly computes something else. The element type comes from
`inputs.json`'s `dtype`, the shape from its `shape`, and the function name
from the `func.func` in the `.mlir` (`main_graph` for an ONNX import).

Then score each arm against the oracle, not against zero and not against each
other:

```sh
scp orangepi:~/mnv2/'*.out.npy' mnv2/
python3 - <<'PY'
import numpy as np
ref = np.load("mnv2/mobilenet_v2.fp16.oracle.npy").astype(np.float32).ravel()
for arm in ("npu", "cpu"):
    got = np.load(f"mnv2/mobilenet_v2.fp16.{arm}.out.npy").astype(np.float32).ravel()
    print(f"{arm:4s} max|diff| {np.abs(got - ref).max():.4g}  "
          f"argmax {got.argmax()} vs {ref.argmax()}  ref sd {ref.std():.3f}")
PY
```

Read the error against the reference's own spread, not in the abstract. On
ViT that spread is a standard deviation of 0.90 and the offload arm's
max|err| on logits is 0.0060, which is the f16 ABI doing its job rather than
a fault; the first thing to check either way is that the argmax agrees.

## 6. Time them

`iree-benchmark-module`, same two devices, with two rules that are not
optional:

```sh
scp iree-runtime-aarch64/bin/iree-benchmark-module orangepi:~/mnv2/
ssh orangepi 'cd mnv2 && chmod +x iree-benchmark-module && for arm in npu cpu; do
    ./iree-benchmark-module --module=mobilenet_v2.fp16.$arm.vmfb \
      --function=main_graph --device=rocket --device=local-task \
      --task_topology_cpu_ids=4,5,6,7 \
      --input=1x3x224x224xf16=@mobilenet_v2.fp16.input.bin \
      --benchmark_repetitions=6 --benchmark_min_time=1x
done'
```

**The core allocation is `--task_topology_cpu_ids`, never `taskset`.** IREE
builds its task topology from the machine's cpuinfo rather than from the
process affinity mask, so a `taskset -c 4-7` run thinks it has eight cores and
puts about two of them to work -- and the offload deficit it reports is
roughly double what a full machine sees (ISSUES.md P8). Time each arm at the
same allocation, and report more than one: `4,5,6,7` is the A76 cluster,
`0,1,2,3,4,5,6,7` the whole machine, and the two can disagree about which arm
wins.

**Discard the first repetition.** An offloaded arm packs its weights on the
first invocation only, which on a ResNet-scale model was a ~1021 ms first
sample against a 124 ms steady state (`tools/model_survey.py`'s own note;
`developer-tools.md` records 945 ms for the same comparison, so take the
magnitude rather than the digits) -- either way large enough to swallow the
thing being measured. Ask for one more repetition than you want and take the
median of the rest.

Board state belongs with the numbers, because it moves them: the `cpufreq`
governor, the NPU's clock and kernel-module variant, and the NPU IRQ
affinity. `tools/model_survey.py` reads all of it off the board and records it
in `result.json`; by hand, record it yourself, and check it first with the
probe in [`board-setup.md`](board-setup.md#what-does-this-board-actually-have).

## 7. Where the time went

```sh
ssh orangepi 'cd mnv2 && ROCKET_PROFILE=1 ./iree-run-module \
    --module=mobilenet_v2.fp16.npu.vmfb --function=main_graph \
    --device=rocket --device=local-task \
    --input=1x3x224x224xf16=@mobilenet_v2.fp16.input.bin'
```

At exit the driver prints a phase table --
`phase / calls / total ms / avg ms / max ms / MB/s` -- then `wall`, then
`host`, `npu` and the **npu share**, then a per-op breakdown. The phases that
matter are the host-side ones the hardware timers never see: `pack.input`
(NHWC -> NC1HWC2), `pack.weights`, `compact` (the DPU's atomic slots back into
IREE's dense buffer) and `wait.npu` itself, with `outside` being IREE's
non-driver work, i.e. the CPU dispatches. Two conclusions this repo reached
from that table rather than from wall clock: output compaction once cost more
than every hardware job put together, and on one model the device was 10% of
the wall, which ruled out the clock and the IRQ placement as explanations in a
single run. `ROCKET_PROFILE=trace` adds a line per phase as it happens.

The `weight cache`, `compaction:`, `host time by cpu` and `overlap` lines say
whether the caches and the worker placement are doing their jobs;
[`developer-tools.md`](developer-tools.md#profiling-a-run) has every knob that
changes them.

## 8. The whole thing in one command

`tools/model_survey.py` is steps 2 through 6 as one resumable run -- export,
import, both arms, correctness against the oracle, and a timing per core
allocation -- writing a machine-readable `result.json` next to the artifacts.
Point its four tool paths at the unpacked nightly and it needs no local build
either:

```sh
tools/model_survey.py run --model mobilenet_v2 --board orangepi \
    --rocket "$PWD/tools/rocket" \
    --compiler-lib "$PWD/iree-compile-x86_64/lib/libIREECompiler.so" \
    --board-runtime "$PWD/iree-runtime-aarch64/bin/iree-run-module" \
    --board-benchmark "$PWD/iree-runtime-aarch64/bin/iree-benchmark-module"

tools/model_survey.py summarize
```

Each stage is skipped when its output already exists, so an interrupted run
resumes and a re-timing costs only the timing. It discards the warm-up
repetition, defaults to the two core allocations above, and reads the board
conditions itself. A model outside the registry brings its own file and its
own pinning: `--onnx qwen3.onnx --dim batch_size=1 --dim sequence_length=128`.

`summarize` pools every `result.json` and prints one histogram of *why*
candidates stayed on the CPU, ranked and tagged with each reason's class. That
is the output worth reading across models: a wall-clock number says one model
got faster, while the histogram says which compiler lever is worth building
next and roughly what it is worth -- `shape` and `semantics` close with
compiler work, `validation` needs a board measurement, `hardware` never
closes.

## 9. int8: quantize inside the compiler

The steps above compile a float model; the NPU runs it at fp16. To run it at
int8, import the f32 model with `--for-int8` and let `compile` calibrate it:

```sh
C=tools/rocket
tools/export_onnx.py resnet50 --out-dir models --precision f32
tools/quantize_prepare.py --calibration-dir calib-images/ \
    --torchvision-weights ResNet50_Weights.DEFAULT --calibration-out r50/calib
tools/import_onnx.py models/resnet50.f32.onnx --out-dir r50 --for-int8
export ORT_DYLIB_PATH=$(tools/quantize_prepare.py --print-onnxruntime-lib)
"$C" compile r50/resnet50.f32.mlir --output r50/resnet50.int8.npu.vmfb \
    --data-type int8 --calibration-file r50/calib \
    --quantize-residual-skip --quantize-classifier \
    --llvmcpu-target-triple aarch64-linux-gnu
```

`--for-int8` prepares the model before importing it (batch pinned,
onnxruntime's `quant_pre_process`) and records the ONNX file it imported in
the module (`rocket.source_onnx`, with its sha256). `compile
--calibration-file` runs that file through onnxruntime over the given `.npy`
files (or directories of them), writes the ranges next to the module
(`resnet50.int8.npu.ranges.json`, or `--ranges-out`), and compiles with
them. The `--quantize-*` and `--place` options are the compile's own, so the
ranges always match the compile. The module is byte-identical to the
separate `calibrate` then `compile --quantize-ranges` build below, and a
`--no-offload` arm built with `--quantize-ranges` from that ranges file
quantizes the same way without calibrating again.
`quantize_prepare.py` here only writes the calibration inputs; with your
own `.npy` files, skip it. `compile` loads onnxruntime only when given
`--calibration-file`.

The next compile with the same import, options and inputs reuses that
ranges file instead of running onnxruntime again: the file records the
ONNX model's and the inputs' sha256 along with the onnxruntime version,
machine and thread count, and any difference recalibrates, with the reason
on stderr. `--recalibrate` forces a fresh run.

### Calibrating separately

The same build as separate steps, for reusing one ranges file across
option sets (`calibrate --also-output`) or keeping calibration off the
compile machine. One Python step
stays, because it is tensor I/O rather than quantization: pinning the batch,
running onnxruntime's `quant_pre_process`, and writing the calibration inputs
as `.npy`. Then `rocket calibrate` runs the model through
onnxruntime's own C library to get every range, and `compile
--quantize-ranges` quantizes the import with them. For ResNet50, with the
flags the [accuracy gate](accuracy-gate-imagenet.md) recommends:

```sh
C=tools/rocket
tools/quantize_prepare.py --input models/resnet50.f32.onnx --output r50/resnet50.prepared.onnx \
    --calibration-dir calib-images/ --torchvision-weights ResNet50_Weights.DEFAULT \
    --calibration-out r50/calib
tools/import_onnx.py r50/resnet50.prepared.onnx --out-dir r50
export ORT_DYLIB_PATH=$(tools/quantize_prepare.py --print-onnxruntime-lib)
"$C" calibrate r50/resnet50.prepared.mlir --onnx r50/resnet50.prepared.onnx \
    --calibration-inputs r50/calib --output r50/resnet50.ranges.json \
    --quantize-residual-skip --quantize-classifier
M=r50/resnet50.prepared
"$C" compile "$M.mlir" --output "$M.int8.npu.vmfb" \
    --quantize-ranges r50/resnet50.ranges.json --quantize-residual-skip --quantize-classifier \
    --llvmcpu-target-triple aarch64-linux-gnu
"$C" compile "$M.mlir" --output "$M.int8.cpu.vmfb" --no-offload \
    --quantize-ranges r50/resnet50.ranges.json --quantize-residual-skip --quantize-classifier \
    --llvmcpu-target-triple aarch64-linux-gnu
```

The two modules run and time as in steps 5 and 6. The input is still f32
(`1x3x224x224xf32`); the quantization is inside the module. The oracle is
the float model's, so compare argmax and judge the error against the
logits' spread: int8 moves logits by tenths, not thousandths.

- **The calibration images** are any few hundred from the training
  distribution that are not in your evaluation set. The accuracy gate uses
  500. `--torchvision-weights` preprocesses them with the weights' own eval
  transform (`tools/imagenet_preprocess.py`), which is what an
  `export_onnx.py` model expects. For any other preprocessing, write the
  `.npy` files yourself: one float32 sample per file, of the model's input
  shape, read in name order. `--calibration-npy` splits an already
  preprocessed `[N, ...]` array, and `--synthetic-calibration N` makes random
  inputs for bring-up only: such a model runs, but its accuracy is
  meaningless. Each source leaves a `calibration.json` beside the `.npy`
  files; the ranges file records it as `calibration_source` (`images:
  <weights>`, `npy: <file>`, `synthetic`, or `unmarked` for files written by
  hand), `audit` prints it, and `compile` and `audit` print a warning for
  any build whose ranges came from random inputs.
- **`calibrate` and `compile` take the same `--quantize-*` options.** The
  ranges file holds one range per tap, and which tensors are taps depends on
  `--quantize-residual-skip`, `--quantize-classifier` and
  `--quantize-exclude`. The file carries a fingerprint of the tap list, and
  a compile with different options, or of a different import, is refused.
  `--also-output OPTIONS=PATH` writes the file for another option set from
  the same run. `--quantize-per-tensor` changes no tap, so one file serves
  both weight modes.
- **Which options.** Per-channel weights are the default. For MobileNetV2
  pass only `--quantize-classifier`, the configuration the accuracy gate
  measured. Both options are lossy model changes that cost nothing
  measurable on ImageNet, and together they halve ResNet50's latency.
  `--quantize-per-tensor` costs 2 points of top-1 on ResNet50 and 5 on
  MobileNetV2. The numbers are in
  [accuracy-gate-imagenet.md](accuracy-gate-imagenet.md).
- **The ranges are deterministic.** `calibrate` runs onnxruntime on one
  intra-op thread by default, because its conv kernels split their reductions
  by thread count, and the ranges move by a few ulp with it. One thread
  gives the same file on any machine with the same onnxruntime build and CPU
  features. The file records the onnxruntime version, the CPU and the thread
  count.
- **onnxruntime is needed by `calibrate` only.** `compile` never loads it, and
  the board never needs it. Any `libonnxruntime.so` from 1.23 on works;
  `--onnxruntime-lib` or `$ORT_DYLIB_PATH` names it, and the line above finds
  the one in this Python's `onnxruntime` wheel.
- **Transformers.** `--quantize-matmul` (on `calibrate` and `compile`)
  quantizes MatMul and Gemm the way onnxruntime's `quantize_static` does for
  a transformer. `compile --data-type int8` turns it on by itself for any
  model with a MatMul or more than one Gemm (ViT, BERT, ConvNeXt; not a CNN
  whose one Gemm is its classifier); `--no-quantize-matmul` keeps them
  float. A model with several inputs takes one `.npz` per sample
  (`numpy.savez`, one array per input, by name). For BERT, from sentences:

  ```sh
  tools/quantize_prepare.py --calibration-text sentences.txt \
      --tokenizer google-bert/bert-base-uncased --sequence-length 128 --calibration-out bert/calib
  tools/import_onnx.py models/bert_base.f32.onnx --out-dir bert
  "$C" compile bert/bert_base.f32.mlir --output bert/bert.int8.npu.vmfb \
      --data-type int8 --quantize-matmul --calibration-file bert/calib \
      --llvmcpu-target-triple aarch64-linux-gnu
  ```

  Given the samples onnxruntime calibrated on, this builds exactly the model
  `quantize_static` writes ([int8-matmul-plan.md](int8-matmul-plan.md)).
  On SST-2 (`tools/accuracy_gate/sst2_gate.py`, a fine-tuned BERT-base) it
  scores 91.86% against f32's 92.43%; onnxruntime's own int8 of the same
  model scores 91.63%.
- **Limits.** Every tapped tensor must be f32. Without `--quantize-matmul`
  it quantizes Conv (with its Relu or Clip(0, 6) folded), max pooling,
  residual adds and a classifier Gemm, and no MatMul. No model over 2 GB
  (external data) has been run, and `calibrate` has only run on x86_64.
- **Bring your own quantized model.** A model that onnxruntime's own
  `quantize_static` already quantized skips all of this: import and compile
  it like a float model. `import_onnx.py` rewrites the QOperator form to QDQ
  on the way in (`tools/qoperator_expand.py`), and QDQ comes in as it is
  ([quantization-byo-measured.md](quantization-byo-measured.md)).

`tools/quantize_onnx_int8.py`, the Python quantizer this replaces, is frozen
as the reference the compiler's quantizer is gated against
([quantize-in-compiler-design.md](quantize-in-compiler-design.md)). Its
ranges come from onnxruntime's default thread count (one per physical
core), so they depend on the machine that ran it;
`calibrate --intra-op-threads 0` reproduces them on that machine.

## Measured results

Ten models through exactly this procedure, on `orangepi` (RK3588), Armbian
7.3.5, `rocket.ko` PPU + 600 MHz clock + 088, governor `performance`, IREE
v3.14.0. Medians with the warm-up discarded, each offload arm against its own
`--no-offload` baseline at the same allocation. All 20 arms agreed with the
f32 oracle on argmax, with 0 NPU timeouts.

**The numbers live in two places and this is not one of them**, so they cannot
drift apart here: `README.md`'s table is the current ten-model summary, and
[`iree-3.14-bump.md`](iree-3.14-bump.md#10-model-survey-vs-survey2026-11-25-main-orangepi-600-mhz-performance)
has the full run -- both core allocations, the per-op CPU site counts, and the
previous toolchain's figure beside each of today's.
[`survey-2026-11-25-main.md`](survey-2026-11-25-main.md) is the last run on
the 3.12 toolchain, kept for the comparison.

What to read in them:

**The ratio is against `--no-offload`, and the precision of the baseline is
part of the claim.** MobileNetV2's 4.1x is against the **fp16 export**
baseline, which is the arm the survey builds for it. The precision-matched
comparison is against the **f32 import**, and it was 10.0 ms against 30.9,
i.e. **3.1x** (ISSUES.md P7) -- measured on the 3.12 toolchain and not re-run
since, so quote it with that date. Both numbers are sound; an unlabelled one
is not, and this repository has had to correct exactly that confusion.

**Sites, not executables.** The transform spec routes every matched
convolution through a handful of fixed executables, so an executable count
understates the NPU badly, while IREE deduplicates identical CPU dispatches,
which overstates the CPU side.

**A model's CPU column is where the next work is.** The convolution networks
leave almost nothing behind (mobilenet_v2: four CPU dispatch sites in all),
while the transformers leave hundreds of element-wise, reduction, `rsqrt`,
`softmax`, transpose and `batch_matmul` sites -- which is why their ratios are
large and their absolute times are not. Of every candidate in all ten models,
exactly one was *declined*: BLIP's 768x30524 LM head, on the Cout cap
(`unvalidated_configuration`).

**Both allocations, because they disagree.** wide_resnet50_2 goes 24.2x at
four cores to 41.6x at eight, and BLIP's CPU arm is ~16% *faster* on eight
than on four. Quoting one allocation without saying which is how a number
becomes unreproducible.
