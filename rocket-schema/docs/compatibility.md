# Compatibility policy

## Ownership

`schema/rocket_executable_def.fbs` owns the binary structure and enum values.
The C++ compiler and Rust runtime must use generated bindings rather than
duplicating field offsets, tag values, or byte order.

The schema does not own Rocket hardware limits. Runtime semantic validation
remains authoritative because malformed or unsupported executables must never
reach register-command construction.

## Versioning

`RKT1` is the major wire-format identifier.

Changes that FlatBuffers readers can safely ignore are compatible within
`RKT1`. Examples include adding a field to the end of a table with a safe
default or adding a new member to `KernelDef`.

Changes that alter existing field meaning, scalar type, enum value, or default
require a new file identifier such as `RKT2` and a new HAL executable format
string. Fields and enum values must not be removed or reused.

`Conv2DDef.pad_top` and `pad_left` were added compatibly with a zero default.
Readers interpret an older `RKT1` executable that omits them as an unpadded
convolution. Each leading value is applied symmetrically to the trailing side,
matching the current two-value Rocket `ConvShape` model.

`Conv2DDef.epilogue_add` and `epilogue_activation` were added compatibly,
defaulting to `false` and `NONE`. An older `RKT1` executable that omits them
is a plain convolution. With `epilogue_add` set the dispatch takes one more
read-only binding -- the skip tensor, in the output's own geometry, between
the bias and the output -- and after the convolution's tiles one EW task
adds it to the output cube, applying `epilogue_activation` in the EW core.
Only `NONE` and `RELU` are meaningful there (the EW core has no RELUX
ceiling on the wire), and only the fp16 precision is validated: the EW task
reads the convolution's cube as an fp16 feature cube, which the fp16 output
cube is. An older runtime that does not know the fields decodes the
executable as a plain convolution and would then bind the skip as the
output; a producer must not emit them for a runtime that predates them.

`Precision.INT8_ACCUMULATOR` was appended as enum value 2. Existing INT8 and
FP16 values retain their wire encodings; older runtimes reject the unknown
value rather than interpreting it as a different precision.

`PoolingDef` and `MatmulDef` were appended to `KernelDef` as union tags 3 and
4. `Conv2DDef` keeps tag 1 and `FullyConnectedDef` keeps tag 2. A union tag
is wire-format ABI -- an executable built by an older compiler names its
kernel by that number -- so the members must never be reordered, and
`kernel_union_tags_are_stable` in `tests/compiler_fixture.rs` is what says so.

`FullyConnectedDef` is **deprecated but retained**. No compiler ever emitted
it: "fully connected" is not an operation in MLIR's `linalg` dialect, which
is what IREE hands this backend, and what arrives is `linalg.matmul`.
`MatmulDef` is that operation. Producers must stop emitting
`FullyConnectedDef`; consumers should keep decoding it until no old vmfb
artifacts remain, and must not reuse its tag when they stop.

`PoolingMethod` has no `SUM`. The PPU has no sum mode -- its average is a
multiply by a per-axis reciprocal held as `fp16(65536/k)`, and a divisor of
one would need 65536, past fp16's 65504 ceiling. Since `linalg` has no
average pool either (an ONNX `AveragePool` arrives as `linalg.pooling_*_sum`
plus a separate divide), recognizing that pair as an average is the
compiler's job. Adding `SUM` here would create a wire state no runtime can
execute.

`Conv2DDef.groups` was added compatibly with a default of 1, which is the
dense convolution every older `RKT1` executable means. A value above 1 runs
the convolution as one job of dense per-channel-slice tasks
(`rocket_core::grouped::GroupedConv`), and the weights binding is then the
grouped packed stream, slice after slice -- so `groups` > 1 requires
`weights_packed`, and the compiler refuses to serialize one without it. A
reader refuses a grouped executable it cannot slice (not fp16, depthwise, a
residual epilogue, or channels that do not split into whole atoms) rather
than running it dense against a stream packed for slices.

`Conv2DDef.packed_filter` and `MatmulDef.packed_filter` (struct
`PackedFilter`: input channels, output channels, kernel height and width)
were added compatibly as optional trailing fields. With `weights_packed`
they name the filter the stream was packed for; a matmul's is `[K, N, 1, 1]`.
The executable lists those extents as runtime dimensions, so a reader that
has the field refuses a dispatch resolving to any other filter
(`INVALID_ARGUMENT`). A reader also refuses the field without
`weights_packed`, and on a matmul any kernel but 1x1. An older executable
omits the field, and the reader then checks only that the weights binding is
exactly the stream the dispatch's shape packs to. An older reader ignores the
field. A producer gives each packed filter shape its own executable, so one
value holds for every dispatch of it.

`Conv2DDef.lut_function` (enum `LutFunction`, `NONE` or `GELU`) and
`lut_input_scale` were added compatibly as trailing fields, with
`Conv2DQuantParam.LUT_INPUT_SCALE` appended as value 3. `GELU` puts the
function into the requantized convolution's own DPU pass through the LUT:
the argument is `lut_input_scale` times the BS stage's output and the
`output_scale` push constant becomes the function's real output scale, not a
ratio. A reader that has the field accepts it on the requantized matmul path
only (a dense, unpadded, stride-1 1x1 convolution of input height 1, with
runtime output scale) and refuses an unknown function. **An older reader
ignores the field and runs the plain requantization at the wrong scale**, so a
producer must not emit `GELU` for a runtime that predates it; it also lists
`LUT_INPUT_SCALE`, which an older reader refuses outright, so in practice the
executable fails to load there rather than computing the wrong thing.

`ElementwiseUnaryDef`, `ElementwiseLutDef` and `ElementwiseBinaryDef` were
appended to `KernelDef` as union tags 5, 6 and 7. Same rule as tags 3 and 4:
the members must never be reordered, and `kernel_union_tags_are_stable` says
so.

`EwUnaryOp` and `EwBinaryOp` are two enums rather than one `EwOp`. A single
list spanning both tables would let a producer name `ADD` in an
`ElementwiseUnaryDef` -- a wire state no runtime can execute, which is the
same objection that keeps `SUM` out of `PoolingMethod`. Each enum is closed
over what its own table can run. 

`EwBinaryOp` has no `DIV`. `ew_alu_algo = 3` is the one TRM-documented binary
opcode with no hardware evidence anywhere in this project, and
`iree-rocket-hal`'s own `EwBinaryOp` does not carry it either.

Element-wise operator values are independent of the EW ALU's `ew_alu_algo`
register opcodes, and here that independence is load-bearing rather than
stylistic: the conv+add sweep found real `rknn-toolkit2` compiles route an
int8 subtraction as `algo = 2` (Add) with a negated scale rather than
`algo = 4`, so the register value is not a function of the logical operation
alone. `elementwise_op_values_are_stable` pins the wire values.

`ElementwiseBinaryDef` first shipped with no precision field, for a
narrower reason than the unary table's. `iree-rocket-hal`'s `EwAddShape`
*did* carry an int8 branch; what it did not carry was confirmation. Its
`EW_CVT_SCALE` and `OUT_CVT_SCALE` ratio semantics were inferred from
register shape rather than checked against a known value, and putting
`precision` and the int8 scale fields on the wire then would have shipped
that inference as an ABI. The policy was to append them once the int8 ADD
was confirmed, and that is what happened: with the int8 residual add
measured on the board (2026-11-24, #66), `ElementwiseBinaryDef.precision`,
`relu` and `runtime_quantization` were added compatibly, defaulting to
`FP16`, `false` and empty, so an older `RKT1` executable is the fp16 op it
always was. With `precision = INT8` (ADD only -- `MUL` still has no int8
recipe in any capture) the six `ElementwiseQuantParam` fields arrive as push
constants after the runtime dimensions and before the trailing layout word.
An older runtime does not know these fields and would run an int8
executable as fp16 with its push-constant count off by six; it refuses the
dispatch on that count, which is the failure a new vmfb on an old runtime
should produce.

`ElementwiseBinaryDef` does not broadcast. Both operands and the result share
the one width/height/channels, which is why there is no per-operand shape; a
producer that wants broadcasting must materialize it.

`ElementwiseUnaryDef` has **no precision field**, deliberately. The unary EW
task shape is fp16 only: `iree-rocket-hal`'s `EwUnaryShape` ships no int8
branch because no capture confirms an int8 zero-point/scale recipe for it,
and this project does not ship an int8 branch with no hardware evidence
behind it. A precision field would be a wire state the runtime must refuse.
If an int8 recipe is ever established, appending the field then is the
compatible move; declaring it now is not.

`ElementwiseLutDef` has no precision field for the mirror-image reason: the
LUT path is int8 by construction. The curve is evaluated on the dequantized
real value, so `input_scale`/`input_zero_point` are not optional metadata --
they are how an input reaches the table's fixed domain at all.

`ElementwiseLutDef`'s zero points carry the **decoded** value as a
two's-complement `int32` in a `uint32`, the convention `Conv2DQuantParam`
documents, not the `0x80`-biased raw register form `LutShape` happens to
take. The runtime applies that bias. `iree-rocket-hal` supports decoded zero
points of -128, -2, 0 and 127 only, which is the set its captures confirm the
`BN_ALU` operand formula against; the runtime rejects anything else rather
than programming an unverified operand.

`PoolingDef` deliberately omits the pad fill value that `PoolingShape`
carries. It is the reduction's identity element and follows from `method`
and `precision`, so the runtime derives it; a wire field would let a
producer send a max pool a fill of zero and silently change its answer at
the border.

The IREE `iree_flatbuffer_file_header_t` version remains `0`. The FlatBuffer
file identifier carries the Rocket format version.

## Runtime dimensions

`Conv2DDef.runtime_dimensions` is an optional ordered mapping from dispatch
push-constant ordinals to logical shape fields. Existing executables omit the
vector and remain fully static.

Each vector entry consumes one 32-bit push constant. The corresponding scalar
field in `Conv2DDef` must be zero and is replaced with the nonzero runtime
value before semantic validation. Entries must be known and unique, and the
runtime must reject missing, extra, zero, or hardware-invalid values.

The vector supports input/output width, height, channels, and filter width and
height. Batch remains fixed at one; stride, dilation, depthwise mode, numeric
parameters, and precision remain executable properties.

`ElementwiseUnaryDef.runtime_dimensions` and
`ElementwiseLutDef.runtime_dimensions` share one enum, `ElementwiseDimension`,
covering width, height and channels. Sharing is safe here in a way it is not
elsewhere: both tables name the same three fields with the same meaning. These
ops have no reduction, so input and output geometry are identical and there is
no output extent that could disagree with the derived one -- which is why
there is no elementwise counterpart to `Conv2DDimension`'s retired
`OUTPUT_WIDTH`/`OUTPUT_HEIGHT` values.

`PoolingDef.runtime_dimensions` and `MatmulDef.runtime_dimensions` follow the
same contract with their own enums. `PoolingDimension` covers input width and
height, channels, kernel width and height, and both strides -- but **not
padding**, which is 0..=7 on this hardware, means different things per pooling
method, and is not varied per dispatch by any measured model.
`MatmulDimension` covers `M`, `K` and `N`.

`Conv2DDimension`, `PoolingDimension` and `MatmulDimension` are separate types
on purpose. They index different tables and their numeric values are
independent; nothing may assume, for example, that `INPUT_WIDTH` is 0 in more
than one of them because it happens to be so today. `ElementwiseDimension` is
shared between the two element-wise tables only because those tables name an
identical field set, not because sharing is the default.

## Export ordinals

`ExecutableDef.exports` is in canonical IREE export ordinal order. The
compiler must reject missing or duplicate ordinals while serializing. The
runtime must require the FlatBuffer export count to equal the executable
layout export count.

`ExportDef.name` is diagnostic metadata. Dispatch selects an export by ordinal,
not by name.

## Migration from the manual format

The existing `rocket-conv2d-v1` payload is:

```text
[tag 3][84-byte little-endian ConvShape record]
```

It describes only one convolution and relies on separately maintained C++ and
Rust layouts. `RKT1` replaces that payload; it is not byte-compatible with it.

During migration, use a distinct HAL executable format string so the driver
can route old and new payloads explicitly. Remove the legacy decoder only
after old VMFB artifacts are no longer supported.

## Required tests

Consumers should share binary golden fixtures produced from this schema:

- C++ producer to Rust verifier/reader.
- Rust producer to FlatCC verifier/reader, if Rust serialization is needed.
- Multiple exports preserve ordinal order.
- Every enum value maps to the expected runtime value.
- Missing required fields, invalid unions, and truncated buffers are rejected.
- Structurally valid but hardware-invalid convolution shapes are rejected by
  runtime semantic validation.
- Runtime dimension mappings reject unknown or duplicate fields and dispatches
  reject missing, extra, zero, or hardware-invalid push constants.
