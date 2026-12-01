// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The Rocket plugin's own transform-dialect matchers, registered as an
// extension of the transform dialect (RocketTransformExtension.cpp) so the
// transform spec can use them alongside `transform.iree.match.*`.

#ifndef ROCKET_COMPILER_PLUGIN_TARGET_ROCKET_ROCKETTRANSFORMOPS
#define ROCKET_COMPILER_PLUGIN_TARGET_ROCKET_ROCKETTRANSFORMOPS

include "mlir/Dialect/Transform/Interfaces/MatchInterfaces.td"
include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/IR/TransformTypes.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"

def Rocket_MatchAdmittedOp : Op<Transform_Dialect, "rocket.match.admitted",
    [IsolatedFromAbove,
     MatchOpInterface,
     SingleOpMatcher,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{Succeeds if the shared planner and the admission envelope
                  both accept the operation.}];
  let description = [{
    The one check every convolution and matmul matcher in
    `rocket_conv2d_transform_spec.mlir` carries. It asks `rocket-core` two
    separate questions, and declines if either says no.

    **Did the planner refuse these extents?** `rocket-plan-candidates` runs
    before the match loop, plans every candidate through `rocket-plan-ffi`
    and tags the refused ones `rocket.plan_refused`; this op declines a
    tagged op. An op that pass never saw, or one whose spatial extents are
    dynamic (which it defers to the runtime), carries no tag and passes this
    half.

    **Is the shape class characterized?** `rocket_admit_conv` /
    `rocket_admit_matmul` answer from `rocket_core::admission`, which is
    indexed by precision, kernel, stride and channel counts alone -- so it
    decides even when the spatial extents are still symbolic. These are the
    ceilings that used to be `transform.iree.match.dim_bounds` lines in this
    spec, two or three per matcher; keeping them in Rust is what lets the
    compiler and the HAL be checked against one table.

    `precision` names the rung the *lowering* will program, for the case
    where the operand types do not imply it: a requantized int8 convolution
    and an accumulator one are both `i8 x i8 -> i32` in the IR and have
    separate envelopes. Accepted spellings are `fp16`, `int8_accumulator`
    and `int8_requant`. Omitted, the rung is read from the operand types,
    which is right for every fp16 matcher.

    It also declines an op that `rocket-compiler`'s placement keeps off the
    NPU: every op under `rocket.no_npu` (`--cpu`), and an op whose location
    names a node `rocket.sections` places elsewhere (`--place`). See
    `RocketSections.h`.

    #### Return modes

    Succeeds if the payload op is admitted. Produces a silenceable failure
    naming the refusal otherwise, including when the handle's payload is not
    a convolution or matmul this dialect can read. Produces a definite
    failure if the handle is not associated with a single payload op.
  }];

  let arguments = (ins TransformHandleTypeInterface:$operand_handle,
                       OptionalAttr<StrAttr>:$precision);
  let assemblyFormat = "$operand_handle prop-dict attr-dict `:` type($operand_handle)";
  let extraClassDeclaration = SingleOpMatcher.extraDeclaration;

  let cppNamespace = "mlir::iree_compiler::IREE::HAL::rocket_transform";
}

def Rocket_MatchNpuSectionOp : Op<Transform_Dialect, "rocket.match.npu_section",
    [IsolatedFromAbove,
     MatchOpInterface,
     SingleOpMatcher,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{Succeeds unless a placement rule put the operation's ONNX
                  node on a device other than the NPU.}];
  let description = [{
    `rocket-compiler --place` writes `rocket.sections` on the top-level
    module: ONNX node name -> the device a rule chose (`npu`, `cpu`, `gpu`).
    This declines an op whose location names a node placed anywhere but the
    NPU, so the CPU keeps it (device-placement-design.md, Phase 2). It reads
    the location, not an attribute, because the rewrites inside the spec
    rebuild ops and keep their locations.

    `transform.rocket.match.admitted` runs the same check, so a convolution
    or matmul matcher needs nothing more. Every other matcher -- pooling and
    element-wise, which check extents with `transform.rocket.match.dim_bounds`
    on their operands, not on the op -- opens with this one.

    Without `rocket.sections` on the module it always succeeds, which keeps
    every build without `--place` byte-identical.

    #### Return modes

    Succeeds if no rule keeps the op off the NPU; a silenceable failure
    naming the node and the device otherwise. A definite failure if the
    handle is not associated with a single payload op.
  }];

  let arguments = (ins TransformHandleTypeInterface:$operand_handle);
  let assemblyFormat = "$operand_handle attr-dict `:` type($operand_handle)";
  let extraClassDeclaration = SingleOpMatcher.extraDeclaration;

  let cppNamespace = "mlir::iree_compiler::IREE::HAL::rocket_transform";
}

def Rocket_MatchDimBoundsOp : Op<Transform_Dialect, "rocket.match.dim_bounds",
    [IsolatedFromAbove,
     MatchOpInterface,
     SingleValueMatcher,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{Checks whether a dim's range is within given bounds.}];
  let description = [{
    `transform.iree.match.dim_bounds`, asked through the bound analysis
    admission uses (`rocketExtentRange`, RocketValueBounds.cpp). Same syntax,
    same answer on a static extent. On a symbolic one it can see what the
    IREE op cannot: torch's i64 extent arithmetic (`allowIntegerType`), and
    the plugin's `flow.tensor.tie_shape`, `arith.index_cast` and
    `tensor.reshape` models. So a pooling or element-wise matcher admits a
    model imported with `--dim NAME=LO:HI` when the whole range is inside
    its bounds (agent-docs/runtime-shapes-design.md, Phase 2).

    Succeeds when every value the dim can take is in `[umin, umax]`: the
    lower bound the analysis proves is at least `umin` and the upper bound
    at most `umax`. `none` leaves that side open.

    `rocket-compiler --no-offload` rewrites both bounds to an empty
    interval, as it does the IREE op's (`rocket-compiler/src/spec.rs`).

    #### Return modes

    Succeeds if the bounds hold, produces a silenceable failure naming the
    side that does not otherwise (including a dim with no provable bound),
    and a definite failure if the operand is not a single payload value.
  }];

  let arguments = (ins TransformValueHandleTypeInterface:$operand_handle,
                       I64Attr:$dim,
                       OptionalAttr<I64Attr>:$lower_bound,
                       OptionalAttr<I64Attr>:$upper_bound);
  // `<=` isn't a valid literal, hence `umin`/`umax`; the IREE op's spelling.
  let assemblyFormat = [{
    $operand_handle `[` $dim `]` `,` (`umin` `=` $lower_bound^):(`none`)?
    `,` (`umax` `=` $upper_bound^):(`none`)?  attr-dict `:` type($operand_handle)
  }];
  let extraClassDeclaration = SingleValueMatcher.extraDeclaration;

  let cppNamespace = "mlir::iree_compiler::IREE::HAL::rocket_transform";
}

def Rocket_MatchElementwiseOp : Op<Transform_Dialect, "rocket.match.elementwise",
    [IsolatedFromAbove,
     MatchOpInterface,
     SingleOpMatcher,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{Succeeds if the operation is a `linalg.elementwise` of the
                  given kind over identity indexing maps.}];
  let description = [{
    IREE 3.14's LLVM removed the named elementwise ops (`linalg.add`,
    `linalg.sub`, `linalg.mul`, ...); `linalg-specialize-generic-ops` now
    raises a single-op parallel generic to the category op
    `linalg.elementwise kind=#linalg.elementwise_kind<...>` instead. The
    spec's element-wise matchers used to say `operation_name ["linalg.add"]`;
    this is the same question asked of the category op.

    `kind` is the `ElementwiseKind` spelling (`add`, `sub`, `mul`, ...).
    Every indexing map must be the identity, which is what the removed named
    ops implied: the category op can also carry broadcasting maps and a
    hoisted scalar operand, and the Rocket element-wise kernels have one
    geometry for every operand.

    #### Return modes

    Succeeds on a match, produces a silenceable failure otherwise, and a
    definite failure for an unknown `kind` (a typo in the spec would
    otherwise silently match nothing).
  }];

  let arguments = (ins TransformHandleTypeInterface:$operand_handle,
                       StrAttr:$kind);
  let assemblyFormat = "$operand_handle prop-dict attr-dict `:` type($operand_handle)";
  let extraClassDeclaration = SingleOpMatcher.extraDeclaration;

  let cppNamespace = "mlir::iree_compiler::IREE::HAL::rocket_transform";
}

def Rocket_ImportGlobalOp : Op<Transform_Dialect, "rocket.import_global",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{Clones a region-free symbol, such as a `util.global`, from
                  the spec into each payload symbol table that lacks it.}];
  let description = [{
    `transform.util.import_symbol` is how the spec brings its `util.func`
    lowerings and their executables into the model, but it clones only ops
    that are isolated from above, and a `util.global` is not one. This is the
    same import for an op with no regions, which has no values to escape: the
    globals a spec function loads, such as the shared zero bias of the
    bias-less matmul and convolutions.

    It always behaves like `import_symbol ... if undefined`: a payload symbol
    of that name is kept and returned, provided it is the same kind of op with
    the same attributes. Anything else under that name is a definite failure,
    because the spec's loads would silently bind to it.

    #### Return modes

    Produces a definite failure if the symbol is missing from the spec, has
    regions, or clashes with a different payload op of the same name.
  }];

  let arguments = (ins TransformHandleTypeInterface:$symbol_table,
                       SymbolRefAttr:$symbol);
  let results = (outs TransformHandleTypeInterface:$cloned_symbol);
  let assemblyFormat = [{
    $symbol `into` $symbol_table attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;

  let cppNamespace = "mlir::iree_compiler::IREE::HAL::rocket_transform";
}

#endif // ROCKET_COMPILER_PLUGIN_TARGET_ROCKET_ROCKETTRANSFORMOPS
