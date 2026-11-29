// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// `transform.rocket.match.admitted`: the one line every convolution and
// matmul matcher in rocket_conv2d_transform_spec.mlir carries, and the only
// shape predicate left in that file. It asks rocket-core two questions --
// did the planner refuse these extents (recorded ahead of the loop by
// rocket-plan-candidates as a `rocket.plan_refused` tag), and is this shape
// class inside the measured envelope (`rocket_admit_conv`, the ceilings
// that used to be `transform.iree.match.dim_bounds` lines here). See
// COMPILER_ROADMAP.md section 2 and rocket-core's `admission` module.

#include "RocketTransformExtension.h"

#include <array>
#include <string>

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/DialectRegistry.h"

#include "RocketPlanQuery.h"
#include "rocket_plan.h"

using namespace mlir;

namespace mlir::iree_compiler::IREE::HAL {

rocket_transform::RocketTransformExtension::RocketTransformExtension() {
  registerTransformOps<
#define GET_OP_LIST
#include "RocketTransformOps.cpp.inc"
      >();
}

void registerRocketTransformExtension(DialectRegistry &registry) {
  registry.addExtensions<rocket_transform::RocketTransformExtension>();
}

namespace {

/// The `rocket_plan_precision_e` a `precision` attribute spells, or nullopt
/// for an unrecognized spelling.
std::optional<uint32_t> precisionFromAttr(StringRef spelling) {
  if (spelling == "fp16") {
    return ROCKET_PLAN_PRECISION_FP16;
  }
  if (spelling == "int8_accumulator") {
    return ROCKET_PLAN_PRECISION_INT8_ACCUMULATOR;
  }
  if (spelling == "int8_requant") {
    return ROCKET_PLAN_PRECISION_INT8;
  }
  return std::nullopt;
}

/// `rocket-compiler --place` writes this on the top-level module: ONNX node
/// name -> the device a placement rule chose for it (`npu`, `cpu`, `gpu`).
/// agent-docs/device-placement-design.md, Phase 2.
constexpr StringLiteral kRocketSectionsAttrName = "rocket.sections";

void collectNodeNames(Location loc, SmallVectorImpl<StringRef> &names) {
  if (auto name = dyn_cast<NameLoc>(loc)) {
    names.push_back(name.getName().getValue());
  } else if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location member : fused.getLocations()) {
      collectNodeNames(member, names);
    }
  } else if (auto callSite = dyn_cast<CallSiteLoc>(loc)) {
    // A spec rewrite inlined from a template: the matched op is the caller.
    collectNodeNames(callSite.getCallee(), names);
    collectNodeNames(callSite.getCaller(), names);
  }
}

/// Why a placement rule keeps `op` off the NPU, if one does: some node its
/// location names was placed on another device. Rules travel by location
/// because the rewrites inside the spec rebuild ops and keep their locations,
/// not their attributes. Without the attribute (no `--place`) nothing is
/// refused, which keeps every existing build byte-identical.
std::optional<std::string> sectionRefusal(Operation *op) {
  if (!op) {
    return std::nullopt;
  }
  Operation *top = op;
  while (Operation *parent = top->getParentOp()) {
    top = parent;
  }
  auto sections = top->getAttrOfType<DictionaryAttr>(kRocketSectionsAttrName);
  if (!sections) {
    return std::nullopt;
  }
  SmallVector<StringRef> names;
  collectNodeNames(op->getLoc(), names);
  for (StringRef name : names) {
    auto device = dyn_cast_or_null<StringAttr>(sections.get(name));
    if (device && device.getValue() != "npu") {
      return ("ONNX node '" + name + "' is placed on the " + device.getValue() +
              " by --place")
          .str();
    }
  }
  return std::nullopt;
}

} // namespace

DiagnosedSilenceableFailure rocket_transform::MatchAdmittedOp::matchOperation(
    Operation *current, transform::TransformResults &results,
    transform::TransformState &state) {
  if (getNoOffload()) {
    // `rocket-compiler --no-offload`, which rewrites this attribute in.
    // Every matcher declines and the like-for-like CPU baseline keeps the
    // whole pipeline around the loop.
    return emitSilenceableError() << "offload is disabled for this build";
  }
  if (std::optional<std::string> placed = sectionRefusal(current)) {
    return emitSilenceableError() << *placed;
  }
  if (auto refused =
          current->getAttrOfType<StringAttr>(kRocketPlanRefusedAttrName)) {
    return emitSilenceableError()
           << "the shared planner refused this op: " << refused.getValue();
  }

  std::optional<RocketCandidate> candidate = readRocketCandidate(current);
  if (!candidate) {
    return emitSilenceableError()
           << "not a convolution or matmul the Rocket planner reads";
  }
  // The admission envelope is indexed by channels, kernel and stride (and a
  // matmul's row count), so a dynamic *spatial* extent is fine here. A
  // symbolic channel or row count is admitted against its range -- both
  // ends, see rocketAdmit -- when the import bounded it; one with no upper
  // bound, or a symbolic kernel, cannot be checked, and nothing downstream
  // would catch it: the planner defers a dynamic op to the runtime, which
  // would then have to fail a dispatch the compiler had already committed
  // to.
  if (candidate->channelsDynamic) {
    return emitSilenceableError()
           << kRocketUnboundedAdmissionMessage
           << ", so the op stays on the CPU";
  }

  uint32_t precision;
  if (StringAttr spelling = getPrecisionAttr()) {
    std::optional<uint32_t> named = precisionFromAttr(spelling.getValue());
    if (!named) {
      // A typo in the spec would otherwise silently pick a rung.
      return emitDefiniteFailure()
             << "unknown precision '" << spelling.getValue()
             << "'; expected fp16, int8_accumulator or int8_requant";
    }
    precision = *named;
  } else {
    std::string why;
    std::optional<uint32_t> derived = rocketPrecisionFor(*candidate, why);
    if (!derived) {
      return emitSilenceableError() << why;
    }
    precision = *derived;
  }

  std::array<char, 512> message{};
  uint32_t status =
      rocketAdmit(*candidate, precision, message.data(), message.size());
  if (status != ROCKET_PLAN_OK) {
    return emitSilenceableError()
           << "outside the Rocket admission envelope ["
           << rocket_plan_status_name(status) << "]: " << message.data();
  }
  return DiagnosedSilenceableFailure::success();
}

void rocket_transform::MatchAdmittedOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  transform::onlyReadsHandle(getOperandHandleMutable(), effects);
  transform::onlyReadsPayload(effects);
}

DiagnosedSilenceableFailure rocket_transform::MatchNpuSectionOp::matchOperation(
    Operation *current, transform::TransformResults &results,
    transform::TransformState &state) {
  if (std::optional<std::string> placed = sectionRefusal(current)) {
    return emitSilenceableError() << *placed;
  }
  return DiagnosedSilenceableFailure::success();
}

void rocket_transform::MatchNpuSectionOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  transform::onlyReadsHandle(getOperandHandleMutable(), effects);
  transform::onlyReadsPayload(effects);
}

DiagnosedSilenceableFailure rocket_transform::MatchDimBoundsOp::matchValue(
    Value current, transform::TransformResults &results,
    transform::TransformState &state) {
  auto shapedType = dyn_cast<ShapedType>(current.getType());
  if (!shapedType) {
    return emitSilenceableError()
           << "type " << current.getType() << " is not a shaped type";
  }
  int64_t dim = getDim();
  if (dim < 0 || dim >= shapedType.getRank()) {
    return emitSilenceableError()
           << "dim " << dim << " out of range for shaped type " << shapedType;
  }
  std::optional<int64_t> lb = getLowerBound();
  std::optional<int64_t> ub = getUpperBound();
  if (!lb && !ub) {
    return DiagnosedSilenceableFailure::success();
  }
  std::optional<RocketExtentRange> range = rocketExtentRange(current, dim);
  if (!range) {
    return emitSilenceableError()
           << "no constant bound on dim " << dim
           << " (a symbolic extent with no range; bound it at import with "
              "--dim NAME=LO:HI)";
  }
  if (lb && *lb > range->lo) {
    return emitSilenceableError()
           << "dim " << dim << " can be " << range->lo << ", not >= " << *lb;
  }
  if (ub && *ub < range->hi) {
    return emitSilenceableError()
           << "dim " << dim << " can be " << range->hi << ", not <= " << *ub;
  }
  return DiagnosedSilenceableFailure::success();
}

void rocket_transform::MatchDimBoundsOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  transform::onlyReadsHandle(getOperandHandleMutable(), effects);
  transform::onlyReadsPayload(effects);
}

DiagnosedSilenceableFailure rocket_transform::MatchElementwiseOp::matchOperation(
    Operation *current, transform::TransformResults &results,
    transform::TransformState &state) {
  std::optional<linalg::ElementwiseKind> want =
      linalg::symbolizeElementwiseKind(getKind());
  if (!want) {
    return emitDefiniteFailure()
           << "unknown elementwise kind '" << getKind() << "'";
  }
  auto elementwise = dyn_cast<linalg::ElementwiseOp>(current);
  if (!elementwise) {
    return emitSilenceableError() << "not a linalg.elementwise";
  }
  if (elementwise.getKind() != *want) {
    return emitSilenceableError()
           << "elementwise kind is "
           << linalg::stringifyElementwiseKind(elementwise.getKind())
           << ", not " << getKind();
  }
  if (!llvm::all_of(elementwise.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); })) {
    return emitSilenceableError() << "a non-identity indexing map";
  }
  return DiagnosedSilenceableFailure::success();
}

void rocket_transform::MatchElementwiseOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  transform::onlyReadsHandle(getOperandHandleMutable(), effects);
  transform::onlyReadsPayload(effects);
}

} // namespace mlir::iree_compiler::IREE::HAL

#define GET_OP_CLASSES
#include "RocketTransformOps.cpp.inc"
