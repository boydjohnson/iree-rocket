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
//
// Also `transform.rocket.import_global`, the spec's import for a symbol with
// no regions (a `util.global`), which `transform.util.import_symbol` refuses.

#include "RocketTransformExtension.h"

#include <array>
#include <string>

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"

#include "RocketPlanQuery.h"
#include "RocketSections.h"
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

} // namespace

DiagnosedSilenceableFailure rocket_transform::MatchAdmittedOp::matchOperation(
    Operation *current, transform::TransformResults &results,
    transform::TransformState &state) {
  if (std::optional<std::string> placed = rocketSectionRefusal(current)) {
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
  if (std::optional<std::string> placed = rocketSectionRefusal(current)) {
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

DiagnosedSilenceableFailure rocket_transform::ImportGlobalOp::apply(
    transform::TransformRewriter &rewriter,
    transform::TransformResults &transformResults,
    transform::TransformState &state) {
  Operation *symbolOp = SymbolTable::lookupNearestSymbolFrom(*this, getSymbol());
  if (!symbolOp) {
    return emitDefiniteFailure() << "could not find symbol " << getSymbol();
  }
  if (symbolOp->getNumRegions() != 0) {
    return emitDefiniteFailure()
           << "symbol " << getSymbol()
           << " has regions; import it with transform.util.import_symbol";
  }
  StringRef name = getSymbol().getLeafReference();
  SmallVector<Operation *> results;
  for (Operation *payloadOp : state.getPayloadOps(getSymbolTable())) {
    if (!payloadOp->hasTrait<OpTrait::SymbolTable>()) {
      return emitDefiniteFailure()
             << "target " << payloadOp->getName() << " is not a symbol table";
    }
    SymbolTable symbolTable(payloadOp);
    if (Operation *existing = symbolTable.lookup(name)) {
      // Same op, same attributes and properties (which hold the global's
      // type, initial value and inlining policy): the spec's earlier import.
      if (existing->getName() != symbolOp->getName() ||
          existing->getAttrDictionary() != symbolOp->getAttrDictionary() ||
          existing->getPropertiesAsAttribute() !=
              symbolOp->getPropertiesAsAttribute()) {
        return emitDefiniteFailure()
               << "the payload already defines a different " << name;
      }
      results.push_back(existing);
      continue;
    }
    rewriter.setInsertionPointToStart(&payloadOp->getRegion(0).front());
    results.push_back(rewriter.clone(*symbolOp));
  }
  transformResults.set(cast<OpResult>(getClonedSymbol()), results);
  return DiagnosedSilenceableFailure::success();
}

void rocket_transform::ImportGlobalOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  transform::onlyReadsHandle(getSymbolTableMutable(), effects);
  transform::producesHandle(getOperation()->getOpResults(), effects);
  transform::modifiesPayload(effects);
}

LogicalResult rocket_transform::ImportGlobalOp::verify() {
  if (!SymbolTable::lookupNearestSymbolFrom(*this, getSymbol())) {
    return emitOpError() << "imports the undefined symbol " << getSymbol();
  }
  return success();
}

} // namespace mlir::iree_compiler::IREE::HAL

#define GET_OP_CLASSES
#include "RocketTransformOps.cpp.inc"
