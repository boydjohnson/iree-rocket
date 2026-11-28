// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Bounds on symbolic extents, for admission (agent-docs/runtime-shapes-design.md,
// Phase 1).
//
// A model imported with a ranged `dim_param` carries the range from the
// entry function down: the import writes `torch.symbolic_int` +
// `torch.bind_symbolic_shape`, IREE's BindSymbolicShapes turns those into
// `util.assume.int` on the argument's dims and a `flow.tensor.tie_shape`
// tying them back on, and every later extent is computed from those dims.
// `ValueBoundsConstraintSet` can follow that computation to a constant
// bound, given two things upstream does not provide:
//
//   * a model for `flow.tensor.tie_shape`, whose result's dynamic dims *are*
//     its dim operands -- without it the analysis stops at the argument and
//     never sees the assumption (DYNAMIC_SHAPES.md DS1, option 1);
//   * a model for `arith.index_cast` / `index_castui`. Torch computes output
//     extents in i64 (`aten.size.int` is an i64, the conv formula is i64
//     `floordivsi`), so every extent passes index -> i64 -> index. Upstream
//     models the i64 arithmetic itself (with `allowIntegerType`) but not the
//     casts in and out of it, and the chain breaks at the first one.
//
//   * a model for `tensor.reshape` whose shape operand is a
//     `tensor.from_elements`: result dim i *is* element i. ONNX `Reshape`
//     with a computed target (BERT's attention output, `[1, seq, 768]` built
//     from `Shape`/`Gather`/`Concat`) lowers to exactly that, and without it
//     the projection that follows has an M no analysis can bound.
//
// All three are equalities. The casts assume, as the analysis does for all
// integer arithmetic under `allowIntegerType`, that nothing overflows --
// which for a tensor extent is a property of the program, not a guess.

#include "RocketPlanQuery.h"

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

struct TieShapeValueBounds
    : public ValueBoundsOpInterface::ExternalModel<TieShapeValueBounds,
                                                   IREE::Flow::TensorTieShapeOp> {
  void populateBoundsForShapedValueDim(Operation *op, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    auto tie = cast<IREE::Flow::TensorTieShapeOp>(op);
    auto type = cast<ShapedType>(tie.getResult().getType());
    // The tie does not change the tensor: its result has its operand's dims.
    cstr.bound(value)[dim] == cstr.getExpr(tie.getOperand(), dim);
    if (type.isDynamicDim(dim)) {
      cstr.bound(value)[dim] ==
          tie.getDynamicDims()[type.getDynamicDimIndex(dim)];
    } else {
      cstr.bound(value)[dim] == type.getDimSize(dim);
    }
  }
};

struct ReshapeValueBounds
    : public ValueBoundsOpInterface::ExternalModel<ReshapeValueBounds,
                                                   tensor::ReshapeOp> {
  void populateBoundsForShapedValueDim(Operation *op, Value value, int64_t dim,
                                       ValueBoundsConstraintSet &cstr) const {
    auto reshape = cast<tensor::ReshapeOp>(op);
    auto type = cast<ShapedType>(reshape.getResult().getType());
    if (!type.isDynamicDim(dim)) {
      cstr.bound(value)[dim] == type.getDimSize(dim);
      return;
    }
    auto elements = reshape.getShape().getDefiningOp<tensor::FromElementsOp>();
    if (!elements || static_cast<int64_t>(elements.getElements().size()) !=
                         type.getRank()) {
      return;
    }
    Value extent = elements.getElements()[dim];
    if (!extent.getType().isIntOrIndex()) {
      return;
    }
    cstr.bound(value)[dim] == cstr.getExpr(extent);
  }
};

template <typename CastOp>
struct IndexCastValueBounds
    : public ValueBoundsOpInterface::ExternalModel<IndexCastValueBounds<CastOp>,
                                                   CastOp> {
  void populateBoundsForIndexValue(Operation *op, Value value,
                                   ValueBoundsConstraintSet &cstr) const {
    auto castOp = cast<CastOp>(op);
    cstr.bound(value) == cstr.getExpr(castOp.getIn());
  }
};

} // namespace

void registerRocketValueBoundsModels(DialectRegistry &registry) {
  registry.addExtension(
      +[](MLIRContext *context, IREE::Flow::FlowDialect *) {
        IREE::Flow::TensorTieShapeOp::attachInterface<TieShapeValueBounds>(
            *context);
      });
  registry.addExtension(+[](MLIRContext *context, tensor::TensorDialect *) {
    tensor::ReshapeOp::attachInterface<ReshapeValueBounds>(*context);
  });
  registry.addExtension(+[](MLIRContext *context, arith::ArithDialect *) {
    arith::IndexCastOp::attachInterface<
        IndexCastValueBounds<arith::IndexCastOp>>(*context);
    arith::IndexCastUIOp::attachInterface<
        IndexCastValueBounds<arith::IndexCastUIOp>>(*context);
  });
}

std::optional<RocketExtentRange> rocketExtentRange(Value shaped, int64_t dim) {
  auto type = dyn_cast<ShapedType>(shaped.getType());
  if (!type || dim < 0 || dim >= type.getRank()) {
    return std::nullopt;
  }
  if (!type.isDynamicDim(dim)) {
    return RocketExtentRange{type.getDimSize(dim), type.getDimSize(dim)};
  }
  ValueBoundsOptions options;
  options.closedUB = true;
  options.allowIntegerType = true;
  FailureOr<int64_t> hi = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::UB, {shaped, dim}, /*stopCondition=*/nullptr,
      options);
  // 2^53 - 1 is BindSymbolicShapes' stand-in for "no maximum" (and what
  // `--dim NAME=?` writes): not a bound anything should be admitted on.
  constexpr int64_t kNoMaximum = (int64_t{1} << 53) - 1;
  if (failed(hi) || *hi >= kNoMaximum) {
    return std::nullopt;
  }
  FailureOr<int64_t> lo = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::LB, {shaped, dim}, /*stopCondition=*/nullptr,
      options);
  // An extent is at least 1 whatever the analysis can prove; upstream's
  // BindSymbolicShapes discards torch's min_val and assumes exactly that.
  int64_t floor = succeeded(lo) ? std::max<int64_t>(*lo, 1) : 1;
  if (*hi < floor) {
    return std::nullopt;
  }
  return RocketExtentRange{floor, *hi};
}

} // namespace mlir::iree_compiler::IREE::HAL
