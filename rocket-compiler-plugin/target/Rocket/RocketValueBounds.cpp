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
//
// Products. The analysis is linear: it bounds `h` and `w` but not `h * w`. A
// ViT-style token count is exactly that -- BLIP's vision tower runs
// `floor(h / 16) * floor(w / 16) + 1` tokens, an `affine.apply` of a product
// of two symbols, and every matmul after it has that row count. When the
// exact analysis finds no bound, `rocketExtentRange` falls back to interval
// arithmetic over the extent's definition: through `tensor.empty`, a
// destination-style op's init, casts, ties and reshapes to the index value
// that sizes it, then over `affine.apply` and the arith integer ops, with the
// exact analysis as every leaf. An interval bound is sound (each operand's
// range holds independently, so the product's does too) but not tight when
// operands are correlated; admission only ever needs a sound upper bound.

#include "RocketPlanQuery.h"

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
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

// --- The interval fallback (see the file comment). ---

// How far the fallback follows a definition before giving up.
constexpr int kIntervalDepth = 24;
// 2^53 - 1 is BindSymbolicShapes' stand-in for "no maximum" (and what
// `--dim NAME=?` writes): not a bound anything should be admitted on.
constexpr int64_t kNoMaximum = (int64_t{1} << 53) - 1;

struct Interval {
  int64_t lo, hi;
};

std::optional<Interval> exactBounds(const ValueBoundsConstraintSet::Variable &var) {
  ValueBoundsOptions options;
  options.closedUB = true;
  options.allowIntegerType = true;
  FailureOr<int64_t> hi = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::UB, var, /*stopCondition=*/nullptr, options);
  FailureOr<int64_t> lo = ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::LB, var, /*stopCondition=*/nullptr, options);
  if (failed(hi) || failed(lo) || *hi >= kNoMaximum || *lo > *hi) {
    return std::nullopt;
  }
  return Interval{*lo, *hi};
}

std::optional<Interval> add(Interval a, Interval b) {
  int64_t lo, hi;
  if (__builtin_add_overflow(a.lo, b.lo, &lo) || __builtin_add_overflow(a.hi, b.hi, &hi)) {
    return std::nullopt;
  }
  return Interval{lo, hi};
}

std::optional<Interval> sub(Interval a, Interval b) {
  int64_t lo, hi;
  if (__builtin_sub_overflow(a.lo, b.hi, &lo) || __builtin_sub_overflow(a.hi, b.lo, &hi)) {
    return std::nullopt;
  }
  return Interval{lo, hi};
}

std::optional<Interval> mul(Interval a, Interval b) {
  int64_t corners[4];
  if (__builtin_mul_overflow(a.lo, b.lo, &corners[0]) ||
      __builtin_mul_overflow(a.lo, b.hi, &corners[1]) ||
      __builtin_mul_overflow(a.hi, b.lo, &corners[2]) ||
      __builtin_mul_overflow(a.hi, b.hi, &corners[3])) {
    return std::nullopt;
  }
  return Interval{*std::min_element(corners, corners + 4), *std::max_element(corners, corners + 4)};
}

// Floor or ceiling division by a divisor known to be positive; monotone in
// the dividend, so the ends map to the ends.
std::optional<Interval> divide(Interval a, Interval b, bool ceil) {
  if (b.lo <= 0) {
    return std::nullopt;
  }
  auto floorDiv = [](int64_t n, int64_t d) { return n / d - ((n % d != 0) && (n < 0)); };
  auto ceilDiv = [](int64_t n, int64_t d) { return n / d + ((n % d != 0) && (n > 0)); };
  auto f = ceil ? +ceilDiv : +floorDiv;
  // Over positive divisors the extremes sit at the divisor's ends.
  int64_t candidates[4] = {f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)};
  return Interval{*std::min_element(candidates, candidates + 4),
                  *std::max_element(candidates, candidates + 4)};
}

std::optional<Interval> intervalOf(Value value, int depth);
std::optional<Interval> intervalOfDim(Value shaped, int64_t dim, int depth);

std::optional<Interval> intervalOfExpr(AffineExpr expr, ArrayRef<std::optional<Interval>> dims,
                                       ArrayRef<std::optional<Interval>> symbols) {
  if (auto constant = dyn_cast<AffineConstantExpr>(expr)) {
    return Interval{constant.getValue(), constant.getValue()};
  }
  if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
    return dims[dim.getPosition()];
  }
  if (auto symbol = dyn_cast<AffineSymbolExpr>(expr)) {
    return symbols[symbol.getPosition()];
  }
  auto binary = cast<AffineBinaryOpExpr>(expr);
  std::optional<Interval> lhs = intervalOfExpr(binary.getLHS(), dims, symbols);
  std::optional<Interval> rhs = intervalOfExpr(binary.getRHS(), dims, symbols);
  if (!lhs || !rhs) {
    return std::nullopt;
  }
  switch (binary.getKind()) {
  case AffineExprKind::Add:
    return add(*lhs, *rhs);
  case AffineExprKind::Mul:
    return mul(*lhs, *rhs);
  case AffineExprKind::FloorDiv:
    return divide(*lhs, *rhs, /*ceil=*/false);
  case AffineExprKind::CeilDiv:
    return divide(*lhs, *rhs, /*ceil=*/true);
  case AffineExprKind::Mod:
    // The remainder by a positive divisor lies in [0, divisor - 1].
    if (rhs->lo <= 0) {
      return std::nullopt;
    }
    return Interval{0, rhs->hi - 1};
  default:
    return std::nullopt;
  }
}

// The range of an index or integer value.
std::optional<Interval> intervalOf(Value value, int depth) {
  if (std::optional<Interval> exact = exactBounds(ValueBoundsConstraintSet::Variable(value))) {
    return exact;
  }
  if (depth <= 0) {
    return std::nullopt;
  }
  Operation *op = value.getDefiningOp();
  if (!op) {
    return std::nullopt;
  }
  auto operand = [&](unsigned i) { return intervalOf(op->getOperand(i), depth - 1); };
  if (auto apply = dyn_cast<affine::AffineApplyOp>(op)) {
    AffineMap map = apply.getAffineMap();
    SmallVector<std::optional<Interval>> dims, symbols;
    for (unsigned i = 0; i < map.getNumDims(); ++i) {
      dims.push_back(operand(i));
    }
    for (unsigned i = 0; i < map.getNumSymbols(); ++i) {
      symbols.push_back(operand(map.getNumDims() + i));
    }
    return intervalOfExpr(map.getResult(0), dims, symbols);
  }
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp, arith::ExtUIOp,
          arith::TruncIOp>(op)) {
    return operand(0);
  }
  // A shape query, as the demote and fusion rewrites size their new tensors.
  if (auto query = dyn_cast<tensor::DimOp>(op)) {
    std::optional<int64_t> index = query.getConstantIndex();
    if (!index) {
      return std::nullopt;
    }
    return intervalOfDim(query.getSource(), *index, depth - 1);
  }
  auto binary = [&](auto combine) -> std::optional<Interval> {
    std::optional<Interval> a = operand(0), b = operand(1);
    if (!a || !b) {
      return std::nullopt;
    }
    return combine(*a, *b);
  };
  if (isa<arith::AddIOp>(op)) {
    return binary(add);
  }
  if (isa<arith::SubIOp>(op)) {
    return binary(sub);
  }
  if (isa<arith::MulIOp>(op)) {
    return binary(mul);
  }
  if (isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(op)) {
    // Truncating division agrees with floor division on the non-negative
    // dividends an extent has; refuse a dividend that can be negative.
    return binary([&](Interval a, Interval b) -> std::optional<Interval> {
      if (!isa<arith::FloorDivSIOp>(op) && a.lo < 0) {
        return std::nullopt;
      }
      return divide(a, b, /*ceil=*/false);
    });
  }
  if (isa<arith::CeilDivSIOp, arith::CeilDivUIOp>(op)) {
    return binary([](Interval a, Interval b) { return divide(a, b, /*ceil=*/true); });
  }
  if (isa<arith::MaxSIOp, arith::MaxUIOp>(op)) {
    return binary([](Interval a, Interval b) -> std::optional<Interval> {
      return Interval{std::max(a.lo, b.lo), std::max(a.hi, b.hi)};
    });
  }
  if (isa<arith::MinSIOp, arith::MinUIOp>(op)) {
    return binary([](Interval a, Interval b) -> std::optional<Interval> {
      return Interval{std::min(a.lo, b.lo), std::min(a.hi, b.hi)};
    });
  }
  return std::nullopt;
}

// The range of `shaped`'s extent `dim`, found structurally: the index value
// that sizes it, or a product of the extents it collapses.
std::optional<Interval> intervalOfDim(Value shaped, int64_t dim, int depth) {
  auto type = cast<ShapedType>(shaped.getType());
  if (!type.isDynamicDim(dim)) {
    return Interval{type.getDimSize(dim), type.getDimSize(dim)};
  }
  if (std::optional<Interval> exact = exactBounds(ValueBoundsConstraintSet::Variable(shaped, dim))) {
    return exact;
  }
  if (depth <= 0) {
    return std::nullopt;
  }
  Operation *op = shaped.getDefiningOp();
  if (!op) {
    return std::nullopt;
  }
  if (auto empty = dyn_cast<tensor::EmptyOp>(op)) {
    return intervalOf(empty.getDynamicSize(dim), depth - 1);
  }
  if (auto cast = dyn_cast<tensor::CastOp>(op)) {
    return intervalOfDim(cast.getSource(), dim, depth - 1);
  }
  if (auto tie = dyn_cast<IREE::Flow::TensorTieShapeOp>(op)) {
    return intervalOf(tie.getDynamicDims()[type.getDynamicDimIndex(dim)], depth - 1);
  }
  if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op)) {
    std::optional<Interval> product = Interval{1, 1};
    // A local: ranging over an element of the temporary vector would read
    // it after it is destroyed (no lifetime extension through operator[]).
    SmallVector<ReassociationIndices> groups = collapse.getReassociationIndices();
    for (int64_t source : groups[dim]) {
      std::optional<Interval> part = intervalOfDim(collapse.getSrc(), source, depth - 1);
      if (!part || !(product = mul(*product, *part))) {
        return std::nullopt;
      }
    }
    return product;
  }
  if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op)) {
    SmallVector<OpFoldResult> sizes = expand.getMixedOutputShape();
    if (auto size = dyn_cast<Value>(sizes[dim])) {
      return intervalOf(size, depth - 1);
    }
    return std::nullopt;
  }
  // A destination-style op's result has its init's shape.
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
    auto result = cast<OpResult>(shaped);
    if (result.getResultNumber() < static_cast<unsigned>(dps.getNumDpsInits())) {
      return intervalOfDim(dps.getDpsInitOperand(result.getResultNumber())->get(), dim,
                           depth - 1);
    }
  }
  return std::nullopt;
}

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
  if (failed(hi) || *hi >= kNoMaximum) {
    // The linear analysis found nothing; a product of bounded extents still
    // has a bound (see the file comment).
    std::optional<Interval> interval = intervalOfDim(shaped, dim, kIntervalDepth);
    if (!interval || interval->hi >= kNoMaximum) {
      return std::nullopt;
    }
    int64_t floor = std::max<int64_t>(interval->lo, 1);
    if (interval->hi < floor) {
      return std::nullopt;
    }
    return RocketExtentRange{floor, interval->hi};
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
