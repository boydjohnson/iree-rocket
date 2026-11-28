// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Defers an attention softmax's normalisation past the matmul that consumes
// it:
//
//   E = exp(X - rowmax(X))                       E = exp(X - rowmax(X))
//   P = E / l            (l per row)       ->    N = f16(E) . V
//   O = f16(P) . V                               O = N / l
//
// The two are equal in exact arithmetic for any `l` that is constant along
// the row, because the row is the contraction dimension. What changes is
// where the divide runs: on the [.., M, N] probabilities before, on the
// [.., M, D] output after. Attention has N keys and D head channels, so this
// pays exactly when N > D -- BLIP's vision tower divides 577x577 per head
// today and 577x64 after.
//
// The divide is not the main saving. IREE recognises the decomposed chain as
// `linalg.softmax` and runs it as one dispatch that computes `exp` twice
// (once for the sum, once for the quotient). Once the quotient is gone, what
// is left is a max reduction and an `exp` that the AV matmul's producer and
// the sum share, and the CPU's softmax time drops by about 40%.
// agent-docs/blip-attention-cpu-ops.md section 5 (D1) has the kernel A/B:
// 26.3 -> 22.9 ms per BLIP vision layer on four A76s.
//
// Numerics. `E` is at most 1 because the subtrahend is a row max of the same
// tensor (any initial value of that reduction only raises it), so `f16(E)`
// cannot overflow, and it is never smaller than the `f16(E / l)` it replaces
// (`l >= 1` for a softmax), so it loses no more to underflow. Section 4 of the
// same doc measured the rewrite on BLIP's real activations: max error over
// sd 2.70e-2 before and after at the worst layer.
//
// What is matched, all on tensors, everything else declined:
//
//   %m   = generic reduction over the last dim of %x, combiner maximumf
//          (result 0; ONNX's ReduceMax lowers with an extra argmax result)
//   %e   = exp(%x - expand?(%m))               two elementwise generics
//   %p   = %e / %l, %l broadcast along the last dim
//   %p16 = truncf(%p)
//   %o   = linalg.batch_matmul(collapse_shape?(%p16), %v)
//
// with %p, %p16 and the collapse each used once, the collapse keeping the
// last (contraction) dimension in a group of its own, and the matmul's
// accumulator in %l's element type. Runs before
// `rocket-expand-gemv-to-matmul` and so before `rocket-unbatch-matmul`, which
// then splits the rewritten matmul like any other.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

/// The single non-yield op of a generic's body, or null.
static Operation *singleBodyOp(linalg::GenericOp op) {
  Block &body = op.getRegion().front();
  if (body.getOperations().size() != 2) {
    return nullptr;
  }
  return &body.front();
}

static bool allParallel(linalg::GenericOp op) {
  return llvm::all_of(op.getIteratorTypesArray(), [](utils::IteratorType t) {
    return t == utils::IteratorType::parallel;
  });
}

/// True if `map` reads a row-constant operand of a rank-`rank` iteration
/// space: (d0, .., d{r-1}) -> (d0, .., d{r-2}) or (d0, .., d{r-2}, 0) over a
/// unit last extent.
static bool isRowBroadcast(AffineMap map, Type type, unsigned rank) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || map.getNumDims() != rank || rank < 2) {
    return false;
  }
  unsigned results = map.getNumResults();
  if (results != rank - 1 && results != rank) {
    return false;
  }
  for (unsigned i = 0; i + 1 < rank; ++i) {
    if (map.getResult(i) != getAffineDimExpr(i, map.getContext())) {
      return false;
    }
  }
  if (results == rank) {
    auto last = dyn_cast<AffineConstantExpr>(map.getResult(rank - 1));
    if (!last || last.getValue() != 0 ||
        tensorType.getDimSize(rank - 1) != 1) {
      return false;
    }
  }
  return true;
}

/// An all-parallel binary generic `a <op> broadcast(b)` with `a` read by the
/// identity map. Returns {a, b} or {}.
template <typename BinaryOp>
static std::optional<std::pair<Value, Value>>
matchRowBinary(linalg::GenericOp op) {
  if (!op || !op.hasPureTensorSemantics() || op.getNumDpsInputs() != 2 ||
      op.getNumDpsInits() != 1 || !allParallel(op)) {
    return std::nullopt;
  }
  auto binary = dyn_cast_or_null<BinaryOp>(singleBodyOp(op));
  if (!binary) {
    return std::nullopt;
  }
  Block &body = op.getRegion().front();
  if (binary.getLhs() != body.getArgument(0) ||
      binary.getRhs() != body.getArgument(1)) {
    return std::nullopt;
  }
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  unsigned rank = op.getNumLoops();
  if (!maps[0].isIdentity() || !maps[2].isIdentity() ||
      !isRowBroadcast(maps[1], op.getDpsInputs()[1].getType(), rank)) {
    return std::nullopt;
  }
  return std::make_pair(op.getDpsInputs()[0], op.getDpsInputs()[1]);
}

/// An all-parallel unary generic whose body is one `UnaryOp` of the input.
template <typename UnaryOp>
static Value matchUnary(linalg::GenericOp op) {
  if (!op || !op.hasPureTensorSemantics() || op.getNumDpsInputs() != 1 ||
      op.getNumDpsInits() != 1 || !allParallel(op)) {
    return {};
  }
  auto unary = dyn_cast_or_null<UnaryOp>(singleBodyOp(op));
  if (!unary || unary->getOperand(0) != op.getRegion().front().getArgument(0)) {
    return {};
  }
  if (!llvm::all_of(op.getIndexingMapsArray(),
                    [](AffineMap m) { return m.isIdentity(); })) {
    return {};
  }
  return op.getDpsInputs()[0];
}

/// True if `value` (through an optional expand_shape) is result 0 of a
/// last-dimension max reduction over `source`.
static bool isRowMaxOf(Value value, Value source) {
  if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
    value = expand.getSrc();
  }
  auto reduce = value.getDefiningOp<linalg::GenericOp>();
  if (!reduce || !reduce.hasPureTensorSemantics() ||
      cast<OpResult>(value).getResultNumber() != 0 ||
      reduce.getNumDpsInputs() != 1 || reduce.getDpsInputs()[0] != source) {
    return false;
  }
  SmallVector<utils::IteratorType> iterators =
      reduce.getIteratorTypesArray();
  unsigned rank = iterators.size();
  for (unsigned i = 0; i < rank; ++i) {
    auto want = i + 1 == rank ? utils::IteratorType::reduction
                              : utils::IteratorType::parallel;
    if (iterators[i] != want) {
      return false;
    }
  }
  SmallVector<AffineMap> maps = reduce.getIndexingMapsArray();
  if (!maps[0].isIdentity() ||
      !isRowBroadcast(maps[1], reduce.getDpsInits()[0].getType(), rank)) {
    return false;
  }
  // The value yielded for result 0 must be max(in, acc0).
  Block &body = reduce.getRegion().front();
  auto yield = cast<linalg::YieldOp>(body.getTerminator());
  Operation *combiner = yield.getOperand(0).getDefiningOp();
  if (!isa_and_nonnull<arith::MaximumFOp, arith::MaxNumFOp>(combiner)) {
    return false;
  }
  Value in = body.getArgument(0);
  Value acc = body.getArgument(reduce.getNumDpsInputs());
  Value a = combiner->getOperand(0), b = combiner->getOperand(1);
  return (a == in && b == acc) || (a == acc && b == in);
}

struct DeferSoftmaxNormalization : OpRewritePattern<linalg::BatchMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (!matmul.hasPureTensorSemantics() || matmul.hasUserDefinedMaps()) {
      return rewriter.notifyMatchFailure(matmul, "not a plain batch_matmul");
    }
    Value lhs = matmul.getDpsInputs()[0];
    Value rhs = matmul.getDpsInputs()[1];
    Value init = matmul.getDpsInits()[0];
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto initType = dyn_cast<RankedTensorType>(init.getType());
    if (!lhsType || !initType || !lhsType.hasStaticShape() ||
        !initType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(matmul, "dynamic extents");
    }
    // Pays only when the row being normalised is longer than the output row
    // the divide moves to: N keys against D head channels.
    if (lhsType.getDimSize(2) <= initType.getDimSize(2)) {
      return rewriter.notifyMatchFailure(matmul, "contraction not longer "
                                                 "than the output row");
    }

    // Optional collapse between the narrowed probabilities and the matmul.
    tensor::CollapseShapeOp collapse = lhs.getDefiningOp<tensor::CollapseShapeOp>();
    Value narrowed = lhs;
    SmallVector<ReassociationIndices> groups;
    if (collapse) {
      if (!collapse->hasOneUse()) {
        return rewriter.notifyMatchFailure(matmul, "collapse has other uses");
      }
      narrowed = collapse.getSrc();
      groups = collapse.getReassociationIndices();
    }
    auto truncGeneric = narrowed.getDefiningOp<linalg::GenericOp>();
    Value probabilities = matchUnary<arith::TruncFOp>(truncGeneric);
    if (!probabilities || !truncGeneric->hasOneUse()) {
      return rewriter.notifyMatchFailure(matmul, "lhs is not a single-use "
                                                 "truncf generic");
    }
    auto pType = cast<RankedTensorType>(probabilities.getType());
    unsigned rank = pType.getRank();
    if (!collapse) {
      if (rank != 3) {
        return rewriter.notifyMatchFailure(matmul, "rank-3 lhs expected");
      }
      groups = {{0}, {1}, {2}};
    }
    // The contraction dimension must stay a group of its own, so the
    // per-row divisor lines up with the matmul's (batch, row) indices.
    if (groups.size() != 3 || groups[2].size() != 1 ||
        groups[2][0] != static_cast<int64_t>(rank) - 1) {
      return rewriter.notifyMatchFailure(matmul, "collapse merges the "
                                                 "contraction dimension");
    }

    auto divGeneric = probabilities.getDefiningOp<linalg::GenericOp>();
    auto quotient = matchRowBinary<arith::DivFOp>(divGeneric);
    if (!quotient || !divGeneric->hasOneUse()) {
      return rewriter.notifyMatchFailure(matmul, "no single-use row divide");
    }
    auto [numerator, divisor] = *quotient;
    auto divisorType = cast<RankedTensorType>(divisor.getType());
    if (divisorType.getElementType() != initType.getElementType()) {
      return rewriter.notifyMatchFailure(matmul, "divisor and accumulator "
                                                 "element types differ");
    }

    // The numerator must be exp(x - rowmax(x)): bounded by 1, so its f16
    // rounding cannot overflow.
    auto expGeneric = numerator.getDefiningOp<linalg::GenericOp>();
    Value shifted = matchUnary<math::ExpOp>(expGeneric);
    if (!shifted) {
      return rewriter.notifyMatchFailure(matmul, "numerator is not exp");
    }
    auto difference =
        matchRowBinary<arith::SubFOp>(shifted.getDefiningOp<linalg::GenericOp>());
    if (!difference || !isRowMaxOf(difference->second, difference->first)) {
      return rewriter.notifyMatchFailure(matmul, "exp argument is not "
                                                 "x - rowmax(x)");
    }

    // The divisor as [batch, row], matching the matmul result's first two
    // dimensions. Checked in full before anything is created.
    SmallVector<ReassociationIndices> divisorGroups = {groups[0], groups[1]};
    if (divisorType.getRank() == static_cast<int64_t>(rank)) {
      divisorGroups[1].push_back(rank - 1);
    } else if (divisorType.getRank() != static_cast<int64_t>(rank) - 1) {
      return rewriter.notifyMatchFailure(matmul, "unexpected divisor rank");
    }
    for (unsigned g = 0; g < 2; ++g) {
      int64_t extent = 1;
      for (int64_t d : divisorGroups[g]) {
        extent *= divisorType.getDimSize(d);
      }
      if (extent != initType.getDimSize(g)) {
        return rewriter.notifyMatchFailure(matmul, "divisor does not collapse "
                                                   "to [batch, row]");
      }
    }
    bool collapseDivisor =
        divisorGroups[0].size() != 1 || divisorGroups[1].size() != 1;

    Location loc = matmul.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type narrowType = lhsType.getElementType();

    // f16(E), shaped like the old narrowed probabilities.
    auto eNarrowType = RankedTensorType::get(pType.getShape(), narrowType);
    Value eEmpty = tensor::EmptyOp::create(rewriter, loc, pType.getShape(),
                                           narrowType);
    AffineMap identity = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<utils::IteratorType> parallel(rank,
                                              utils::IteratorType::parallel);
    auto eNarrow = linalg::GenericOp::create(
        rewriter, loc, TypeRange{eNarrowType}, ValueRange{numerator},
        ValueRange{eEmpty}, ArrayRef<AffineMap>{identity, identity}, parallel,
        [&](OpBuilder &b, Location l, ValueRange args) {
          Value t = arith::TruncFOp::create(b, l, narrowType, args[0]);
          linalg::YieldOp::create(b, l, t);
        });
    Value newLhs = eNarrow.getResult(0);
    if (collapse) {
      newLhs = tensor::CollapseShapeOp::create(rewriter, loc, lhsType, newLhs,
                                               groups);
    }

    auto rowType = RankedTensorType::get(
        {initType.getDimSize(0), initType.getDimSize(1)},
        divisorType.getElementType());
    Value rows = divisor;
    if (collapseDivisor) {
      rows = tensor::CollapseShapeOp::create(rewriter, loc, rowType, divisor,
                                             divisorGroups);
    }

    auto newMatmul = linalg::BatchMatmulOp::create(
        rewriter, loc, TypeRange{initType}, ValueRange{newLhs, rhs},
        ValueRange{init});
    Value outEmpty = tensor::EmptyOp::create(
        rewriter, loc, initType.getShape(), initType.getElementType());
    AffineMap id3 = rewriter.getMultiDimIdentityMap(3);
    AffineMap row3 = AffineMap::get(
        3, 0, {getAffineDimExpr(0, context), getAffineDimExpr(1, context)},
        context);
    auto normalized = linalg::GenericOp::create(
        rewriter, loc, TypeRange{initType},
        ValueRange{newMatmul.getResult(0), rows}, ValueRange{outEmpty},
        ArrayRef<AffineMap>{id3, row3, id3},
        SmallVector<utils::IteratorType>(3, utils::IteratorType::parallel),
        [&](OpBuilder &b, Location l, ValueRange args) {
          Value q = arith::DivFOp::create(b, l, args[0], args[1]);
          linalg::YieldOp::create(b, l, q);
        });
    rewriter.replaceOp(matmul, normalized.getResult(0));
    return success();
  }
};

struct RocketDeferSoftmaxNormalizationPass
    : public PassWrapper<RocketDeferSoftmaxNormalizationPass,
                         OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      RocketDeferSoftmaxNormalizationPass)

  StringRef getArgument() const final {
    return "rocket-defer-softmax-normalization";
  }
  StringRef getDescription() const final {
    return "Moves an attention softmax's per-row divide past the batch_matmul "
           "that consumes it, onto the [.., M, D] output, when the key count "
           "exceeds the head dimension (agent-docs/blip-attention-cpu-ops.md "
           "D1).";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<DeferSoftmaxNormalization>(context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketDeferSoftmaxNormalizationPass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
