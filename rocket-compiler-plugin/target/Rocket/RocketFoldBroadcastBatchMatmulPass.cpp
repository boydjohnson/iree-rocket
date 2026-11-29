// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Folds the batch of a `linalg.batch_matmul` whose right-hand operand is one
// rank-2 weight broadcast across that batch into the matmul's rows:
//
//   [B,M,K] x broadcast([K,N]) -> [B,M,N]
//     becomes  expand([B*M,K] x [K,N] -> [B*M,N])
//
// with a `tensor.collapse_shape` on the left operand and the accumulator and
// a `tensor.expand_shape` on the result. Every batch element multiplies by
// the same matrix, so stacking the batches' rows is exact. That is a
// row-major reshape of the activation, which costs nothing.
//
// This is how a linear layer over an image-shaped activation arrives.
// ConvNeXt's pointwise MLP is an ONNX `MatMul` of `[1,H,W,C]` by `[C,4C]`.
// torch-mlir lowers a rank-4 by rank-2 `aten.matmul` by materialising the
// weight broadcast to `[1,H,C,4C]`, collapsing the leading pair and emitting
// a `linalg.batch_matmul` over batch H. @match_rocket_matmul reads only
// `linalg.matmul`, so all 36 of ConvNeXt-Tiny's MLP matmuls stayed on the
// CPU, together with a copy of every weight H times over.
//
// A static export never shows this. onnxruntime's MatMulAddFusion rewrites
// the MatMul+Add as Reshape -> Gemm -> Reshape when every extent is known,
// and a Gemm imports as a plain matmul. Give the export a symbolic H/W
// (a shape set's dynamic export, or a runtime-shaped model) and the fusion
// declines. The survey measured that as 219 ms against 88.5 ms for the
// static export on the same build. The batch here is then H itself, which
// may be symbolic, so the collapse is built from mixed sizes rather than
// insisting on a static batch.
//
// Unlike `rocket-unbatch-matmul`, this adds no dispatches and is on by
// default. One batch matmul becomes one matmul, and the operand the
// hardware packs once is the original `[K,N]` weight. A batch matmul whose
// right operand really differs per batch element (attention's `Q K^T`) is
// not a broadcast and is left alone.
//
// A static *unit* batch is left alone too. A transformer's projection,
// `[1,T,C] x [C,C]`, arrives in exactly this broadcast form with batch 1,
// and the spec's unit-batch fold has always turned it into a plain matmul.
// That fold is scoped to functions that still hold a batch matmul, and it
// also collapses their elementwise ops' unit dims. Taking the unit batches
// here would change which functions it reaches, and so the IR every
// measured transformer (BERT, ViT, Qwen3, BLIP) hands to the matchers.
//
// Runs right after the first `linalg-specialize-generic-ops`, before the
// spec's unit-batch fold and before `rocket-record-conv-attrs`. By then the
// broadcast may be a `linalg.broadcast` or still the all-parallel copy
// `linalg.generic` torch-mlir wrote, so both are read.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

/// The rank-2 `[K, N]` tensor that `value` broadcasts across every leading
/// dimension, or null. Looks through `tensor.collapse_shape`s that merge
/// only leading dimensions, since torch-mlir collapses a rank-4 broadcast to
/// the batch matmul's rank 3.
static Value getBatchBroadcastSource(Value value) {
  while (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
    SmallVector<ReassociationIndices> groups =
        collapse.getReassociationIndices();
    int64_t sourceRank = collapse.getSrcType().getRank();
    if (groups.size() < 2 ||
        groups.back() != ReassociationIndices{sourceRank - 1} ||
        groups[groups.size() - 2] != ReassociationIndices{sourceRank - 2}) {
      return {};
    }
    value = collapse.getSrc();
  }
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() < 3) {
    return {};
  }
  int64_t rank = type.getRank();

  if (auto broadcast = value.getDefiningOp<linalg::BroadcastOp>()) {
    Value input = broadcast.getInput();
    if (cast<RankedTensorType>(input.getType()).getRank() != 2) {
      return {};
    }
    // `dimensions` lists the result dims the input does not have: exactly
    // the leading ones.
    ArrayRef<int64_t> dimensions = broadcast.getDimensions();
    if (dimensions.size() != static_cast<size_t>(rank - 2)) {
      return {};
    }
    for (int64_t i = 0; i < rank - 2; ++i) {
      if (dimensions[i] != i) {
        return {};
      }
    }
    return input;
  }

  auto generic = value.getDefiningOp<linalg::GenericOp>();
  if (!generic || generic.getNumDpsInputs() != 1 ||
      generic.getNumDpsInits() != 1 || generic.getNumLoops() != rank ||
      generic.getNumReductionLoops() != 0) {
    return {};
  }
  Value input = generic.getDpsInputOperand(0)->get();
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType || inputType.getRank() != 2 ||
      inputType.getElementType() != type.getElementType()) {
    return {};
  }
  MLIRContext *context = generic.getContext();
  AffineMap inputMap = AffineMap::get(rank, 0,
                                      {getAffineDimExpr(rank - 2, context),
                                       getAffineDimExpr(rank - 1, context)},
                                      context);
  SmallVector<AffineMap> maps = generic.getIndexingMapsArray();
  if (maps[0] != inputMap || !maps[1].isIdentity()) {
    return {};
  }
  // The body is exactly `yield %in`: a copy, not a cast or any arithmetic.
  Block &body = generic.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || body.getOperations().size() != 1 ||
      yield.getNumOperands() != 1 ||
      yield.getOperand(0) != body.getArgument(0)) {
    return {};
  }
  return input;
}

/// `[B, M, X]` as `[B*M, X]`, with the merged extent built from mixed sizes
/// so a symbolic batch or row count survives.
static SmallVector<OpFoldResult> mergedSizes(OpBuilder &builder, Location loc,
                                             Value value) {
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(builder, loc, value);
  std::optional<int64_t> batch = getConstantIntValue(sizes[0]);
  std::optional<int64_t> rows = getConstantIntValue(sizes[1]);
  OpFoldResult merged;
  if (batch && rows) {
    merged = builder.getIndexAttr(*batch * *rows);
  } else {
    merged = arith::MulIOp::create(
                 builder, loc,
                 getValueOrCreateConstantIndexOp(builder, loc, sizes[0]),
                 getValueOrCreateConstantIndexOp(builder, loc, sizes[1]))
                 .getResult();
  }
  return {merged, sizes[2]};
}

struct FoldBroadcastBatchMatmul : OpRewritePattern<linalg::BatchMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return rewriter.notifyMatchFailure(op, "not on tensors");
    }
    // A user-defined map is a transpose or a broadcast spelled as an
    // attribute: a different layout, which this rewrite does not reason
    // about.
    if (op.hasUserDefinedMaps()) {
      return rewriter.notifyMatchFailure(op, "non-default indexing maps");
    }
    if (op.getCast() != linalg::TypeFn::cast_signed) {
      return rewriter.notifyMatchFailure(op, "non-default cast");
    }
    Value lhs = op.getDpsInputOperand(0)->get();
    Value rhs = op.getDpsInputOperand(1)->get();
    Value init = op.getDpsInitOperand(0)->get();
    // The spec's unit-batch fold owns a static batch of one; see the header.
    if (cast<RankedTensorType>(lhs.getType()).getDimSize(0) == 1) {
      return rewriter.notifyMatchFailure(op, "unit batch is the spec's fold");
    }
    Value weight = getBatchBroadcastSource(rhs);
    if (!weight) {
      return rewriter.notifyMatchFailure(
          op, "right operand is not one matrix broadcast across the batch");
    }
    auto initType = cast<RankedTensorType>(init.getType());

    Location loc = op.getLoc();
    SmallVector<ReassociationIndices> rowsOfBatches = {{0, 1}, {2}};
    Value flatLhs =
        tensor::CollapseShapeOp::create(rewriter, loc, lhs, rowsOfBatches);

    // A zero-filled accumulator is rebuilt at the flat shape rather than
    // collapsed, so the matmul's init is the `linalg.fill` of a
    // `tensor.empty` it would have been as an imported Gemm.
    Value flatInit;
    auto fill = init.getDefiningOp<linalg::FillOp>();
    if (fill &&
        fill.getDpsInitOperand(0)->get().getDefiningOp<tensor::EmptyOp>()) {
      SmallVector<OpFoldResult> sizes = mergedSizes(rewriter, loc, init);
      Value empty = tensor::EmptyOp::create(rewriter, loc, sizes,
                                            initType.getElementType());
      flatInit = linalg::FillOp::create(rewriter, loc, fill.getInputs(),
                                        ValueRange{empty})
                     .getResult(0);
    } else {
      flatInit =
          tensor::CollapseShapeOp::create(rewriter, loc, init, rowsOfBatches);
    }

    auto matmul = linalg::MatmulOp::create(
        rewriter, loc, TypeRange{flatInit.getType()},
        ValueRange{flatLhs, weight}, ValueRange{flatInit});

    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        op, initType, matmul.getResult(0), rowsOfBatches,
        tensor::getMixedSizes(rewriter, loc, init));
    return success();
  }
};

struct RocketFoldBroadcastBatchMatmulPass
    : public PassWrapper<RocketFoldBroadcastBatchMatmulPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      RocketFoldBroadcastBatchMatmulPass)

  StringRef getArgument() const final {
    return "rocket-fold-broadcast-batch-matmul";
  }
  StringRef getDescription() const final {
    return "Folds the batch of a linalg.batch_matmul whose right operand is "
           "one rank-2 matrix broadcast across the batch into the rows of a "
           "single linalg.matmul, so the existing matmul matcher claims a "
           "linear layer over an image-shaped activation.";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<FoldBroadcastBatchMatmul>(context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketFoldBroadcastBatchMatmulPass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
