// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Keeps a Rocket dispatch whose every operand is a constant out of IREE's
// compile-time evaluation, so it runs on the NPU like any other.
//
// `flow.dispatch` is a pure op, so IREE's ConstExprAnalysis calls one
// const-expr when all its operands are. Once the spec has inlined the
// @call_rocket_* shims, that is true of a Rocket matmul over two weights:
// SigLIP's attention-pooling probe through its query projection, DETR's
// object queries through the first decoder layer's projections, a
// Conformer's relative-position table through `linear_pos`.
// HoistIntoGlobals then moves the dispatch into an initializer, and
// JitGlobals compiles that initializer for the host alone, where the
// dispatch's `#hal.device.affinity<@rocket_device>` names a device the JIT
// module does not have:
//
//   error: 'util.global.load' op undefined global: @rocket_device
//
// 11 of 592 graphs in the 2026-12 onnx-community survey failed this way
// (SigLIP x5, DETR x2, RT-DETR v2, Parakeet, Nemotron-ASR, Feather). Turning
// const-eval off compiles them, but it also leaves every weight it would
// have folded unfolded, and rocket-pack-weights then packs none of them.
//
// This pass puts a `util.optimization_barrier` on one tensor operand of each
// such dispatch. The barrier is not const-expr, so neither is the dispatch:
// the constant feeding the barrier is still hoisted and folded, and the
// dispatch reads it at run time. Only dispatches ConstExprAnalysis calls
// const-expr are touched, so every other model's IR is unchanged. Of a chain
// of them, only the first gets a barrier: the rest read its result and are
// runtime work already. IREE drops the barriers with its other compiler
// hints before serialization.
//
// Runs from the transform spec, after it has inlined the shims (before
// that the operands are function arguments, and nothing is const-expr) and
// after its last rewrite.

#include "RocketDispatchQuery.h"

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Util/Analysis/Constant/ConstExpr.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

struct RocketKeepConstDispatchesAtRuntimePass
    : public PassWrapper<RocketKeepConstDispatchesAtRuntimePass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      RocketKeepConstDispatchesAtRuntimePass)

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<IREE::Util::UtilDialect>();
  }

  StringRef getArgument() const final {
    return "rocket-keep-const-dispatches-at-runtime";
  }
  StringRef getDescription() const final {
    return "Puts a util.optimization_barrier on a tensor operand of every "
           "Rocket dispatch whose operands are all constants, so const-eval "
           "leaves it to run on the NPU instead of JIT-compiling it for the "
           "host, where @rocket_device does not exist.";
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();

    // Collected first: the analysis is invalid once the IR changes.
    SmallVector<IREE::Flow::DispatchOp> constant;
    {
      IREE::Util::ConstExprAnalysis analysis(module);
      module.walk([&](IREE::Flow::DispatchOp dispatchOp) {
        if (rocket_query::rocketTarget(dispatchOp) &&
            analysis.isConstExprOperation(dispatchOp)) {
          constant.push_back(dispatchOp);
        }
      });
    }

    // In program order (the walk visits a block's ops in order), so a
    // dispatch downstream of one already guarded is seen after it.
    llvm::DenseSet<Operation *> guarded;
    unsigned count = 0;
    for (IREE::Flow::DispatchOp dispatchOp : constant) {
      llvm::SetVector<Operation *> slice;
      (void)getBackwardSlice(dispatchOp.getOperation(), &slice);
      if (llvm::any_of(slice, [&](Operation *op) { return guarded.contains(op); })) {
        continue;
      }
      OpOperand *operand = nullptr;
      for (OpOperand &candidate : dispatchOp->getOpOperands()) {
        if (isa<RankedTensorType>(candidate.get().getType())) {
          operand = &candidate;
          break;
        }
      }
      if (!operand) {
        continue;
      }
      OpBuilder builder(dispatchOp);
      auto barrier = IREE::Util::OptimizationBarrierOp::create(
          builder, dispatchOp.getLoc(), ValueRange{operand->get()});
      operand->set(barrier.getResult(0));
      guarded.insert(dispatchOp);
      ++count;
    }

    if (count > 0) {
      mlir::emitRemark(module.getLoc())
          << "rocket-keep-const-dispatches-at-runtime: " << count
          << " Rocket dispatch(es) over constants kept out of const-eval";
    }
  }
};

static PassRegistration<RocketKeepConstDispatchesAtRuntimePass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
