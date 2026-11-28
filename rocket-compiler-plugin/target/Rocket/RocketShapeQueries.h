// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Shape queries are not consumers.
//
// A model imported with symbolic extents sizes every new tensor from
// `tensor.dim` of an existing one, so a value that has exactly one consumer
// in a static model has that consumer plus a handful of `tensor.dim` uses in
// a symbolic one. A rewrite that walks single-use chains (a pad below a
// transpose, a fused epilogue) then declines on exactly the models whose
// extents are not static -- and when it does fire, the queries keep the
// chain it replaced alive, so the old ops still run, on the CPU, beside the
// new ones (agent-docs/runtime-shapes-design.md, Phases 0 and 2).
//
// `hasOneDataUse` counts the uses that are not such queries, and
// `populateShapeQueryResolutionPatterns` adds the patterns that re-point each
// query at a value that dominates the producer (its init, its source plus
// the pad, its reassociation...), so a rewritten chain dies the way it does
// in a static model. With static extents there are no queries and neither
// changes anything.

#ifndef IREE_COMPILER_PLUGINS_TARGET_ROCKET_ROCKETSHAPEQUERIES_H_
#define IREE_COMPILER_PLUGINS_TARGET_ROCKET_ROCKETSHAPEQUERIES_H_

#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::iree_compiler::IREE::HAL::rocket_shape {

/// Whether `user` only asks for one of `value`'s extents.
inline bool isShapeQuery(Operation *user, Value value) {
  auto dim = dyn_cast<tensor::DimOp>(user);
  return dim && dim.getSource() == value && dim.getConstantIndex().has_value();
}

/// Whether `value` has exactly one use that is not a shape query.
inline bool hasOneDataUse(Value value) {
  unsigned uses = 0;
  for (OpOperand &use : value.getUses()) {
    if (!isShapeQuery(use.getOwner(), value) && ++uses > 1) {
      return false;
    }
  }
  return uses == 1;
}

/// `tensor.dim` of any result whose op can reify its shape becomes that
/// shape, in terms of the op's operands; `tensor.dim` of a DPS result
/// becomes `tensor.dim` of its init.
inline void populateShapeQueryResolutionPatterns(RewritePatternSet &patterns) {
  memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
  tensor::DimOp::getCanonicalizationPatterns(patterns, patterns.getContext());
}

} // namespace mlir::iree_compiler::IREE::HAL::rocket_shape

#endif // IREE_COMPILER_PLUGINS_TARGET_ROCKET_ROCKETSHAPEQUERIES_H_
