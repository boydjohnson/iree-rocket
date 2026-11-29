// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// What `rocket-compiler` tells the plugin about placement, and the one
// reading of it every consumer shares (agent-docs/device-placement-design.md,
// Phases 2 and 3). Three module attributes, all on the top-level module and
// all removed by the driver once the pin has run:
//
// - `rocket.sections`: ONNX node name -> the device a `--place` rule chose
//   (`npu`, `cpu`, `gpu`). An op whose location names a node placed off the
//   NPU is not Rocket's.
// - `rocket.numerics`: ONNX node name -> the float numerics a `--place` rule
//   chose for it (`fp16`, `f32`), for nodes of a QDQ model a rule takes out
//   of int8. The QDQ rewrites (`rocket-fuse-qdq-conv` and its siblings) leave
//   such a node in float, between its DequantizeLinear and QuantizeLinear,
//   and the driver has already removed the Q -> DQ pairs inside its section.
// - `rocket.no_npu`: the device set has no NPU (`--cpu`, `--gpu`, and their
//   old spelling `--no-offload`). No op is Rocket's, and the offload-only
//   rewrites (`rocket-block-diagonal-grouped-conv`,
//   `rocket-fold-constant-dequant`) stand down, so the CPU baseline is not
//   charged for work that only pays on the NPU.
// - `rocket.quantize_sections`: ONNX node name -> the device of the int8
//   section it is in (`npu`, `cpu`, or `default` for a node no rule placed),
//   when `--quantize-ranges` quantizes only part of a float model
//   (`rocket-quantize`, Phase 3 for float sections). Absent, the whole model
//   is quantized. `rocket-quantize` and `rocket-quantize-taps` read it, and
//   it is in the ranges file's fingerprint.
//
// Without them nothing changes, which keeps every build that asks for none
// byte-identical.

#ifndef IREE_ROCKET_SECTIONS_H_
#define IREE_ROCKET_SECTIONS_H_

#include <optional>
#include <string>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"

namespace mlir::iree_compiler::IREE::HAL {

inline constexpr llvm::StringLiteral kRocketSectionsAttrName = "rocket.sections";
inline constexpr llvm::StringLiteral kRocketNumericsAttrName = "rocket.numerics";
inline constexpr llvm::StringLiteral kRocketNoNpuAttrName = "rocket.no_npu";
inline constexpr llvm::StringLiteral kRocketQuantizeSectionsAttrName =
    "rocket.quantize_sections";

inline Operation *rocketTopLevel(Operation *op) {
  Operation *top = op;
  while (Operation *parent = top->getParentOp()) {
    top = parent;
  }
  return top;
}

/// Whether the device set this module is compiled for has no NPU.
inline bool rocketNpuExcluded(Operation *op) {
  return op && rocketTopLevel(op)->hasAttr(kRocketNoNpuAttrName);
}

/// Every `NameLoc` name in `loc`: through fused members, and through both
/// sides of a call site -- a spec rewrite inlined from a template has the
/// template as callee and the matched op as caller.
inline void rocketCollectNodeNames(Location loc,
                                   llvm::SmallVectorImpl<llvm::StringRef> &names) {
  if (auto name = dyn_cast<NameLoc>(loc)) {
    names.push_back(name.getName().getValue());
  } else if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location member : fused.getLocations()) {
      rocketCollectNodeNames(member, names);
    }
  } else if (auto callSite = dyn_cast<CallSiteLoc>(loc)) {
    rocketCollectNodeNames(callSite.getCallee(), names);
    rocketCollectNodeNames(callSite.getCaller(), names);
  }
}

/// Why `op` may not go to the NPU, if it may not: the device set has no NPU,
/// or some node its location names was placed elsewhere. Read from the
/// location, not an attribute, because the rewrites inside the spec rebuild
/// ops and keep only their locations.
inline std::optional<std::string> rocketSectionRefusal(Operation *op) {
  if (!op) {
    return std::nullopt;
  }
  Operation *top = rocketTopLevel(op);
  if (top->hasAttr(kRocketNoNpuAttrName)) {
    return std::string("the NPU is not in the device set");
  }
  auto sections = top->getAttrOfType<DictionaryAttr>(kRocketSectionsAttrName);
  if (!sections) {
    return std::nullopt;
  }
  llvm::SmallVector<llvm::StringRef> names;
  rocketCollectNodeNames(op->getLoc(), names);
  for (llvm::StringRef name : names) {
    auto device = dyn_cast_or_null<StringAttr>(sections.get(name));
    if (device && device.getValue() != "npu") {
      return ("ONNX node '" + name + "' is placed on the " + device.getValue() +
              " by --place")
          .str();
    }
  }
  return std::nullopt;
}

/// The float numerics a `--place` rule chose for some node `op`'s location
/// names, if one did: a QDQ rewrite must leave `op` in float.
inline std::optional<std::string> rocketFloatNumerics(Operation *op) {
  if (!op) {
    return std::nullopt;
  }
  auto numerics =
      rocketTopLevel(op)->getAttrOfType<DictionaryAttr>(kRocketNumericsAttrName);
  if (!numerics) {
    return std::nullopt;
  }
  llvm::SmallVector<llvm::StringRef> names;
  rocketCollectNodeNames(op->getLoc(), names);
  for (llvm::StringRef name : names) {
    if (auto choice = dyn_cast_or_null<StringAttr>(numerics.get(name))) {
      return ("ONNX node '" + name + "' runs " + choice.getValue() +
              " by --place")
          .str();
    }
  }
  return std::nullopt;
}

} // namespace mlir::iree_compiler::IREE::HAL

#endif // IREE_ROCKET_SECTIONS_H_
