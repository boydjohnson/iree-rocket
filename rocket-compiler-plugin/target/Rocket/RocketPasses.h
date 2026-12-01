// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Factories for the Rocket plugin passes that RocketTarget.cpp adds to an
// IREE pass pipeline itself. The two rocket-annotate-*-placement passes are
// deliberately absent: those are only ever reached by name, through
// rocket_conv2d_transform_spec.mlir's transform.apply_registered_pass, so
// their PassRegistration is the whole interface.

#ifndef ROCKET_COMPILER_PLUGIN_TARGET_ROCKET_ROCKETPASSES_H_
#define ROCKET_COMPILER_PLUGIN_TARGET_ROCKET_ROCKETPASSES_H_

#include <memory>
#include <string>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::IREE::HAL {

// Rewrites `torch.operator "onnx.ConvInteger"` into quantized torch ops.
// Only built when IREE_INPUT_TORCH is enabled -- see target/Rocket's
// CMakeLists.txt and the ROCKET_ENABLE_ONNX_INPUT define it sets.
std::unique_ptr<Pass> createRocketExpandOnnxConvIntegerPass();

// What `rocket-quantize` quantizes beyond convolutions, and what it leaves
// alone (agent-docs/quantize-in-compiler-design.md). These are the
// `--quantize-*` flags of rocket-compiler.
struct QuantizeOptions {
  // Read each residual Add's float skip operand back through its int8
  // quantization (`--quantize-residual-skip`).
  bool residualSkip = false;
  // Quantize the classifier tail: the pool's residual Add, the global
  // average pool, the Flatten and the Gemm (`--quantize-classifier`).
  bool classifier = false;
  // One int8 weight scale per convolution instead of one per output channel
  // (`--quantize-per-tensor`, the script's `--no-per-channel`): each conv
  // becomes the `onnx.QLinearConv` ORT's QOperator quantizer writes. It
  // changes no tap, so it is not part of the ranges file's fingerprint.
  bool perTensor = false;
  // Also quantize MatMul and Gemm the way ORT's `quantize_static` does for a
  // transformer (QDQ, S8S8, per-channel, op types MatMul and Gemm): int8
  // asymmetric activations on every input and output, per-channel int8
  // weights, an int32 Gemm bias (`--quantize-matmul`;
  // agent-docs/int8-matmul-plan.md).
  bool matmul = false;
  // Nodes to leave float, as `Op:ordinal` (`Conv:0` is the first onnx.Conv
  // in program order) or the ONNX node name the import kept as a location.
  llvm::SmallVector<std::string> exclude;
};

// One tensor that needs a calibrated range. Keyed by program order: the
// |ordinal|-th `onnx.<op>` in the function, and which of its values
// (`input<i>`, `result0`, or `product` for a classifier Gemm's pre-bias
// MatMul result).
struct QuantTap {
  unsigned index = 0;
  std::string op;
  unsigned ordinal = 0;
  std::string slot;
  // The tapped value (for `product`, the Gemm result, which has its type).
  Value value;
  Operation *owner = nullptr;
  // The ONNX node name, when the import kept it.
  std::string name;
};

// The ordered tap list for |module| under |options|: what both
// `rocket-quantize-taps` writes and `rocket-quantize` reads ranges for, so
// the two cannot disagree about what a tap index means.
FailureOr<llvm::SmallVector<QuantTap>>
collectQuantTaps(ModuleOp module, const QuantizeOptions &options);

// rocket-quantize with the ranges file at |rangesPath|.
std::unique_ptr<Pass> createRocketQuantizePass(const QuantizeOptions &options,
                                               llvm::StringRef rangesPath);

} // namespace mlir::iree_compiler::IREE::HAL

#endif // ROCKET_COMPILER_PLUGIN_TARGET_ROCKET_ROCKETPASSES_H_
