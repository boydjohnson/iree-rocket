// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "RocketPlanQuery.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include "rocket_plan.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

int64_t dim(ShapedType type, unsigned index, bool &dynamic) {
  int64_t extent = type.getDimSize(index);
  if (ShapedType::isDynamic(extent)) {
    dynamic = true;
  }
  return extent;
}

void readSteps(Operation *op, StringRef name, int64_t &h, int64_t &w) {
  auto attr = op->getAttrOfType<DenseIntElementsAttr>(name);
  if (!attr || attr.getNumElements() != 2) {
    return;
  }
  auto values = attr.getValues<int64_t>();
  h = values[0];
  w = values[1];
}

} // namespace

std::optional<RocketCandidate> readRocketCandidate(Operation *op) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  // Every candidate kind takes exactly one input, one filter and one init;
  // a fill or a cast generic has fewer and must not be indexed.
  if (!linalgOp || linalgOp.getNumDpsInputs() != 2 ||
      linalgOp.getNumDpsInits() != 1) {
    return std::nullopt;
  }
  auto input = dyn_cast<RankedTensorType>(linalgOp.getDpsInputs()[0].getType());
  auto filter =
      dyn_cast<RankedTensorType>(linalgOp.getDpsInputs()[1].getType());
  auto output =
      dyn_cast<RankedTensorType>(linalgOp.getDpsInits()[0].getType());
  if (!input || !filter || !output) {
    return std::nullopt;
  }
  Value inputValue = linalgOp.getDpsInputs()[0];
  Value filterValue = linalgOp.getDpsInputs()[1];
  // Where each admission axis is read from, resolved to a range after the
  // switch: {operand, dimension}.
  std::pair<Value, int64_t> inAxis, outAxis, rowsAxis;
  RocketCandidate c;
  c.inputElement = input.getElementType();
  c.filterElement = filter.getElementType();
  c.outputElement = output.getElementType();
  bool &dyn = c.dynamic;
  // The channel counts and the kernel are read through this instead, so a
  // convolution with dynamic spatial extents still has a usable admission
  // query. `dyn` stays the planner's stricter flag: it is set by everything
  // including these.
  bool &chan = c.channelsDynamic;
  auto both = [&](ShapedType type, unsigned index) {
    int64_t extent = dim(type, index, dyn);
    if (ShapedType::isDynamic(extent)) {
      chan = true;
    }
    return extent;
  };
  bool recognized =
      llvm::TypeSwitch<Operation *, bool>(op)
          .Case<linalg::Conv2DNhwcHwcfOp>([&](auto) {
            c.kind = "dense_conv2d";
            c.layout = "nhwc";
            inAxis = {inputValue, 3};
            outAxis = {filterValue, 3};
            c.batch = dim(input, 0, dyn);
            c.height = dim(input, 1, dyn);
            c.width = dim(input, 2, dyn);
            c.inChannels = both(input, 3);
            c.kernelHeight = both(filter, 0);
            c.kernelWidth = both(filter, 1);
            c.outChannels = both(filter, 3);
            c.outHeight = dim(output, 1, dyn);
            c.outWidth = dim(output, 2, dyn);
            return true;
          })
          .Case<linalg::Conv2DNchwFchwOp>([&](auto) {
            c.kind = "dense_conv2d";
            c.layout = "nchw";
            inAxis = {inputValue, 1};
            outAxis = {filterValue, 0};
            c.batch = dim(input, 0, dyn);
            c.inChannels = both(input, 1);
            c.height = dim(input, 2, dyn);
            c.width = dim(input, 3, dyn);
            c.outChannels = both(filter, 0);
            c.kernelHeight = both(filter, 2);
            c.kernelWidth = both(filter, 3);
            c.outHeight = dim(output, 2, dyn);
            c.outWidth = dim(output, 3, dyn);
            return true;
          })
          .Case<linalg::DepthwiseConv2DNhwcHwcOp>([&](auto) {
            c.kind = "depthwise_conv2d";
            c.layout = "nhwc";
            inAxis = {inputValue, 3};
            outAxis = inAxis;
            c.depthwise = true;
            c.batch = dim(input, 0, dyn);
            c.height = dim(input, 1, dyn);
            c.width = dim(input, 2, dyn);
            c.inChannels = both(input, 3);
            c.kernelHeight = both(filter, 0);
            c.kernelWidth = both(filter, 1);
            c.outChannels = c.inChannels;
            c.outHeight = dim(output, 1, dyn);
            c.outWidth = dim(output, 2, dyn);
            return true;
          })
          .Case<linalg::DepthwiseConv2DNchwChwOp>([&](auto) {
            c.kind = "depthwise_conv2d";
            c.layout = "nchw";
            inAxis = {inputValue, 1};
            outAxis = inAxis;
            c.depthwise = true;
            c.batch = dim(input, 0, dyn);
            c.inChannels = both(input, 1);
            c.height = dim(input, 2, dyn);
            c.width = dim(input, 3, dyn);
            c.kernelHeight = both(filter, 1);
            c.kernelWidth = both(filter, 2);
            c.outChannels = c.inChannels;
            c.outHeight = dim(output, 2, dyn);
            c.outWidth = dim(output, 3, dyn);
            return true;
          })
          .Case<linalg::MatmulOp>([&](linalg::MatmulOp matmul) {
            c.kind = "matmul";
            c.layout = "row_major";
            rowsAxis = {inputValue, 0};
            inAxis = {inputValue, 1};
            outAxis = {filterValue, 1};
            c.matmul = true;
            // [M,K] x [K,N]: M is the convolution width, K/N the channels.
            c.width = dim(input, 0, dyn);
            c.height = 1;
            c.inChannels = both(input, 1);
            c.outChannels = both(filter, 1);
            c.outWidth = dim(output, 0, dyn);
            c.outHeight = 1;
            // M is a spatial extent for the planner and an admission axis
            // for the envelope (rowsAxis, resolved below), so a symbolic M
            // defers planning and needs a bound to be admitted.
            if (matmul.hasUserDefinedMaps()) {
              c.formProblem = "user-defined indexing maps (a transposed or "
                              "broadcast operand); the FC lowering takes "
                              "row-major [M,K] x [K,N] only";
            }
            return true;
          })
          .Default([](Operation *) { return false; });
  if (!recognized) {
    return std::nullopt;
  }
  if (!c.matmul) {
    readSteps(op, "strides", c.strideH, c.strideW);
    readSteps(op, "dilations", c.dilationH, c.dilationW);
  }
  // The admission axes as ranges. A symbolic channel count or row count is
  // admissible when it has an upper bound; a symbolic kernel never is (the
  // envelope is indexed by it, and weights are constants in every model
  // this targets).
  bool admissible = !ShapedType::isDynamic(c.kernelHeight) &&
                    !ShapedType::isDynamic(c.kernelWidth);
  auto resolve = [&](std::pair<Value, int64_t> axis, RocketExtentRange &range) {
    std::optional<RocketExtentRange> found =
        rocketExtentRange(axis.first, axis.second);
    if (!found) {
      return false;
    }
    range = *found;
    if (cast<ShapedType>(axis.first.getType()).isDynamicDim(axis.second)) {
      c.admittedOnBounds = true;
    }
    return true;
  };
  admissible = resolve(inAxis, c.admitIn) && admissible;
  admissible = resolve(outAxis, c.admitOut) && admissible;
  if (c.matmul) {
    admissible = resolve(rowsAxis, c.admitRows) && admissible;
  }
  c.channelsDynamic = !admissible;
  return c;
}

std::optional<uint32_t> rocketPrecisionFor(const RocketCandidate &c,
                                           std::string &why) {
  Type in = c.inputElement, f = c.filterElement, out = c.outputElement;
  if (in.isF16() && f.isF16() && (out.isF32() || out.isF16())) {
    return ROCKET_PLAN_PRECISION_FP16;
  }
  if (in.isBF16() && f.isBF16() && (out.isF32() || out.isBF16())) {
    return ROCKET_PLAN_PRECISION_BF16;
  }
  if (in.isSignlessInteger(8) && f.isSignlessInteger(8) &&
      out.isSignlessInteger(32)) {
    return ROCKET_PLAN_PRECISION_INT8_ACCUMULATOR;
  }
  if (in.isF32() || f.isF32()) {
    why = "f32 operands: the demotion left this op at f32, so no Rocket "
          "matcher's f16/f16/f32 typing applies";
    return std::nullopt;
  }
  std::string types;
  llvm::raw_string_ostream os(types);
  os << in << " x " << f << " -> " << out;
  why = "operand types " + types + " have no Rocket lowering";
  return std::nullopt;
}

std::string rocketShapeSummary(const RocketCandidate &c) {
  std::string s;
  llvm::raw_string_ostream os(s);
  // A symbolic extent prints as `?`, the way MLIR spells it in a type, not as
  // ShapedType::kDynamic's int64 minimum; a symbolic admission axis that was
  // bounded prints its range, `?[1..512]`, since that is what was admitted.
  auto extent = [&](int64_t value) -> llvm::raw_ostream & {
    if (ShapedType::isDynamic(value)) {
      return os << "?";
    }
    return os << value;
  };
  auto axis = [&](int64_t value,
                  const RocketExtentRange &range) -> llvm::raw_ostream & {
    if (ShapedType::isDynamic(value) && range.hi > 0) {
      return os << "?[" << range.lo << ".." << range.hi << "]";
    }
    return extent(value);
  };
  if (c.matmul) {
    axis(c.width, c.admitRows) << "x";
    axis(c.inChannels, c.admitIn) << " x ";
    axis(c.inChannels, c.admitIn) << "x";
    axis(c.outChannels, c.admitOut);
    return s;
  }
  extent(c.width) << "x";
  extent(c.height) << " Cin ";
  axis(c.inChannels, c.admitIn) << " Cout ";
  axis(c.outChannels, c.admitOut) << " k";
  extent(c.kernelHeight) << "x";
  extent(c.kernelWidth) << " s" << c.strideH;
  if (c.strideW != c.strideH) {
    os << "x" << c.strideW;
  }
  return s;
}

uint32_t rocketAdmit(const RocketCandidate &c, uint32_t precision,
                     char *message, size_t capacity) {
  // The low corner, then the high one. A static axis is the same at both,
  // so a fully static candidate asks once.
  auto at = [&](bool high) {
    auto pick = [&](const RocketExtentRange &range) {
      return static_cast<uint64_t>(high ? range.hi : range.lo);
    };
    if (c.matmul) {
      rocket_plan_matmul_admission_desc_t desc{};
      desc.struct_size = sizeof(desc);
      desc.precision = precision;
      desc.m = pick(c.admitRows);
      desc.k = pick(c.admitIn);
      desc.n = pick(c.admitOut);
      return rocket_admit_matmul(&desc, message, capacity);
    }
    rocket_plan_admission_desc_t desc{};
    desc.struct_size = sizeof(desc);
    desc.precision = precision;
    desc.kernel_height = static_cast<uint64_t>(c.kernelHeight);
    desc.kernel_width = static_cast<uint64_t>(c.kernelWidth);
    desc.stride = static_cast<uint64_t>(c.strideH);
    desc.in_channels = pick(c.admitIn);
    desc.out_channels = pick(c.admitOut);
    desc.depthwise = c.depthwise ? 1 : 0;
    return rocket_admit_conv(&desc, message, capacity);
  };
  uint32_t low = at(/*high=*/false);
  if (low != ROCKET_PLAN_OK || !c.admittedOnBounds) {
    return low;
  }
  return at(/*high=*/true);
}

} // namespace mlir::iree_compiler::IREE::HAL
