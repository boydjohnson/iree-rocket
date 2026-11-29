// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Lowers a rank-3 convolution (`Conv1d`, `linalg.conv_1d_nwc_wcf`) onto the
// 2-D path with a unit height, so the planner and the matchers see it
// (ISSUES.md P12).
//
// An audio model opens with Conv1d: Whisper's two stem convolutions,
// wav2vec2's seven-layer feature extractor. After the channels-last
// conversion each is a `linalg.conv_1d_nwc_wcf`, which no matcher reads and
// `rocket-plan-candidates` never asked about, so it stayed on the CPU and the
// placement report did not mention it. Every 1-D convolution is a 2-D one
// whose height is 1:
//
//   in [N, W, C] -> [N, 1, W, C]     filter [K, C, F] -> [1, K, C, F]
//   init [N, OW, F] -> [N, 1, OW, F] and the result collapsed back.
//
// The stride and dilation are written as `[s, s]` and `[1, d]`. Along a
// height of one with a one-row kernel the vertical stride selects nothing
// (`(1 - 1) / s + 1 = 1` whatever `s` is), so the isotropic spelling is the
// same convolution, and it is the one the CNA programs (one stride) and the
// planner accepts. The exception is a 1xK window at stride K, which is
// written `[1, K]` so that `rocket-patchify-conv-to-matmul` (next in the
// spec) turns it into the matmul it is, as it does for a 2-D patch
// embedding.
//
// # A square kernel, when the planner says it pays
//
// That much makes the convolution a candidate. It does not make it
// claimable: the admission envelope and every convolution matcher describe
// square kernels (1x1 and 3x3), and a 1x3 is refused as "non-square". So
// when the kernel is K > 1 wide, undilated, and the planner and the
// admission envelope both accept the *squared* problem, the convolution is
// written as a KxK one instead:
//
//   filter [1, K, C, F] -> [K, K, C, F], the taps in row r = (K - 1) / 2 and
//                          zeros above and below;
//   input  [N, 1, W, C] -> [N, K, W, C], r rows of fill above, K - 1 - r
//                          below, merged into the input's existing
//                          `tensor.pad` when it has one.
//
// The output height is still `(K - K) / s + 1 = 1`, and each output is the
// 1-D sum plus products against zero weights, which add exact zeros: the
// result is the same convolution, bit for bit, whatever the fill.
//
// The squared convolution is written in the exact form the 2-D path
// expects of a channels-last ONNX convolution, because each piece of that
// path matches a spelling, not a meaning:
//
// - the input's pad -- which the channels-last conversion and the spec's
//   unit-extent fold leave several reshapes away -- is found through them
//   and rebuilt as one rank-5 `1x1xHxWxC` pad and a collapse, so a "same"
//   Conv1d of K = 3 reads a pad of 1 on both spatial axes that
//   `rocket-fold-conv-pad` marks and the pad-1 templates claim, with the
//   CNA doing the padding;
// - a bias broadcast into the init (`transpose(broadcast)`, as the
//   conversion leaves it) is rebuilt as a rank-4 broadcast, which
//   `rocket-fuse-conv-relu6` lifts onto the BS plane -- and that lifting is
//   what puts the convolution in the bias-epilogue DAG those templates
//   match;
// - strides and dilations are `vector<2xi64>`, which the DAG templates
//   compare attribute for attribute.
//
// It costs K times the multiply-adds, which is why it is asked rather than
// assumed. A squared kernel the NPU then declined would run on the CPU at K
// times the work, so the squared problem is put to the same two questions
// `rocket-plan-candidates` asks (the planner, and the admission envelope at
// the rung the operand types name, the f16 one for an f32 convolution the
// demotion will narrow), and only a yes on both squares it. Anything else
// keeps the 1xK form, which the planner records with its own reason; this
// pass raises no limit. wav2vec2's 10-wide stride-5 first layer, for
// instance, stays 1x10 and is recorded as a non-square kernel.
//
// # Where it does nothing
//
// Off the NPU -- `rocket.no_npu` (`--cpu`, `--no-offload`) or a node a
// `--place` rule put elsewhere -- the convolution is left as it was, so the
// CPU baseline compiles exactly as before and the record names it as a
// contraction no matcher reads. Batch, channels and the filter must be
// static; the width may be symbolic, in which case the squared form is
// asked of the admission envelope only and the runtime plans it.

#include <array>
#include <string>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "RocketPlanQuery.h"
#include "RocketSections.h"
#include "rocket_plan.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

/// Whether the planner and the admission envelope both accept the squared
/// problem: a KxK kernel over a K-row input of `width` (already padded)
/// columns.
bool squaredIsAccepted(int64_t batch, int64_t kernel, int64_t width,
                       int64_t inChannels, int64_t outChannels,
                       int64_t outWidth, int64_t stride, Type input,
                       Type filter, Type output) {
  RocketCandidate c;
  c.kind = "dense_conv2d";
  c.layout = "nhwc";
  c.batch = batch;
  c.height = kernel;
  c.width = width;
  c.inChannels = inChannels;
  c.outChannels = outChannels;
  c.kernelHeight = kernel;
  c.kernelWidth = kernel;
  c.outHeight = 1;
  c.outWidth = outWidth;
  c.strideH = stride;
  c.strideW = stride;
  c.dynamic = ShapedType::isDynamic(width) || ShapedType::isDynamic(outWidth);
  c.admitIn = {inChannels, inChannels};
  c.admitOut = {outChannels, outChannels};
  // `rocket-demote-conv-inputs-to-f16` narrows an all-f32 operand set to
  // f16 before the planner and the matchers see it, so that is the rung an
  // f32 convolution is claimed on.
  if (input.isF32() && filter.isF32()) {
    Type f16 = Float16Type::get(input.getContext());
    input = f16;
    filter = f16;
  }
  c.inputElement = input;
  c.filterElement = filter;
  c.outputElement = output;

  std::string why;
  std::optional<uint32_t> derived = rocketPrecisionFor(c, why);
  if (!derived) {
    return false;
  }
  // An `i8 x i8 -> i32` convolution is on either int8 rung depending on the
  // matcher; `rocket-plan-candidates` accepts it if either admits.
  SmallVector<uint32_t, 2> rungs = {*derived};
  if (*derived == ROCKET_PLAN_PRECISION_INT8_ACCUMULATOR) {
    rungs.push_back(ROCKET_PLAN_PRECISION_INT8);
  }
  for (uint32_t rung : rungs) {
    std::array<char, 512> message{};
    if (rocketAdmit(c, rung, message.data(), message.size()) != ROCKET_PLAN_OK) {
      continue;
    }
    if (c.dynamic) {
      return true;
    }
    rocket_plan_conv_desc_t desc{};
    desc.struct_size = sizeof(desc);
    desc.precision = rung;
    desc.width = static_cast<uint64_t>(width);
    desc.height = static_cast<uint64_t>(kernel);
    desc.in_channels = static_cast<uint64_t>(inChannels);
    desc.out_channels = static_cast<uint64_t>(outChannels);
    desc.stride = static_cast<uint64_t>(stride);
    desc.kernel_height = static_cast<uint64_t>(kernel);
    desc.kernel_width = static_cast<uint64_t>(kernel);
    desc.activation = ROCKET_PLAN_ACTIVATION_NONE;
    desc.quantization.input_scale = 1.0f;
    desc.quantization.weights_scale = 1.0f;
    desc.quantization.output_scale = 1.0f;
    rocket_plan_conv_plan_t plan{};
    plan.struct_size = sizeof(plan);
    if (rocket_plan_conv(&desc, /*policy=*/nullptr, &plan, message.data(),
                         message.size()) != ROCKET_PLAN_OK) {
      continue;
    }
    if (plan.output_height == 1 &&
        plan.output_width == static_cast<uint64_t>(outWidth)) {
      return true;
    }
  }
  return false;
}

/// `[N, X, C]` -> `[N, 1, X, C]`.
Value insertUnitHeight(PatternRewriter &rewriter, Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, value);
  sizes.insert(sizes.begin() + 1, rewriter.getIndexAttr(1));
  auto expanded = RankedTensorType::get(
      {type.getDimSize(0), 1, type.getDimSize(1), type.getDimSize(2)},
      type.getElementType());
  return tensor::ExpandShapeOp::create(
      rewriter, loc, expanded, value,
      SmallVector<ReassociationIndices>{{0}, {1, 2}, {3}}, sizes);
}

/// The zero of `type`'s element type.
Value zeroOf(PatternRewriter &rewriter, Location loc, Type element) {
  return arith::ConstantOp::create(rewriter, loc, element,
                                   rewriter.getZeroAttr(element));
}

/// Pads `value` by `low`/`high` on each axis with `fill`.
Value padRows(PatternRewriter &rewriter, Location loc, Value value,
              ArrayRef<int64_t> low, ArrayRef<int64_t> high, Value fill,
              bool nofold) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape(type.getShape());
  for (unsigned d = 0; d < shape.size(); ++d) {
    if (!ShapedType::isDynamic(shape[d])) {
      shape[d] += low[d] + high[d];
    }
  }
  auto padded = RankedTensorType::get(shape, type.getElementType());
  SmallVector<OpFoldResult> lowSizes, highSizes;
  for (unsigned d = 0; d < shape.size(); ++d) {
    lowSizes.push_back(rewriter.getIndexAttr(low[d]));
    highSizes.push_back(rewriter.getIndexAttr(high[d]));
  }
  return tensor::PadOp::create(rewriter, loc, padded, value, lowSizes,
                               highSizes, fill, nofold);
}

/// `dense<[...]> : vector<2xi64>`, the spelling a 2-D convolution's
/// `strides` and `dilations` have after the channels-last conversion, and so
/// the one the DAG matchers compare against.
DenseIntElementsAttr vectorAttr(PatternRewriter &rewriter,
                                ArrayRef<int64_t> values) {
  return DenseIntElementsAttr::get(
      VectorType::get({static_cast<int64_t>(values.size())},
                      rewriter.getI64Type()),
      values);
}

/// The shape with every unit extent dropped; a symbolic extent is kept.
SmallVector<int64_t> nonUnit(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> out;
  for (int64_t extent : shape) {
    if (extent != 1) {
      out.push_back(extent);
    }
  }
  return out;
}

/// The `tensor.pad` a unit-batch NWC input `input` is a reshape of, when it
/// pads the width alone: its only non-unit axes are the width (`axis`, which
/// is the one padded) and the channels, last, unpadded.
///
/// The channels-last conversion and the spec's unit-extent fold leave an
/// ONNX Conv1d's pad several reshapes away -- `collapse(expand(pad(...)))`
/// over a rank-2 `[W, C]` tensor -- and a reshape keeps the element order,
/// so a pad whose shape matches the input's with the unit extents dropped
/// holds exactly the input's elements in the input's order.
tensor::PadOp findWidthPad(Value input, int64_t channels, int64_t &axis) {
  Value value = input;
  while (true) {
    if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
      value = collapse.getSrc();
    } else if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
      value = expand.getSrc();
    } else {
      break;
    }
  }
  auto pad = value.getDefiningOp<tensor::PadOp>();
  if (!pad || !pad.getLow().empty() || !pad.getHigh().empty()) {
    return tensor::PadOp();
  }
  auto inputType = cast<RankedTensorType>(input.getType());
  RankedTensorType padType = pad.getResultType();
  RankedTensorType sourceType = pad.getSourceType();
  int64_t rank = padType.getRank();
  if (rank < 2 || padType.getDimSize(rank - 1) != channels || channels == 1 ||
      nonUnit(padType.getShape()) != nonUnit(inputType.getShape())) {
    return tensor::PadOp();
  }
  ArrayRef<int64_t> low = pad.getStaticLow(), high = pad.getStaticHigh();
  std::optional<int64_t> padded;
  for (int64_t d = 0; d < rank; ++d) {
    if (low[d] == 0 && high[d] == 0) {
      // Any other axis must be a unit one in the source too, or the source
      // is not `[.., W, .., C]`.
      if (d != rank - 1 && sourceType.getDimSize(d) != 1) {
        return tensor::PadOp();
      }
      continue;
    }
    if (padded || d == rank - 1) {
      return tensor::PadOp();
    }
    padded = d;
  }
  if (!padded) {
    return tensor::PadOp();
  }
  axis = *padded;
  return pad;
}

/// `[.., W, .., C]` (every axis but `axis` and the last a unit one) ->
/// `[1, 1, 1, W, C]`: the rank-5 channels-last spelling (see
/// `channelsLastPad`).
Value channelsLastView(PatternRewriter &rewriter, Location loc, Value source,
                       int64_t axis) {
  auto type = cast<RankedTensorType>(source.getType());
  int64_t rank = type.getRank();
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, source);
  Value flat = source;
  if (rank != 2 || axis != 0) {
    ReassociationIndices width, rest;
    for (int64_t d = 0; d < rank; ++d) {
      (d <= axis ? width : rest).push_back(d);
    }
    flat = tensor::CollapseShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({type.getDimSize(axis), type.getDimSize(rank - 1)},
                              type.getElementType()),
        source, SmallVector<ReassociationIndices>{width, rest});
  }
  OpFoldResult one = rewriter.getIndexAttr(1);
  return tensor::ExpandShapeOp::create(
      rewriter, loc,
      RankedTensorType::get(
          {1, 1, 1, type.getDimSize(axis), type.getDimSize(rank - 1)},
          type.getElementType()),
      flat, SmallVector<ReassociationIndices>{{0, 1, 2, 3}, {4}},
      SmallVector<OpFoldResult>{one, one, one, sizes[axis], sizes[rank - 1]});
}

/// `pad(view5)` collapsed to the convolution's rank-4 input: the form the
/// channels-last conversion pads a 2-D convolution in -- a `tensor.pad` of
/// `[N, 1, H, W, C]` and a collapse of the two leading spatial-free axes --
/// which `rocket-fold-conv-pad` marks and the pad-1 templates
/// (`@match_dynamic_conv2d_3x3_pad1*`) are written against. A rank-4 pad of
/// the same amounts would be folded by nothing.
Value channelsLastPad(PatternRewriter &rewriter, Location loc, Value view5,
                      int64_t top, int64_t bottom, int64_t left, int64_t right,
                      Value fill, bool nofold) {
  Value padded = padRows(rewriter, loc, view5, {0, 0, top, left, 0},
                         {0, 0, bottom, right, 0}, fill, nofold);
  auto type = cast<RankedTensorType>(padded.getType());
  return tensor::CollapseShapeOp::create(
      rewriter, loc,
      RankedTensorType::get({type.getDimSize(0), type.getDimSize(2),
                             type.getDimSize(3), type.getDimSize(4)},
                            type.getElementType()),
      padded, SmallVector<ReassociationIndices>{{0}, {1, 2}, {3}, {4}});
}

/// The rank-1 bias an NWC init `[N, OW, F]` broadcasts along its channels,
/// or null. The channels-last conversion leaves it as
/// `transpose[0, 2, 1](broadcast(bias) -> [N, F, OW])`; a later
/// canonicalisation would fold the pair into a bare broadcast, so both are
/// read.
Value perChannelBias(Value init) {
  auto transpose = init.getDefiningOp<linalg::TransposeOp>();
  auto broadcast =
      transpose ? transpose.getInput().getDefiningOp<linalg::BroadcastOp>()
                : init.getDefiningOp<linalg::BroadcastOp>();
  if (!broadcast || !broadcast.hasPureTensorSemantics()) {
    return nullptr;
  }
  auto biasType = dyn_cast<RankedTensorType>(broadcast.getInput().getType());
  if (!biasType || biasType.getRank() != 1) {
    return nullptr;
  }
  // The one dimension the broadcast keeps, and where the transpose puts it.
  ArrayRef<int64_t> added = broadcast.getDimensions();
  std::optional<int64_t> kept;
  for (int64_t d = 0; d < 3; ++d) {
    if (!llvm::is_contained(added, d)) {
      if (kept) {
        return nullptr;
      }
      kept = d;
    }
  }
  if (!kept) {
    return nullptr;
  }
  int64_t position = *kept;
  if (transpose) {
    ArrayRef<int64_t> permutation = transpose.getPermutation();
    const auto *found = llvm::find(permutation, *kept);
    if (found == permutation.end()) {
      return nullptr;
    }
    position = std::distance(permutation.begin(), found);
  }
  return position == 2 ? broadcast.getInput() : Value();
}

struct ExpandConv1d : OpRewritePattern<linalg::Conv1DNwcWcfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::Conv1DNwcWcfOp conv,
                                PatternRewriter &rewriter) const override {
    if (!conv.hasPureTensorSemantics()) {
      return rewriter.notifyMatchFailure(conv, "not on tensors");
    }
    if (rocketSectionRefusal(conv)) {
      return rewriter.notifyMatchFailure(conv, "not the NPU's");
    }
    Value input = conv.getDpsInputs()[0];
    Value filter = conv.getDpsInputs()[1];
    Value init = conv.getDpsInits()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto filterType = dyn_cast<RankedTensorType>(filter.getType());
    auto initType = dyn_cast<RankedTensorType>(init.getType());
    if (!inputType || !filterType || !initType ||
        !filterType.hasStaticShape() || inputType.getRank() != 3 ||
        initType.getRank() != 3) {
      return rewriter.notifyMatchFailure(conv, "dynamic filter");
    }
    for (RankedTensorType type : {inputType, initType}) {
      if (type.isDynamicDim(0) || type.isDynamicDim(2)) {
        return rewriter.notifyMatchFailure(conv, "dynamic batch or channels");
      }
    }
    int64_t kernel = filterType.getDimSize(0);
    int64_t channels = filterType.getDimSize(1);
    int64_t features = filterType.getDimSize(2);
    int64_t batch = inputType.getDimSize(0);
    if (inputType.getDimSize(2) != channels || initType.getDimSize(0) != batch ||
        initType.getDimSize(2) != features) {
      return rewriter.notifyMatchFailure(conv, "inconsistent extents");
    }
    SmallVector<int64_t> strides(conv.getStrides().getValues<int64_t>());
    SmallVector<int64_t> dilations(conv.getDilations().getValues<int64_t>());
    if (strides.size() != 1 || dilations.size() != 1) {
      return rewriter.notifyMatchFailure(conv, "not rank 3");
    }
    int64_t stride = strides[0], dilation = dilations[0];

    Location loc = conv.getLoc();
    // The pad in front of the input, when there is one this can merge the
    // squared kernel's rows into (see findWidthPad).
    int64_t widthAxis = 0;
    tensor::PadOp pad =
        batch == 1 ? findWidthPad(input, channels, widthAxis) : tensor::PadOp();
    Value fill;
    if (pad) {
      // A fill the region computes is rebuilt outside it: the new pad must
      // not reach into the old one's body.
      fill = pad.getConstantPaddingValue();
      Attribute fillAttr;
      if (fill && matchPattern(fill, m_Constant(&fillAttr))) {
        fill = arith::ConstantOp::create(rewriter, loc,
                                         cast<TypedAttr>(fillAttr));
      } else if (!fill || pad.getRegion().isAncestor(fill.getParentRegion())) {
        pad = nullptr;
        fill = nullptr;
      }
    }

    bool square = kernel > 1 && dilation == 1 &&
                  squaredIsAccepted(batch, kernel, inputType.getDimSize(1),
                                    channels, features, initType.getDimSize(1),
                                    stride, inputType.getElementType(),
                                    filterType.getElementType(),
                                    initType.getElementType());
    int64_t top = square ? (kernel - 1) / 2 : 0;
    int64_t bottom = square ? kernel - 1 - top : 0;

    // Input: [N, W, C] -> [N, 1, W, C], and for a square kernel its rows,
    // in one pad with the width's when there is one to merge.
    Value input4;
    if (square) {
      Value view5;
      int64_t left = 0, right = 0;
      if (pad) {
        view5 = channelsLastView(rewriter, loc, pad.getSource(), widthAxis);
        left = pad.getStaticLow()[widthAxis];
        right = pad.getStaticHigh()[widthAxis];
      } else {
        SmallVector<OpFoldResult> sizes =
            tensor::getMixedSizes(rewriter, loc, input);
        OpFoldResult one = rewriter.getIndexAttr(1);
        view5 = tensor::ExpandShapeOp::create(
            rewriter, loc,
            RankedTensorType::get({batch, 1, 1, inputType.getDimSize(1),
                                   channels},
                                  inputType.getElementType()),
            input, SmallVector<ReassociationIndices>{{0}, {1, 2, 3}, {4}},
            SmallVector<OpFoldResult>{sizes[0], one, one, sizes[1], sizes[2]});
        fill = zeroOf(rewriter, loc, inputType.getElementType());
      }
      input4 = channelsLastPad(rewriter, loc, view5, top, bottom, left, right,
                               fill, pad ? pad.getNofold() : false);
    } else {
      input4 = insertUnitHeight(rewriter, loc, input);
    }

    // Filter: [K, C, F] -> [1, K, C, F], and for a square kernel zero rows
    // around it.
    Value filter4 = tensor::ExpandShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({1, kernel, channels, features},
                              filterType.getElementType()),
        filter, SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}});
    if (square) {
      filter4 = padRows(rewriter, loc, filter4, {top, 0, 0, 0},
                        {bottom, 0, 0, 0},
                        zeroOf(rewriter, loc, filterType.getElementType()),
                        /*nofold=*/false);
    }

    // Init: a per-channel bias broadcast is rebuilt as a rank-4 one, the
    // form `rocket-fuse-conv-relu6`'s bias pattern lifts onto the BS plane
    // (and that lifting is what puts the convolution in the bias-epilogue
    // DAG the pad-1 templates claim). Anything else is reshaped.
    auto init4Type = RankedTensorType::get(
        {batch, 1, initType.getDimSize(1), features}, initType.getElementType());
    Value init4;
    if (Value bias = perChannelBias(init)) {
      SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, init);
      sizes.insert(sizes.begin() + 1, rewriter.getIndexAttr(1));
      Value empty = tensor::EmptyOp::create(rewriter, loc, sizes,
                                            initType.getElementType());
      init4 = linalg::BroadcastOp::create(rewriter, loc, bias, empty,
                                          ArrayRef<int64_t>{0, 1, 2})
                  .getResult()[0];
    } else {
      init4 = insertUnitHeight(rewriter, loc, init);
    }

    // A 1xK window at stride K keeps `[1, K]` for the patchify rewrite; any
    // other stride is written isotropically (see the header).
    bool patchify = !square && stride == kernel && kernel > 1 && dilation == 1;
    SmallVector<int64_t> strides2 = {patchify ? 1 : stride, stride};
    SmallVector<int64_t> dilations2 = {1, dilation};
    auto conv2d = linalg::Conv2DNhwcHwcfOp::create(
        rewriter, loc, TypeRange{init4Type}, ValueRange{input4, filter4},
        ValueRange{init4}, vectorAttr(rewriter, strides2),
        vectorAttr(rewriter, dilations2));
    rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
        conv, initType, conv2d.getResult(0),
        SmallVector<ReassociationIndices>{{0}, {1, 2}, {3}});
    return success();
  }
};

struct RocketExpandConv1dPass
    : public PassWrapper<RocketExpandConv1dPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketExpandConv1dPass)

  StringRef getArgument() const final {
    return "rocket-expand-conv1d-to-conv2d";
  }
  StringRef getDescription() const final {
    return "Rewrites a linalg.conv_1d_nwc_wcf as a linalg.conv_2d_nhwc_hwcf "
           "of unit height, with the kernel squared when the planner and the "
           "admission envelope accept the squared problem, so the Rocket "
           "convolution path can claim it.";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<ExpandConv1d>(context);
    // The rewrite is all this pass does, as in the patchify rewrite: a
    // folder here would hoist the pad fills out of their regions, which
    // `rocket-fold-conv-pad` then sinks back.
    GreedyRewriteConfig config;
    config.enableFolding(false);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketExpandConv1dPass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
