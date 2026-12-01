// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Rewrites an ONNX QDQ-format convolution, `Q(conv(DQ(x), DQ(w)) + DQ(b))`,
// into the canonical requantized int8 form the `rocket_dynamic_int8_requant*`
// (dense) and `rocket_dynamic_depthwise_int8_requant*` matchers claim: an
// i8 x i8 -> i32 `linalg.conv_2d_nhwc_hwcf` or
// `linalg.depthwise_conv_2d_nhwc_hwc` over a zero init, then one
// elementwise generic that adds the per-channel bias, scales, rounds,
// offsets, clamps and narrows. That is the form
// `rocket-fuse-int8-requant-epilogue` produces from a QOperator model; this
// pass is its counterpart for QDQ, the format ONNX Runtime's
// `quantize_static` writes by default.
//
// Without it a QDQ model's convolutions run on the NPU in fp16 on weights
// dequantized at compile time, with a CPU quantize -> dequantize pair on
// every activation edge (agent-docs/quantization-byo-measured.md: ResNet50
// 245 ms against 65 ms for the same network quantized as QOperator).
//
// # What arrives
//
// After `iree-preprocessing-convert-conv-to-channels-last` and
// `linalg-specialize-generic-ops`, per convolution (IREE 3.14, measured on
// stock `quantize_static` ResNet50 and MobileNetV2):
//
//   %x  = dequantize_affine(%codes : NCHW i8, sx, zx)   // activation
//   %w  = dequantize_affine(%wq : FCHW i8 const, sw)    // no zero point
//   %b  = dequantize_affine(%bq : i32 const, sb)        // sb == sx * sw
//   %xt = transpose(%x) to NHWC                         // and, when padded,
//                                                       // expand/pad/collapse
//   %wt = transpose(%w) to HWCF
//   %acc = conv_2d_nhwc_hwcf(%xt, %wt) outs(transpose(broadcast(%b)))
//   %q  = quantize_affine(transpose(%acc) to NCHW, sy, zy)
//
// # What leaves
//
//   %xs   = (addi -128)? (%codes)                 // only for ui8 activations
//   %xt   = the same transpose/expand/pad/collapse chain, on i8, padding
//           with the input zero point
//   %wt   = transpose(%wq) to HWCF
//   %acc  = conv_2d_nhwc_hwcf(%xt, %wt) outs(fill 0) : i32
//   %sumw = reduce(%wt) over (kh, kw, cin)        // rank 1
//   %bias = %bq - zx * %sumw                      // rank 1, folds
//   %s8   = generic(%acc, %bias, m, scale, zp, -128, 127)  // canonical
//   %q'   = transpose((addi -128)? (%s8)) to NCHW  // replaces %q
//
// with `zp` the output zero point in the signed encoding. Per-tensor weights
// give `scale = sx * sw / sy`, rounded once to f32, and a per-channel
// factor `m` of exactly 1 on every channel. Per-channel weights give
// `scale = max_c(sx * sw[c] / sy)` and `m[c] = (sx * sw[c] / sy) / scale`,
// in (0, 1]: the hardware applies `m[c]` on the BS plane's per-channel
// multiplier and shift lanes and `scale` in the per-tensor output
// conversion.
//
// A QDQ fully-connected layer (`Gemm` with `transB = 1`) is the same
// rewrite again: `FuseQdqMatmul` writes it as the 1x1 convolution of height
// one that iree-rocket-hal's FC lowering already is (see there).
//
// A depthwise convolution is the same rewrite from a different start: the
// channels-last conversion leaves it as the importer's NCHW
// `depthwise_conv_2d_nchw_chw`, so `FuseQdqDepthwiseConv` emits the NHWC
// layout itself (see there).
//
// # Why it is exact (up to ties)
//
// `DQ(x) = (x - zx) * sx` and `DQ(w) = w * sw`, so the float convolution is
// `sx * sw * (sum_k(x * w) - zx * sum_k(w)) + bq * sb`. With `sb == sx * sw`
// -- which `quantize_static` guarantees, since it computes the bias scale as
// exactly that product, and which this pass checks -- that is
// `sx * sw * (acc + bq - zx * sum_k(w))`, an integer times one scale. The
// zero-point term is a per-channel constant because the filter is constant,
// so it folds into the bias, as `rocket-fuse-int8-requant-epilogue` folds the
// same term from a QLinearConv. A padded input pads its codes with `zx`,
// which dequantizes to the 0.0 the float pad wrote, and contributes exactly
// the `zx * w` per tap that the folded term subtracts.
//
// The float graph computes the same sum in f32, so the integer form is the
// more accurate of the two; the two can differ by one code where a product
// lands near a rounding tie, which is the difference the requantized path's
// e2e gate already runs at `atol=1` for.
//
// Measured exact: on a QDQ depthwise layer at stride 1 and 2 with random
// weights, the rewritten form run on the CPU matches a float64 evaluation of
// the original Q/DQ arithmetic on every code (agent-docs/
// quantization-byo-measured.md).
//
// # Signedness
//
// ORT's default is S8S8 (signed activations): the codes are used as they
// are. U8S8 (`ui8` activations, `input_unsigned` / `storage_unsigned`) is
// shifted into the signed encoding the DPU computes in, `u - 128`, and back
// after the requantization, the same convention the QOperator passes use, so
// a chain of rewritten convolutions meets each shift with its inverse.
//
// # Scope
//
// Per-tensor or per-channel weight scales (one per output channel, ORT's
// `per_channel=True`). The BS plane carries each factor as a 16-bit
// mantissa and a 6-bit shift, so every factor down to `kMinChannelScale`
// (2^-49) keeps 15 bits of precision; that is every channel of the stock
// `quantize_static` per-channel ResNet50 and MobileNetV2 (smallest live
// factor 5e-7). A channel below it is folded into the bias with its filter
// zeroed when its whole conv term stays under `kDeadChannelTerm` -- its
// output is then its bias -- and otherwise declines the convolution, which
// keeps the fp16 path (`computeRequantScales`). So does a nonzero weight
// zero point (its correction term
// depends on the activation, not just the filter), a bias whose scale is not
// `sx * sw[c]`, and any clamp range narrower than the full 8-bit one.

#include "RocketSections.h"
#include "RocketShapeQueries.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

namespace mlir::iree_compiler::IREE::HAL {
namespace {

using IREE::LinalgExt::DequantizeAffineOp;
using IREE::LinalgExt::QuantizeAffineOp;

constexpr int64_t kEncodingShift = -128;
constexpr double kSignedLow = -128.0;
constexpr double kSignedHigh = 127.0;
/// How far the bias scale may sit from `sx * sw`, relative. `quantize_static`
/// computes it as that f32 product, so a real model is within an ulp; this
/// only absorbs the f32-vs-f64 rounding of the product itself.
constexpr double kBiasScaleTolerance = 1.0 / (1 << 20);
/// The longest chain of layout ops between a dequantization and the
/// convolution operand it feeds. The padded activation is the longest, at
/// four (transpose, expand_shape, pad, collapse_shape).
constexpr int kMaxChain = 6;
/// The smallest per-channel requantization factor, relative to the layer's
/// largest, that the per-channel path admits. The BS plane holds a factor
/// as a mantissa in `[2^14, 2^15)` and a shift of at most 63
/// (`bs_channel_multiplier_and_shift` in iree-rocket-hal), which reaches
/// `2^-49`; down to there its relative error is at most `2^-15`, 1/256 of a
/// code on the widest unclamped output. (Before the shift lane, a lone
/// `round(2^14 * m)` multiplier limited this to 1/128.)
constexpr double kMinChannelScale = 0x1p-49;
/// The largest output a channel's whole convolution term may reach, in
/// output codes, for the channel to count as dead. A dead channel's output
/// is its bias alone to within this, so it is folded into the bias (its
/// weights zeroed, its factor 1) instead of declining the layer over a
/// factor the BS lanes cannot carry. The folded output then differs
/// from the exact one by at most one code, and only next to a rounding tie.
constexpr double kDeadChannelTerm = 1.0 / 256.0;
/// How far a dead channel's refolded bias may land from its output code,
/// in codes, after the per-tensor scale multiplies it. Well inside half a
/// code, so neither rounding rule nor the hardware's scale representation
/// moves it.
constexpr double kDeadBiasSlack = 1.0 / 4.0;

static std::optional<double> constantFloat(Value value) {
  APFloat result(0.0f);
  if (!value || !matchPattern(value, m_ConstantFloat(&result))) {
    return std::nullopt;
  }
  return result.convertToDouble();
}

static bool isPositiveFinite(double value) {
  return value > 0.0 && std::isfinite(value);
}

/// An affine quantization op's zero point, read as the storage encoding
/// says: absent is 0, and `zp_unsigned` zero-extends a narrow integer.
template <typename AffineOp>
static std::optional<int64_t> zeroPointOf(AffineOp op) {
  Value zeroPoint = op.getZeroPoint();
  if (!zeroPoint) {
    return 0;
  }
  if (op.getZeroPointMap().getNumResults() != 0) {
    return std::nullopt;
  }
  APInt result;
  if (!matchPattern(zeroPoint, m_ConstantInt(&result))) {
    return std::nullopt;
  }
  return op.getZpUnsigned() ? static_cast<int64_t>(result.getZExtValue())
                            : result.getSExtValue();
}

/// Per tensor, identity-mapped, a constant scalar f32 scale: the only
/// granularity the executable ABI carries.
template <typename AffineOp>
static bool isPerTensor(AffineOp op) {
  return op->getNumResults() == 1 && op.getInputMap().isIdentity() &&
         op.getOutputMap().isIdentity() &&
         op.getScaleMap().getNumResults() == 0 &&
         op.getScaleElementType().isF32();
}

/// One 8-bit dequantization or quantization, in the signed encoding.
struct Affine8 {
  /// The integer tensor: the codes a dequantization reads.
  Value codes;
  double scale = 0.0;
  /// The zero point in the signed encoding (`zp - 128` for `ui8`).
  int64_t zeroPoint = 0;
  /// Whether the codes are `ui8` and need the encoding shift.
  bool isUnsigned = false;
};

/// An activation dequantization: `i8` or `ui8` codes, per tensor, into f32.
static std::optional<Affine8> matchActivationDequant(DequantizeAffineOp op) {
  if (!op || !isPerTensor(op) ||
      !op.getInputType().getElementType().isInteger(8) ||
      !op.getOutputType().getElementType().isF32()) {
    return std::nullopt;
  }
  std::optional<double> scale = constantFloat(op.getScale());
  std::optional<int64_t> zeroPoint = zeroPointOf(op);
  if (!scale || !isPositiveFinite(*scale) || !zeroPoint) {
    return std::nullopt;
  }
  Affine8 found;
  found.codes = op.getInput();
  found.scale = *scale;
  found.isUnsigned = op.getInputUnsigned();
  int64_t low = found.isUnsigned ? 0 : -128;
  if (*zeroPoint < low || *zeroPoint > low + 255) {
    return std::nullopt;
  }
  found.zeroPoint = found.isUnsigned ? *zeroPoint + kEncodingShift : *zeroPoint;
  return found;
}

/// The values of a constant rank-1 f32 tensor of `size` elements, dense
/// (splat included) or `dense_resource`.
static std::optional<SmallVector<double>> constantF32Vector(Value value,
                                                            int64_t size) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  Attribute attr;
  if (!type || type.getRank() != 1 || type.getDimSize(0) != size ||
      !type.getElementType().isF32() || !matchPattern(value, m_Constant(&attr))) {
    return std::nullopt;
  }
  SmallVector<double> result;
  if (auto dense = dyn_cast<DenseFPElementsAttr>(attr)) {
    for (APFloat element : dense.getValues<APFloat>()) {
      result.push_back(element.convertToDouble());
    }
  } else if (auto resource = dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob *blob = resource.getRawHandle().getBlob();
    if (!blob) {
      return std::nullopt;
    }
    ArrayRef<char> bytes = blob->getData();
    if (bytes.size() != static_cast<size_t>(size) * sizeof(float)) {
      return std::nullopt;
    }
    for (int64_t i = 0; i < size; ++i) {
      float element;
      std::memcpy(&element, bytes.data() + i * sizeof(float), sizeof(float));
      result.push_back(element);
    }
  } else {
    return std::nullopt;
  }
  if (static_cast<int64_t>(result.size()) != size) {
    return std::nullopt;
  }
  return result;
}

/// Identity-mapped input and output, and an f32 scale indexed by one loop
/// alone: one scale per entry of dimension `axis`, 0 unless given. For a
/// filter that is the output channel (FCHW, and the depthwise C11HW); for a
/// rank-1 bias, the channel itself; for an ONNX `MatMul` weight `[K, N]`,
/// axis 1, the output column.
template <typename AffineOp>
static bool isPerChannel(AffineOp op, unsigned axis = 0) {
  AffineMap scaleMap = op.getScaleMap();
  return op->getNumResults() == 1 && op.getInputMap().isIdentity() &&
         op.getOutputMap().isIdentity() && scaleMap.getNumResults() == 1 &&
         scaleMap.getResult(0) == getAffineDimExpr(axis, op.getContext()) &&
         op.getScaleElementType().isF32();
}

/// A constant weight dequantization: signed `i8`, symmetric, with one scale
/// for the tensor or one per output channel.
struct WeightDequant {
  Value codes;
  /// One entry, or one per output channel.
  SmallVector<double> scales;
};

/// `axis` is the weight's output-channel dimension: 0 for a filter, 1 for a
/// `[K, N]` matmul weight.
static std::optional<WeightDequant> matchWeightDequant(DequantizeAffineOp op,
                                                       unsigned axis = 0) {
  if (!op || op.getInputUnsigned() ||
      !op.getInputType().getElementType().isInteger(8) ||
      !op.getOutputType().getElementType().isF32() ||
      !matchPattern(op.getInput(), m_Constant()) || zeroPointOf(op) != 0) {
    return std::nullopt;
  }
  WeightDequant found;
  found.codes = op.getInput();
  if (isPerTensor(op)) {
    std::optional<double> scale = constantFloat(op.getScale());
    if (!scale) {
      return std::nullopt;
    }
    found.scales.push_back(*scale);
  } else if (isPerChannel(op, axis) && op.getInputType().hasStaticShape()) {
    std::optional<SmallVector<double>> scales =
        constantF32Vector(op.getScale(), op.getInputType().getDimSize(axis));
    if (!scales) {
      return std::nullopt;
    }
    found.scales = std::move(*scales);
  } else {
    return std::nullopt;
  }
  if (!llvm::all_of(found.scales, isPositiveFinite)) {
    return std::nullopt;
  }
  return found;
}

/// `sw[c]`, whichever granularity the weights have.
static double weightScaleOf(const WeightDequant &weights, int64_t channel) {
  return weights.scales.size() == 1 ? weights.scales.front()
                                    : weights.scales[channel];
}

/// Whether a bias dequantization's scale is `sx * sw[c]` on every channel,
/// as `quantize_static` writes it: the precondition for adding the bias to
/// the integer accumulator as it stands.
static bool biasScaleMatches(DequantizeAffineOp bias, double inputScale,
                             const WeightDequant &weights, int64_t channels) {
  SmallVector<double> biasScales;
  if (isPerTensor(bias)) {
    std::optional<double> scale = constantFloat(bias.getScale());
    if (!scale) {
      return false;
    }
    biasScales.assign(channels, *scale);
  } else {
    std::optional<SmallVector<double>> scales =
        constantF32Vector(bias.getScale(), channels);
    if (!scales) {
      return false;
    }
    biasScales = std::move(*scales);
  }
  for (int64_t c = 0; c < channels; ++c) {
    double expected = inputScale * weightScaleOf(weights, c);
    if (std::abs(biasScales[c] - expected) > kBiasScaleTolerance * expected) {
      return false;
    }
  }
  return true;
}

/// The elements of a constant integer tensor, sign-extended, in row-major
/// order: dense (splat included) or `dense_resource`, `i8` or `i32`.
static std::optional<SmallVector<int64_t>> constantIntValues(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  Attribute attr;
  if (!type || !type.hasStaticShape() ||
      !matchPattern(value, m_Constant(&attr))) {
    return std::nullopt;
  }
  unsigned width = type.getElementType().getIntOrFloatBitWidth();
  if (!type.getElementType().isSignlessInteger() ||
      (width != 8 && width != 32)) {
    return std::nullopt;
  }
  int64_t count = type.getNumElements();
  SmallVector<int64_t> result;
  result.reserve(count);
  if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
    for (const APInt &element : dense.getValues<APInt>()) {
      result.push_back(element.getSExtValue());
    }
  } else if (auto resource = dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob *blob = resource.getRawHandle().getBlob();
    if (!blob) {
      return std::nullopt;
    }
    ArrayRef<char> bytes = blob->getData();
    if (bytes.size() != static_cast<size_t>(count) * (width / 8)) {
      return std::nullopt;
    }
    for (int64_t i = 0; i < count; ++i) {
      if (width == 8) {
        result.push_back(static_cast<int8_t>(bytes[i]));
      } else {
        int32_t element;
        std::memcpy(&element, bytes.data() + i * sizeof(element),
                    sizeof(element));
        result.push_back(element);
      }
    }
  } else {
    return std::nullopt;
  }
  if (static_cast<int64_t>(result.size()) != count) {
    return std::nullopt;
  }
  return result;
}

/// The canonical form's two multipliers: the per-tensor `output_scale` and
/// a per-channel factor ahead of it, with `ratio[c] = sx * sw[c] / sy`
/// split as `max(ratio) * (ratio[c] / max(ratio))`. Per-tensor weights give
/// the ratio and factors of exactly 1, so that form is the one this pass
/// always wrote.
///
/// A channel whose factor is below `kMinChannelScale` is folded when it is
/// dead: when `ratio[c] * sum_k|w[c, k]| * D`, with `D` the widest
/// `|x - zx|` an 8-bit activation reaches, is under `kDeadChannelTerm`.
/// Its output is then `round(ratio[c] * b[c]) + zy` to within that, a
/// constant, which the canonical form produces from a zero filter and a
/// bias `b'[c] = round(round(ratio[c] * b[c]) / scale)` at a factor of 1
/// (`deadChannels` holds each such channel and its `b'`). No channel of the
/// stock per-channel models needs it since the BS shift lane; it keeps a
/// channel past even that lane's reach from costing its layer the int8
/// path.
///
/// Fails on a ratio f32 cannot carry, or a factor below `kMinChannelScale`
/// on a channel that is not dead, or whose refolded bias does not land on
/// its code.
struct RequantScales {
  float outputScale = 0.0f;
  SmallVector<float> channelScales;
  /// The folded channels and their bias `b'`, ascending; empty when none.
  SmallVector<std::pair<int64_t, int32_t>> deadChannels;
};

static std::optional<RequantScales>
computeRequantScales(const Affine8 &input, const WeightDequant &weights,
                     DequantizeAffineOp bias, double outputScale,
                     int64_t channels) {
  if (weights.scales.size() != 1 &&
      static_cast<int64_t>(weights.scales.size()) != channels) {
    return std::nullopt;
  }
  SmallVector<double> ratios;
  for (int64_t c = 0; c < channels; ++c) {
    ratios.push_back(input.scale * weightScaleOf(weights, c) / outputScale);
  }
  double largest = *std::max_element(ratios.begin(), ratios.end());
  if (!std::isfinite(largest) || !(largest > 0.0) ||
      !std::isfinite(static_cast<float>(largest))) {
    return std::nullopt;
  }
  RequantScales result;
  result.outputScale = static_cast<float>(largest);
  SmallVector<int64_t> small;
  for (int64_t c = 0; c < channels; ++c) {
    double factor = weights.scales.size() == 1 ? 1.0 : ratios[c] / largest;
    if (!(factor >= kMinChannelScale)) {
      small.push_back(c);
      factor = 1.0;
    }
    result.channelScales.push_back(static_cast<float>(factor));
  }
  if (small.empty()) {
    return result;
  }

  // The filter's output channel is its first dimension, in both layouts
  // this pass reads (FCHW, and the depthwise C11HW).
  auto filterType = cast<RankedTensorType>(weights.codes.getType());
  if (!filterType.hasStaticShape() || filterType.getDimSize(0) != channels) {
    return std::nullopt;
  }
  std::optional<SmallVector<int64_t>> codes = constantIntValues(weights.codes);
  std::optional<SmallVector<int64_t>> biasCodes;
  if (bias) {
    biasCodes = constantIntValues(bias.getInput());
    if (!biasCodes || static_cast<int64_t>(biasCodes->size()) != channels) {
      return std::nullopt;
    }
  }
  if (!codes) {
    return std::nullopt;
  }
  int64_t perChannel = filterType.getNumElements() / channels;
  double reach = static_cast<double>(
      std::max(kSignedHigh - input.zeroPoint, input.zeroPoint - kSignedLow));
  double scale = result.outputScale;
  for (int64_t c : small) {
    int64_t magnitude = 0;
    for (int64_t k = 0; k < perChannel; ++k) {
      magnitude += std::abs((*codes)[c * perChannel + k]);
    }
    if (!(ratios[c] * static_cast<double>(magnitude) * reach <
          kDeadChannelTerm)) {
      return std::nullopt;
    }
    // Anything past the clamp range clamps the same either way, so the
    // code is bounded before it is divided by a small scale.
    double code = biasCodes ? std::nearbyint(ratios[c] * (*biasCodes)[c]) : 0.0;
    code = std::clamp(code, -256.0, 256.0);
    double refolded = std::nearbyint(code / scale);
    if (!(std::abs(refolded) < static_cast<double>(1 << 24)) ||
        !(std::abs(refolded * scale - code) <= kDeadBiasSlack)) {
      return std::nullopt;
    }
    result.deadChannels.push_back({c, static_cast<int32_t>(refolded)});
  }
  return result;
}

/// The filter codes and bias the canonical form is built on: `codes` and
/// `bias` (null for none) as they stand, or, with dead channels, new
/// constants with each dead channel's filter zeroed and its bias `b'`.
static std::pair<Value, Value> foldDeadChannels(PatternRewriter &rewriter,
                                                Location loc,
                                                const RequantScales &scales,
                                                Value codes, Value bias,
                                                int64_t channels) {
  if (scales.deadChannels.empty()) {
    return {codes, bias};
  }
  auto filterType = cast<RankedTensorType>(codes.getType());
  // Held in a local: a range-for over `*constantIntValues(codes)` would
  // read the temporary optional after its lifetime ends.
  std::optional<SmallVector<int64_t>> codeValues = constantIntValues(codes);
  SmallVector<int8_t> filter;
  for (int64_t value : *codeValues) {
    filter.push_back(static_cast<int8_t>(value));
  }
  SmallVector<int32_t> biasValues(channels, 0);
  if (bias) {
    std::optional<SmallVector<int64_t>> values = constantIntValues(bias);
    for (int64_t c = 0; c < channels; ++c) {
      biasValues[c] = static_cast<int32_t>((*values)[c]);
    }
  }
  int64_t perChannel = filterType.getNumElements() / channels;
  for (auto [c, refolded] : scales.deadChannels) {
    std::fill_n(filter.begin() + c * perChannel, perChannel, int8_t{0});
    biasValues[c] = refolded;
  }
  auto biasType = RankedTensorType::get({channels}, rewriter.getI32Type());
  Value newCodes = arith::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(filterType, ArrayRef<int8_t>(filter)));
  Value newBias = arith::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(biasType, ArrayRef<int32_t>(biasValues)));
  return {newCodes, newBias};
}

/// The output quantization: f32 to `i8` or `ui8`, per tensor, over the
/// encoding's full range.
static std::optional<Affine8> matchOutputQuant(QuantizeAffineOp op) {
  if (!isPerTensor(op) || !op.getInputType().getElementType().isF32() ||
      !op.getOutputType().getElementType().isInteger(8) ||
      !isa<RankedTensorType>(op->getResult(0).getType())) {
    return std::nullopt;
  }
  bool isUnsigned = op.getStorageUnsigned();
  int64_t low = isUnsigned ? 0 : -128;
  if (op.getQuantMin() != low || op.getQuantMax() != low + 255) {
    return std::nullopt;
  }
  std::optional<double> scale = constantFloat(op.getScale());
  std::optional<int64_t> zeroPoint = zeroPointOf(op);
  if (!scale || !isPositiveFinite(*scale) || !zeroPoint ||
      *zeroPoint < low || *zeroPoint > low + 255) {
    return std::nullopt;
  }
  Affine8 found;
  found.codes = op.getInput();
  found.scale = *scale;
  found.isUnsigned = isUnsigned;
  found.zeroPoint = isUnsigned ? *zeroPoint + kEncodingShift : *zeroPoint;
  return found;
}

/// The layout ops between a dequantization and the convolution operand it
/// feeds, in program order, plus the dequantization itself.
struct LayoutChain {
  DequantizeAffineOp dequant;
  SmallVector<Operation *> ops;
};

/// Walks from a convolution operand back to the dequantization it reads,
/// through the transposes, reshapes and zero-filled pads the channels-last
/// conversion leaves in between. Anything else declines: a chain this pass
/// rebuilds on integers has to mean the same thing on integers, and these
/// four do, given the fill rewrite below.
static FailureOr<LayoutChain> walkToDequant(Value value) {
  LayoutChain chain;
  for (int depth = 0; depth <= kMaxChain; ++depth) {
    Operation *def = value.getDefiningOp();
    if (!def) {
      return failure();
    }
    if (auto dequant = dyn_cast<DequantizeAffineOp>(def)) {
      chain.dequant = dequant;
      std::reverse(chain.ops.begin(), chain.ops.end());
      return chain;
    }
    if (auto transpose = dyn_cast<linalg::TransposeOp>(def)) {
      chain.ops.push_back(def);
      value = transpose.getInput();
      continue;
    }
    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(def)) {
      chain.ops.push_back(def);
      value = expand.getSrc();
      continue;
    }
    if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(def)) {
      chain.ops.push_back(def);
      value = collapse.getSrc();
      continue;
    }
    if (auto pad = dyn_cast<tensor::PadOp>(def)) {
      // Zero is what the integer fill replaces: DQ(zx) == 0.0.
      std::optional<double> fill = constantFloat(pad.getConstantPaddingValue());
      if (!fill || *fill != 0.0 || pad.getNofold()) {
        return failure();
      }
      chain.ops.push_back(def);
      value = pad.getSource();
      continue;
    }
    return failure();
  }
  return failure();
}

/// `source`'s sizes as a `linalg.transpose` by `permutation` produces them:
/// result dim i is input dim permutation[i]. Values where an extent is
/// symbolic, so every tensor this pass builds works on a model imported with
/// symbolic height and width (agent-docs/runtime-shapes-design.md, Phase 3).
static SmallVector<OpFoldResult> permutedSizes(OpBuilder &builder, Location loc,
                                               Value source,
                                               ArrayRef<int64_t> permutation) {
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(builder, loc, source);
  SmallVector<OpFoldResult> result;
  for (int64_t dim : permutation) {
    result.push_back(sizes[dim]);
  }
  return result;
}

static RankedTensorType withElementType(Type type, Type elementType) {
  auto ranked = cast<RankedTensorType>(type);
  return RankedTensorType::get(ranked.getShape(), elementType);
}

/// Whether `expand`, `pad`, `collapse` is a pad wrapped in a unit-dimension
/// round trip: the collapse undoes the expand's reassociation, and within
/// each group only one dimension is padded while the rest stay unit. Then it
/// is one pad of the unexpanded tensor, whose amounts are returned.
///
/// This is how `iree-preprocessing-convert-conv-to-channels-last` leaves a
/// padded NCHW input (a rank-5 pad between an `expand_shape` and a
/// `collapse_shape`). The int8 requantized pad1 templates are written
/// against a rank-4 NHWC `tensor.pad` read directly by the convolution --
/// the form a QOperator model reaches them in -- so the rebuilt chain uses
/// that one.
static bool foldUnitPadRoundTrip(tensor::ExpandShapeOp expand,
                                 tensor::PadOp pad,
                                 tensor::CollapseShapeOp collapse,
                                 SmallVector<int64_t> &low,
                                 SmallVector<int64_t> &high) {
  if (pad.getSource() != expand.getResult() ||
      collapse.getSrc() != pad.getResult() ||
      !pad.getLow().empty() || !pad.getHigh().empty() ||
      expand.getReassociationIndices() != collapse.getReassociationIndices()) {
    return false;
  }
  auto expanded = cast<RankedTensorType>(expand.getResult().getType());
  ArrayRef<int64_t> padLow = pad.getStaticLow();
  ArrayRef<int64_t> padHigh = pad.getStaticHigh();
  low.clear();
  high.clear();
  for (const ReassociationIndices &group : expand.getReassociationIndices()) {
    int64_t groupLow = 0;
    int64_t groupHigh = 0;
    int padded = 0;
    for (int64_t dim : group) {
      if (padLow[dim] != 0 || padHigh[dim] != 0) {
        ++padded;
        groupLow = padLow[dim];
        groupHigh = padHigh[dim];
      }
    }
    if (padded > 1) {
      return false;
    }
    // A group that pads one dimension must have every other one unit, or
    // collapsing the padded tensor interleaves fill with data.
    if (padded == 1) {
      for (int64_t dim : group) {
        if ((padLow[dim] == 0 && padHigh[dim] == 0) &&
            expanded.getDimSize(dim) != 1) {
          return false;
        }
      }
    }
    low.push_back(groupLow);
    high.push_back(groupHigh);
  }
  return true;
}

/// Re-emits `chain.ops` over `source` on its integer element type. A pad
/// fills with `fill`.
static FailureOr<Value> rebuildChain(PatternRewriter &rewriter, Location loc,
                                     ArrayRef<Operation *> ops, Value source,
                                     std::optional<int64_t> fill) {
  Type elementType = cast<RankedTensorType>(source.getType()).getElementType();
  Value current = source;
  for (size_t index = 0; index < ops.size(); ++index) {
    Operation *op = ops[index];
    if (index + 2 < ops.size() && fill) {
      auto expand = dyn_cast<tensor::ExpandShapeOp>(ops[index]);
      auto pad = dyn_cast<tensor::PadOp>(ops[index + 1]);
      auto collapse = dyn_cast<tensor::CollapseShapeOp>(ops[index + 2]);
      SmallVector<int64_t> low, high;
      if (expand && pad && collapse &&
          foldUnitPadRoundTrip(expand, pad, collapse, low, high)) {
        Type resultType =
            withElementType(collapse.getResult().getType(), elementType);
        Value fillValue = arith::ConstantOp::create(
            rewriter, loc, rewriter.getIntegerAttr(elementType, *fill));
        current = tensor::PadOp::create(
                      rewriter, loc, resultType, current,
                      getAsIndexOpFoldResult(rewriter.getContext(), low),
                      getAsIndexOpFoldResult(rewriter.getContext(), high),
                      fillValue)
                      .getResult();
        index += 2;
        continue;
      }
    }
    Type resultType = withElementType(op->getResult(0).getType(), elementType);
    if (auto transpose = dyn_cast<linalg::TransposeOp>(op)) {
      Value empty = tensor::EmptyOp::create(
          rewriter, loc,
          permutedSizes(rewriter, loc, current, transpose.getPermutation()),
          elementType);
      current = linalg::TransposeOp::create(rewriter, loc, current, empty,
                                            transpose.getPermutation())
                    .getResult()[0];
    } else if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op)) {
      current = tensor::ExpandShapeOp::create(
                    rewriter, loc, resultType, current,
                    expand.getReassociationIndices(),
                    expand.getMixedOutputShape())
                    .getResult();
    } else if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op)) {
      current = tensor::CollapseShapeOp::create(
                    rewriter, loc, resultType, current,
                    collapse.getReassociationIndices())
                    .getResult();
    } else if (auto pad = dyn_cast<tensor::PadOp>(op)) {
      if (!fill) {
        return failure();
      }
      Value fillValue = arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerAttr(elementType, *fill));
      current = tensor::PadOp::create(rewriter, loc, resultType, current,
                                      pad.getMixedLowPad(),
                                      pad.getMixedHighPad(), fillValue)
                    .getResult();
    } else {
      return failure();
    }
  }
  return current;
}

/// `addi -128` over an i8 tensor: between the `ui8` encoding and the signed
/// one, in either direction.
static Value emitShift(PatternRewriter &rewriter, Location loc, Value source) {
  auto type = cast<RankedTensorType>(source.getType());
  Value empty = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, source),
      type.getElementType());
  SmallVector<AffineMap> maps(2,
                              rewriter.getMultiDimIdentityMap(type.getRank()));
  SmallVector<utils::IteratorType> iterators(type.getRank(),
                                             utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             rewriter, loc, TypeRange{type}, ValueRange{source},
             ValueRange{empty}, maps, iterators,
             [&](OpBuilder &b, Location nested, ValueRange args) {
               Value shift = arith::ConstantOp::create(
                   b, nested,
                   b.getIntegerAttr(type.getElementType(), kEncodingShift));
               Value shifted = arith::AddIOp::create(b, nested, args[0], shift);
               linalg::YieldOp::create(b, nested, shifted);
             })
      .getResult(0);
}

/// The f32 bias dequantization a convolution's init broadcasts, or a zero
/// fill for a convolution with no bias (`bias` stays null).
///
/// The init arrives as `transpose(broadcast(DQ(b)))`: the importer
/// broadcasts the NCHW bias and the channels-last conversion transposes it
/// rather than rewriting the broadcast (the same shape
/// `rocket-fuse-int8-requant-epilogue`'s `matchBiasInit` documents, on f32).
/// The surviving broadcast dimension has to land on the accumulator's
/// channel: last for NHWC, `channel` when given (1 for the NCHW depthwise
/// convolution, which the channels-last conversion leaves alone).
static LogicalResult matchBiasInit(Value init, DequantizeAffineOp &bias,
                                   int64_t channel = -1) {
  bias = nullptr;
  if (auto fill = init.getDefiningOp<linalg::FillOp>()) {
    std::optional<double> value = constantFloat(fill.getInputs()[0]);
    return success(value && *value == 0.0);
  }
  auto broadcast = init.getDefiningOp<linalg::BroadcastOp>();
  int64_t channelPosition = -1;
  if (auto transpose = init.getDefiningOp<linalg::TransposeOp>()) {
    broadcast = transpose.getInput().getDefiningOp<linalg::BroadcastOp>();
    if (!broadcast) {
      return failure();
    }
    ArrayRef<int64_t> permutation = transpose.getPermutation();
    if (permutation.empty()) {
      return failure();
    }
    channelPosition = permutation.back();
  }
  if (!broadcast) {
    return failure();
  }
  auto broadcastType =
      cast<RankedTensorType>(broadcast.getResult()[0].getType());
  llvm::SmallDenseSet<int64_t> added(broadcast.getDimensions().begin(),
                                     broadcast.getDimensions().end());
  std::optional<int64_t> retained;
  for (int64_t dim = 0; dim < broadcastType.getRank(); ++dim) {
    if (!added.contains(dim)) {
      if (retained) {
        return failure();
      }
      retained = dim;
    }
  }
  if (channelPosition < 0) {
    channelPosition = channel >= 0 ? channel : broadcastType.getRank() - 1;
  }
  if (!retained || *retained != channelPosition) {
    return failure();
  }
  bias = broadcast.getInput().getDefiningOp<DequantizeAffineOp>();
  if (!bias || !(isPerTensor(bias) || isPerChannel(bias)) ||
      zeroPointOf(bias) != 0 ||
      bias.getInputType().getRank() != 1 ||
      !bias.getInputType().getElementType().isSignlessInteger(32) ||
      !bias.getOutputType().getElementType().isF32()) {
    return failure();
  }
  return success();
}

/// `sum_k(w)` per output channel, as i32, over a channels-last i8 filter:
/// HWCF for a dense convolution, HWC for a depthwise one.
static Value emitWeightSum(PatternRewriter &rewriter, Location loc,
                           Value filter) {
  auto type = cast<RankedTensorType>(filter.getType());
  int64_t rank = type.getRank();
  int64_t channels = type.getDimSize(rank - 1);
  Type i32 = rewriter.getI32Type();
  Value zero =
      arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
  Value empty = tensor::EmptyOp::create(rewriter, loc, {channels}, i32);
  Value init = linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                      ValueRange{empty})
                   .getResult(0);
  MLIRContext *context = rewriter.getContext();
  AffineMap input = AffineMap::getMultiDimIdentityMap(rank, context);
  AffineMap output =
      AffineMap::get(rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, context);
  SmallVector<utils::IteratorType> iterators(rank - 1,
                                             utils::IteratorType::reduction);
  iterators.push_back(utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             rewriter, loc, TypeRange{init.getType()}, ValueRange{filter},
             ValueRange{init}, SmallVector<AffineMap>{input, output},
             iterators,
             [&](OpBuilder &b, Location nested, ValueRange args) {
               Value wide = arith::ExtSIOp::create(b, nested, i32, args[0]);
               Value sum = arith::AddIOp::create(b, nested, wide, args[1]);
               linalg::YieldOp::create(b, nested, sum);
             })
      .getResult(0);
}

/// `bias - zx * sumw`, or `-zx * sumw` with no bias, or the bias (or zeros)
/// alone when `zx` is 0. Rank 1 over constants, so constant evaluation folds
/// it to a literal.
static Value emitFoldedBias(PatternRewriter &rewriter, Location loc,
                            Value bias, Value filter, int64_t inputZeroPoint,
                            int64_t channels) {
  Type i32 = rewriter.getI32Type();
  if (inputZeroPoint == 0) {
    if (bias) {
      return bias;
    }
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
    Value empty = tensor::EmptyOp::create(rewriter, loc, {channels}, i32);
    return linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                  ValueRange{empty})
        .getResult(0);
  }
  Value weightSum = emitWeightSum(rewriter, loc, filter);
  Value empty = tensor::EmptyOp::create(rewriter, loc, {channels}, i32);
  SmallVector<Value> inputs;
  if (bias) {
    inputs.push_back(bias);
  }
  inputs.push_back(weightSum);
  AffineMap identity = rewriter.getMultiDimIdentityMap(1);
  SmallVector<AffineMap> maps(inputs.size() + 1, identity);
  return linalg::GenericOp::create(
             rewriter, loc, TypeRange{empty.getType()}, inputs,
             ValueRange{empty}, maps,
             SmallVector<utils::IteratorType>{utils::IteratorType::parallel},
             [&](OpBuilder &b, Location nested, ValueRange args) {
               Value sum = bias ? args[1] : args[0];
               Value zeroPoint = arith::ConstantOp::create(
                   b, nested, b.getI32IntegerAttr(inputZeroPoint));
               Value correction =
                   arith::MulIOp::create(b, nested, sum, zeroPoint);
               Value base = bias ? args[0]
                                 : arith::ConstantOp::create(
                                       b, nested, b.getI32IntegerAttr(0))
                                       .getResult();
               Value result = arith::SubIOp::create(b, nested, base, correction);
               linalg::YieldOp::create(b, nested, result);
             })
      .getResult(0);
}

/// The canonical requantization of an i32 channels-last accumulator, then
/// the shift back to `ui8` when the output is unsigned, then the layout
/// transpose the model's quantization read through (none when
/// `permutation` is empty).
static Value emitRequantTail(PatternRewriter &rewriter, Location loc,
                             Value integerAcc, Value bias,
                             const RequantScales &scales,
                             const Affine8 &output,
                             ArrayRef<int64_t> permutation) {
  ArrayRef<int64_t> accShape =
      cast<RankedTensorType>(integerAcc.getType()).getShape();
  Type i8 = rewriter.getI8Type();
  // The canonical requantization; operands, not body constants, for the
  // reason `rocket_int8_requant_match.mlir` pins.
  auto channelScaleType = RankedTensorType::get(
      {static_cast<int64_t>(scales.channelScales.size())},
      rewriter.getF32Type());
  Value channelScaleValue = arith::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(channelScaleType,
                             ArrayRef<float>(scales.channelScales)));
  Value scaleValue = arith::ConstantOp::create(
      rewriter, loc, rewriter.getF32FloatAttr(scales.outputScale));
  Value zeroPointValue = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(output.zeroPoint));
  Value lowValue = arith::ConstantOp::create(
      rewriter, loc, rewriter.getF32FloatAttr(kSignedLow));
  Value highValue = arith::ConstantOp::create(
      rewriter, loc, rewriter.getF32FloatAttr(kSignedHigh));
  auto int8Type = RankedTensorType::get(accShape, i8);
  Value outEmpty = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, integerAcc), i8);
  unsigned rank = static_cast<unsigned>(accShape.size());
  AffineMap identity = rewriter.getMultiDimIdentityMap(rank);
  AffineMap channel = AffineMap::get(
      rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, rewriter.getContext());
  AffineMap scalar = AffineMap::get(rank, 0, {}, rewriter.getContext());
  SmallVector<AffineMap> maps{identity, channel, channel, scalar,
                              scalar,   scalar,  scalar,  identity};
  SmallVector<utils::IteratorType> iterators(rank,
                                             utils::IteratorType::parallel);
  Value result =
      linalg::GenericOp::create(
          rewriter, loc, TypeRange{int8Type},
          ValueRange{integerAcc, bias, channelScaleValue, scaleValue,
                     zeroPointValue, lowValue, highValue},
          ValueRange{outEmpty}, maps, iterators,
          [&](OpBuilder &b, Location nested, ValueRange args) {
            Value biased = arith::AddIOp::create(b, nested, args[0], args[1]);
            Value real =
                arith::SIToFPOp::create(b, nested, b.getF32Type(), biased);
            Value channelScaled =
                arith::MulFOp::create(b, nested, real, args[2]);
            Value scaled =
                arith::MulFOp::create(b, nested, channelScaled, args[3]);
            Value rounded = math::RoundEvenOp::create(b, nested, scaled);
            Value zeroPointReal =
                arith::SIToFPOp::create(b, nested, b.getF32Type(), args[4]);
            Value offset =
                arith::AddFOp::create(b, nested, rounded, zeroPointReal);
            Value low = arith::MaximumFOp::create(b, nested, offset, args[5]);
            Value clamped = arith::MinimumFOp::create(b, nested, low, args[6]);
            Value narrowed =
                arith::FPToSIOp::create(b, nested, b.getI8Type(), clamped);
            linalg::YieldOp::create(b, nested, narrowed);
          })
          .getResult(0);

  if (output.isUnsigned) {
    result = emitShift(rewriter, loc, result);
  }
  if (!permutation.empty()) {
    Value empty = tensor::EmptyOp::create(
        rewriter, loc, permutedSizes(rewriter, loc, result, permutation), i8);
    result = linalg::TransposeOp::create(rewriter, loc, result, empty,
                                         permutation)
                 .getResult()[0];
  }
  return result;
}

/// A scalar f32 constant operand of an elementwise op: an `f32` or a rank-0
/// (or splat) tensor, as the importer writes ONNX's scalar initializers.
static std::optional<double> scalarConstant(Value value) {
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr))) {
    return std::nullopt;
  }
  if (auto dense = dyn_cast<DenseFPElementsAttr>(attr)) {
    if (dense.isSplat() && dense.getElementType().isF32()) {
      return dense.getSplatValue<APFloat>().convertToDouble();
    }
    return std::nullopt;
  }
  if (auto scalar = dyn_cast<FloatAttr>(attr)) {
    return scalar.getValueAsDouble();
  }
  return std::nullopt;
}

/// `op` as `<kind>(x, c)` with `c` a scalar constant: identity maps on `x`
/// and the result, a rank-0 map (or none, for an `f32`) on `c`. `c` may be
/// either operand when `commutative`.
static std::optional<std::pair<Value, double>>
matchScalarOperand(linalg::ElementwiseOp op, linalg::ElementwiseKind kind,
                   bool commutative) {
  if (!op || op.getKind() != kind || op.getNumDpsInputs() != 2) {
    return std::nullopt;
  }
  int64_t rank = cast<RankedTensorType>(op->getResult(0).getType()).getRank();
  AffineMap identity = AffineMap::getMultiDimIdentityMap(rank, op.getContext());
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  for (int scalarIndex : {1, 0}) {
    if (scalarIndex == 0 && !commutative) {
      break;
    }
    if (maps[1 - scalarIndex] != identity || maps[2] != identity ||
        maps[scalarIndex].getNumResults() != 0) {
      continue;
    }
    if (std::optional<double> c =
            scalarConstant(op.getDpsInputs()[scalarIndex])) {
      return std::make_pair(op.getDpsInputs()[1 - scalarIndex], *c);
    }
  }
  return std::nullopt;
}

static bool nearly(double value, double want) {
  return std::abs(value - want) <= 1e-6 * std::abs(want);
}

/// The exact GELU an ONNX export writes, `x * (erf(x / sqrt(2)) + 1) * 0.5`,
/// as five elementwise ops (the importer's `Div, Erf, Add, Mul, Mul`):
///
///   %t = elementwise <div>(%x, 1.4142135)      // or <mul> by 0.70710677
///   %e = elementwise <erf>(%t)
///   %p = elementwise <add>(%e, 1.0)
///   %m = elementwise <mul>(%x, %p)             // either order
///   %g = elementwise <mul>(%m, 0.5)
///
/// Returns `%x` when `value` is `%g`, every intermediate has one use, and
/// `%x` is used by `%t` and `%m` alone; null otherwise.
static Value matchGeluChain(Value value) {
  using linalg::ElementwiseKind;
  using linalg::ElementwiseOp;
  auto half = matchScalarOperand(value.getDefiningOp<ElementwiseOp>(),
                                 ElementwiseKind::mul, /*commutative=*/true);
  if (!half || !nearly(half->second, 0.5) ||
      !rocket_shape::hasOneDataUse(half->first)) {
    return Value();
  }
  auto product = half->first.getDefiningOp<ElementwiseOp>();
  if (!product || product.getKind() != ElementwiseKind::mul ||
      product.getNumDpsInputs() != 2 ||
      !llvm::all_of(product.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); })) {
    return Value();
  }
  for (int xIndex : {0, 1}) {
    Value x = product.getDpsInputs()[xIndex];
    Value p = product.getDpsInputs()[1 - xIndex];
    auto plusOne = matchScalarOperand(p.getDefiningOp<ElementwiseOp>(),
                                      ElementwiseKind::add, true);
    if (!plusOne || !nearly(plusOne->second, 1.0) ||
        !rocket_shape::hasOneDataUse(p) ||
        !rocket_shape::hasOneDataUse(plusOne->first)) {
      continue;
    }
    auto erf = plusOne->first.getDefiningOp<ElementwiseOp>();
    if (!erf || erf.getKind() != ElementwiseKind::erf ||
        erf.getNumDpsInputs() != 1 ||
        !rocket_shape::hasOneDataUse(erf.getDpsInputs()[0])) {
      continue;
    }
    auto scaled = erf.getDpsInputs()[0].getDefiningOp<ElementwiseOp>();
    std::optional<std::pair<Value, double>> divided =
        matchScalarOperand(scaled, ElementwiseKind::div, false);
    bool exact = divided && nearly(divided->second, std::sqrt(2.0));
    if (!exact) {
      divided = matchScalarOperand(scaled, ElementwiseKind::mul, true);
      exact = divided && nearly(divided->second, 1.0 / std::sqrt(2.0));
    }
    if (!exact || divided->first != x) {
      continue;
    }
    // `x` feeds the division and the product, and nothing else.
    unsigned uses = 0;
    for (OpOperand &use : x.getUses()) {
      if (use.getOwner() != scaled && use.getOwner() != product) {
        return Value();
      }
      ++uses;
    }
    if (uses != 2) {
      return Value();
    }
    return x;
  }
  return Value();
}

/// The canonical requantization with GELU between the scale and the
/// rounding, the form `@match_dynamic_conv2d_int8_requant_gelu` claims:
///
///   x = (acc + bias[c]) * m[c] * unit
///   y = round(x * (erf(x / sqrt2) + 1) * 0.5 / s_out) + zp, clamped
///
/// `unit` is `sx * max_c sw[c]` (`RequantScales::outputScale` computed
/// against an output scale of 1) and `s_out` the GELU output's real scale.
/// Every scalar is an operand, for the reason `rocket_int8_requant_match.mlir`
/// pins. On the NPU the DPU looks GELU up in its LUT between BS and the
/// output conversion (`Conv2DDef.lut_function`); a CPU that keeps the
/// generic computes it as written.
static Value emitGeluRequantTail(PatternRewriter &rewriter, Location loc,
                                 Value integerAcc, Value bias,
                                 const RequantScales &scales,
                                 const Affine8 &output) {
  ArrayRef<int64_t> accShape =
      cast<RankedTensorType>(integerAcc.getType()).getShape();
  Type f32 = rewriter.getF32Type();
  auto channelScaleType = RankedTensorType::get(
      {static_cast<int64_t>(scales.channelScales.size())}, f32);
  Value channelScaleValue = arith::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(channelScaleType,
                             ArrayRef<float>(scales.channelScales)));
  auto scalar = [&](double value) -> Value {
    return arith::ConstantOp::create(
        rewriter, loc, rewriter.getF32FloatAttr(static_cast<float>(value)));
  };
  Value unitValue = scalar(scales.outputScale);
  Value sqrt2Value = scalar(std::sqrt(2.0));
  Value oneValue = scalar(1.0);
  Value halfValue = scalar(0.5);
  Value outputScaleValue = scalar(output.scale);
  Value zeroPointValue = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(output.zeroPoint));
  Value lowValue = scalar(kSignedLow);
  Value highValue = scalar(kSignedHigh);
  auto int8Type = RankedTensorType::get(accShape, rewriter.getI8Type());
  Value outEmpty = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, integerAcc),
      rewriter.getI8Type());
  unsigned rank = static_cast<unsigned>(accShape.size());
  AffineMap identity = rewriter.getMultiDimIdentityMap(rank);
  AffineMap channel = AffineMap::get(
      rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, rewriter.getContext());
  AffineMap scalarMap = AffineMap::get(rank, 0, {}, rewriter.getContext());
  SmallVector<AffineMap> maps{identity, channel, channel};
  maps.append(8, scalarMap);
  maps.push_back(identity);
  SmallVector<utils::IteratorType> iterators(rank,
                                             utils::IteratorType::parallel);
  Value result =
      linalg::GenericOp::create(
          rewriter, loc, TypeRange{int8Type},
          ValueRange{integerAcc, bias, channelScaleValue, unitValue, sqrt2Value,
                     oneValue, halfValue, outputScaleValue, zeroPointValue,
                     lowValue, highValue},
          ValueRange{outEmpty}, maps, iterators,
          [&](OpBuilder &b, Location nested, ValueRange args) {
            Value biased = arith::AddIOp::create(b, nested, args[0], args[1]);
            Value real =
                arith::SIToFPOp::create(b, nested, b.getF32Type(), biased);
            Value channelScaled =
                arith::MulFOp::create(b, nested, real, args[2]);
            Value x = arith::MulFOp::create(b, nested, channelScaled, args[3]);
            Value t = arith::DivFOp::create(b, nested, x, args[4]);
            Value e = math::ErfOp::create(b, nested, t);
            Value p = arith::AddFOp::create(b, nested, e, args[5]);
            Value m = arith::MulFOp::create(b, nested, x, p);
            Value g = arith::MulFOp::create(b, nested, m, args[6]);
            Value scaled = arith::DivFOp::create(b, nested, g, args[7]);
            Value rounded = math::RoundEvenOp::create(b, nested, scaled);
            Value zeroPointReal =
                arith::SIToFPOp::create(b, nested, b.getF32Type(), args[8]);
            Value offset =
                arith::AddFOp::create(b, nested, rounded, zeroPointReal);
            Value low = arith::MaximumFOp::create(b, nested, offset, args[9]);
            Value clamped = arith::MinimumFOp::create(b, nested, low, args[10]);
            Value narrowed =
                arith::FPToSIOp::create(b, nested, b.getI8Type(), clamped);
            linalg::YieldOp::create(b, nested, narrowed);
          })
          .getResult(0);
  return result;
}

/// Anchored on the QuantizeLinear: the rewrite replaces the quantization's
/// result, and every operand of the new chain is defined before it.
struct FuseQdqConv : public OpRewritePattern<QuantizeAffineOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeAffineOp quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Affine8> output = matchOutputQuant(quant);
    if (!output) {
      return rewriter.notifyMatchFailure(quant, "not a per-tensor 8-bit Q");
    }

    // The quantization reads the convolution, or its NHWC -> NCHW
    // transpose. Each link must have this one reader: the rewrite replaces
    // the whole chain, and a second reader of the f32 accumulator would
    // need the float result it no longer computes.
    Value accumulator = output->codes;
    linalg::TransposeOp outputTranspose =
        accumulator.getDefiningOp<linalg::TransposeOp>();
    // Shape queries are not readers (RocketShapeQueries.h): a model with
    // symbolic extents sizes its tensors from `tensor.dim` of these.
    if (outputTranspose) {
      if (!rocket_shape::hasOneDataUse(accumulator)) {
        return failure();
      }
      accumulator = outputTranspose.getInput();
    }
    auto conv = accumulator.getDefiningOp<linalg::Conv2DNhwcHwcfOp>();
    if (!conv || !rocket_shape::hasOneDataUse(accumulator)) {
      return rewriter.notifyMatchFailure(quant, "not fed by a NHWC conv");
    }
    if (std::optional<std::string> section = rocketFloatNumerics(conv)) {
      return rewriter.notifyMatchFailure(quant, *section);
    }
    auto accType = cast<RankedTensorType>(conv.getResult(0).getType());
    // Spatial extents may be symbolic; the channel count sizes the folded
    // bias and the per-channel factors, so it may not.
    if (!accType.getElementType().isF32() || accType.getRank() != 4 ||
        accType.isDynamicDim(0) || accType.isDynamicDim(3)) {
      return failure();
    }

    FailureOr<LayoutChain> inputChain = walkToDequant(conv.getDpsInputs()[0]);
    FailureOr<LayoutChain> filterChain = walkToDequant(conv.getDpsInputs()[1]);
    if (failed(inputChain) || failed(filterChain)) {
      return rewriter.notifyMatchFailure(quant, "operands are not DQ'd");
    }
    std::optional<Affine8> input = matchActivationDequant(inputChain->dequant);
    std::optional<WeightDequant> weights =
        matchWeightDequant(filterChain->dequant);
    if (!input || !weights) {
      return rewriter.notifyMatchFailure(
          quant, "activation or weight DQ is not a supported 8-bit one");
    }
    // The filter chain is layout only; a pad there is not a convolution.
    for (Operation *op : filterChain->ops) {
      if (isa<tensor::PadOp>(op)) {
        return failure();
      }
    }

    DequantizeAffineOp biasDequant;
    if (failed(matchBiasInit(conv.getDpsInits()[0], biasDequant))) {
      return rewriter.notifyMatchFailure(quant, "init is not a DQ'd bias");
    }
    int64_t channels = accType.getShape().back();
    if (biasDequant && biasDequant.getInputType().getDimSize(0) != channels) {
      return failure();
    }
    if (biasDequant &&
        !biasScaleMatches(biasDequant, input->scale, *weights, channels)) {
      return rewriter.notifyMatchFailure(quant, "bias scale is not sx * sw");
    }
    std::optional<RequantScales> scales = computeRequantScales(
        *input, *weights, biasDequant, output->scale, channels);
    if (!scales) {
      return rewriter.notifyMatchFailure(
          quant, "requantization ratio out of range, or a live channel's "
                 "factor below what the BS multiplier resolves");
    }

    Location loc = conv.getLoc();
    rewriter.setInsertionPoint(quant);
    auto [filterCodes, biasCodes] = foldDeadChannels(
        rewriter, loc, *scales, weights->codes,
        biasDequant ? biasDequant.getInput() : Value(), channels);

    // The activation, in the signed encoding, through the same layout chain.
    Value codes = input->codes;
    if (input->isUnsigned) {
      codes = emitShift(rewriter, loc, codes);
    }
    FailureOr<Value> convInput = rebuildChain(rewriter, loc, inputChain->ops,
                                              codes, input->zeroPoint);
    FailureOr<Value> convFilter = rebuildChain(
        rewriter, loc, filterChain->ops, filterCodes, std::nullopt);
    if (failed(convInput) || failed(convFilter)) {
      return failure();
    }
    if (cast<RankedTensorType>(convFilter->getType()).getRank() != 4) {
      return failure();
    }

    Type i32 = rewriter.getI32Type();
    auto accI32 = RankedTensorType::get(accType.getShape(), i32);
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
    Value accEmpty = tensor::EmptyOp::create(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, conv.getDpsInits()[0]), i32);
    Value accInit = linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                           ValueRange{accEmpty})
                        .getResult(0);
    // `tensor<2xi64>`, not the `vector<2xi64>` the channels-last conversion
    // writes: the requantized DAG templates spell it so, and
    // `cast_compatible_dag_from_root` compares attribute types. See
    // `rocket-fuse-int8-requant-epilogue`.
    auto attrType = RankedTensorType::get({2}, rewriter.getIntegerType(64));
    SmallVector<int64_t> strides(conv.getStrides().getValues<int64_t>());
    SmallVector<int64_t> dilations(conv.getDilations().getValues<int64_t>());
    Value integerAcc =
        linalg::Conv2DNhwcHwcfOp::create(
            rewriter, loc, TypeRange{accI32}, ValueRange{*convInput, *convFilter},
            ValueRange{accInit}, DenseIntElementsAttr::get(attrType, strides),
            DenseIntElementsAttr::get(attrType, dilations))
            .getResult(0);

    Value bias = emitFoldedBias(rewriter, loc, biasCodes, *convFilter,
                                input->zeroPoint, channels);

    Value result = emitRequantTail(
        rewriter, loc, integerAcc, bias, *scales, *output,
        outputTranspose ? outputTranspose.getPermutation() : ArrayRef<int64_t>{});
    if (result.getType() != quant->getResult(0).getType()) {
      return failure();
    }
    rewriter.replaceOp(quant, result);
    return success();
  }
};

static Value emitTranspose(PatternRewriter &rewriter, Location loc,
                           Value source, ArrayRef<int64_t> permutation) {
  auto type = cast<RankedTensorType>(source.getType());
  Value empty = tensor::EmptyOp::create(
      rewriter, loc, permutedSizes(rewriter, loc, source, permutation),
      type.getElementType());
  return linalg::TransposeOp::create(rewriter, loc, source, empty, permutation)
      .getResult()[0];
}

/// The depthwise twin of `FuseQdqConv`. The channels-last conversion leaves
/// a depthwise convolution alone, so it arrives in the importer's own NCHW
/// form,
///
///   %acc = depthwise_conv_2d_nchw_chw(pad_nchw?(DQ(x)), collapse(DQ(w)))
///            outs(broadcast(DQ(b)))
///   %q   = quantize_affine(%acc)
///
/// and this emits the NHWC form the requantized depthwise targets claim:
/// `transpose(codes)`, then a rank-4 NHWC pad filled with the input zero
/// point (the order `rocket-transpose-quantized-conv-to-nhwc` gives a
/// QOperator depthwise, so `rocket-fold-conv-pad` can mark a -128 pad1 for
/// `@match_dynamic_depthwise_conv2d_3x3_pad1_int8_requant{,_s2}`), an HWC
/// filter, the same folded bias and requantization as the dense case, and a
/// transpose back to NCHW. The input transpose meets the producing
/// convolution's output transpose, and the pair cancels.
struct FuseQdqDepthwiseConv : public OpRewritePattern<QuantizeAffineOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeAffineOp quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Affine8> output = matchOutputQuant(quant);
    if (!output) {
      return failure();
    }
    Value accumulator = output->codes;
    auto conv = accumulator.getDefiningOp<linalg::DepthwiseConv2DNchwChwOp>();
    if (!conv || !rocket_shape::hasOneDataUse(accumulator)) {
      return rewriter.notifyMatchFailure(quant, "not fed by a NCHW depthwise");
    }
    if (std::optional<std::string> section = rocketFloatNumerics(conv)) {
      return rewriter.notifyMatchFailure(quant, *section);
    }
    auto accType = cast<RankedTensorType>(conv.getResult(0).getType());
    // NCHW: batch and channels static, height and width may be symbolic.
    if (!accType.getElementType().isF32() || accType.getRank() != 4 ||
        accType.isDynamicDim(0) || accType.isDynamicDim(1)) {
      return failure();
    }

    // The activation: DQ, optionally through a zero-filled spatial pad.
    Value input = conv.getDpsInputs()[0];
    tensor::PadOp pad = input.getDefiningOp<tensor::PadOp>();
    if (pad) {
      std::optional<double> fill = constantFloat(pad.getConstantPaddingValue());
      ArrayRef<int64_t> low = pad.getStaticLow();
      ArrayRef<int64_t> high = pad.getStaticHigh();
      if (!fill || *fill != 0.0 || pad.getNofold() || !pad.getLow().empty() ||
          !pad.getHigh().empty() || low.size() != 4 || low[0] != 0 ||
          low[1] != 0 || high[0] != 0 || high[1] != 0) {
        return failure();
      }
      input = pad.getSource();
    }
    std::optional<Affine8> activation =
        matchActivationDequant(input.getDefiningOp<DequantizeAffineOp>());
    FailureOr<LayoutChain> filterChain = walkToDequant(conv.getDpsInputs()[1]);
    if (!activation || failed(filterChain)) {
      return rewriter.notifyMatchFailure(quant, "operands are not DQ'd");
    }
    std::optional<WeightDequant> weights =
        matchWeightDequant(filterChain->dequant);
    if (!weights) {
      return rewriter.notifyMatchFailure(quant, "weight DQ is not supported");
    }
    for (Operation *op : filterChain->ops) {
      if (isa<tensor::PadOp>(op)) {
        return failure();
      }
    }

    DequantizeAffineOp biasDequant;
    if (failed(matchBiasInit(conv.getDpsInits()[0], biasDequant,
                             /*channel=*/1))) {
      return rewriter.notifyMatchFailure(quant, "init is not a DQ'd bias");
    }
    int64_t channels = accType.getDimSize(1);
    if (biasDequant &&
        (biasDequant.getInputType().getDimSize(0) != channels ||
         !biasScaleMatches(biasDequant, activation->scale, *weights,
                           channels))) {
      return rewriter.notifyMatchFailure(quant, "bias scale is not sx * sw");
    }
    std::optional<RequantScales> scales = computeRequantScales(
        *activation, *weights, biasDequant, output->scale, channels);
    if (!scales) {
      return rewriter.notifyMatchFailure(
          quant, "requantization ratio out of range, or a live channel's "
                 "factor below what the BS multiplier resolves");
    }

    Location loc = conv.getLoc();
    rewriter.setInsertionPoint(quant);
    auto [filterCodes, biasCodes] = foldDeadChannels(
        rewriter, loc, *scales, weights->codes,
        biasDequant ? biasDequant.getInput() : Value(), channels);
    Type i8 = rewriter.getI8Type();
    Type i32 = rewriter.getI32Type();
    const int64_t toNhwc[] = {0, 2, 3, 1};
    const int64_t toNchw[] = {0, 3, 1, 2};

    Value codes = activation->codes;
    if (activation->isUnsigned) {
      codes = emitShift(rewriter, loc, codes);
    }
    Value convInput = emitTranspose(rewriter, loc, codes, toNhwc);
    if (pad) {
      ArrayRef<int64_t> low = pad.getStaticLow();
      ArrayRef<int64_t> high = pad.getStaticHigh();
      SmallVector<int64_t> padLow = {0, low[2], low[3], 0};
      SmallVector<int64_t> padHigh = {0, high[2], high[3], 0};
      auto unpadded = cast<RankedTensorType>(convInput.getType());
      auto grown = [&](int64_t dim, int64_t by) {
        int64_t size = unpadded.getDimSize(dim);
        return ShapedType::isDynamic(size) ? ShapedType::kDynamic : size + by;
      };
      auto paddedType = RankedTensorType::get(
          {unpadded.getDimSize(0), grown(1, low[2] + high[2]),
           grown(2, low[3] + high[3]), unpadded.getDimSize(3)},
          i8);
      Value fillValue = arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerAttr(i8, activation->zeroPoint));
      convInput = tensor::PadOp::create(
                      rewriter, loc, paddedType, convInput,
                      getAsIndexOpFoldResult(rewriter.getContext(), padLow),
                      getAsIndexOpFoldResult(rewriter.getContext(), padHigh),
                      fillValue)
                      .getResult();
    }

    FailureOr<Value> filterChw = rebuildChain(rewriter, loc, filterChain->ops,
                                              filterCodes, std::nullopt);
    if (failed(filterChw) ||
        cast<RankedTensorType>(filterChw->getType()).getRank() != 3) {
      return failure();
    }
    const int64_t toHwc[] = {1, 2, 0};
    Value filter = emitTranspose(rewriter, loc, *filterChw, toHwc);

    // The NHWC accumulator: the NCHW init's sizes, permuted to NHWC.
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
    Value accEmpty = tensor::EmptyOp::create(
        rewriter, loc, permutedSizes(rewriter, loc, conv.getDpsInits()[0], toNhwc),
        i32);
    Value accInit = linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                           ValueRange{accEmpty})
                        .getResult(0);
    auto attrType = RankedTensorType::get({2}, rewriter.getIntegerType(64));
    SmallVector<int64_t> strides(conv.getStrides().getValues<int64_t>());
    SmallVector<int64_t> dilations(conv.getDilations().getValues<int64_t>());
    Value integerAcc =
        linalg::DepthwiseConv2DNhwcHwcOp::create(
            rewriter, loc, TypeRange{accInit.getType()},
            ValueRange{convInput, filter}, ValueRange{accInit},
            DenseIntElementsAttr::get(attrType, strides),
            DenseIntElementsAttr::get(attrType, dilations))
            .getResult(0);

    Value bias = emitFoldedBias(rewriter, loc, biasCodes, filter,
                                activation->zeroPoint, channels);
    Value result = emitRequantTail(rewriter, loc, integerAcc, bias, *scales,
                                   *output, toNchw);
    if (result.getType() != quant->getResult(0).getType()) {
      return failure();
    }
    rewriter.replaceOp(quant, result);
    return success();
  }
};

/// `value`'s source when it is `tensor.collapse_shape [[0, 1], ...]` of a
/// tensor with a static unit dimension 0 -- the reshape
/// `fold_unit_extent_dims_via_reshapes` puts around a unit-batch matmul --
/// and null otherwise.
static Value unitBatchSource(Value value) {
  auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>();
  if (!collapse) {
    return Value();
  }
  auto sourceType = cast<RankedTensorType>(collapse.getSrcType());
  SmallVector<ReassociationIndices> reassociation =
      collapse.getReassociationIndices();
  if (sourceType.getRank() != collapse.getResultType().getRank() + 1 ||
      sourceType.getDimSize(0) != 1 || reassociation.front().size() != 2 ||
      !llvm::all_of(ArrayRef(reassociation).drop_front(),
                    [](const ReassociationIndices &group) {
                      return group.size() == 1;
                    })) {
    return Value();
  }
  return collapse.getSrc();
}

/// A QDQ fully-connected layer, `Q(DQ(x) @ DQ(w) + DQ(b))`, rewritten into
/// the requantized int8 path as the 1x1 convolution `iree-rocket-hal`'s FC
/// lowering (`fc.rs`) already is: `[M, K]` activation codes as the NHWC
/// image `[1, 1, M, K]`, the weight codes as the HWCF filter `[1, 1, K, N]`,
/// then the same canonical requantization a convolution gets, collapsed back
/// to `[M, N]`. The `rocket_dynamic_int8_requant` matcher claims it like any
/// 1x1, per-channel factors included, so the layer no longer runs in fp16
/// between a CPU dequantization and a CPU quantization.
///
/// Two forms arrive (IREE 3.14). ONNX `Gemm` with `transB = 1`, as ORT's
/// `quantize_static` writes the classifier of stock ResNet50 and
/// MobileNetV2:
///
///   %x  = dequantize_affine(%codes : [M, K] i8, sx, zx)
///   %wt = transpose(dequantize_affine(%wq : [N, K] i8 const, sw), [1, 0])
///   %y  = matmul(%x, %wt) outs(fill 0.0)
///   %yb = elementwise <add>(%y, dequantize_affine(%bq : [N] i32, sb))
///                                         // (d0, d1) -> (d1); optional
///   %q  = quantize_affine(%yb, sy, zy)
///
/// And ONNX `MatMul` on a rank-3 activation, every projection of a QDQ
/// transformer (BERT): the weight is `[K, N]` with its per-channel scales on
/// dimension 1, broadcast to the unit batch, and the bias, when there is
/// one, is added after the output's own Q/DQ, so outside this rewrite. The
/// spec has dropped the unit batch by this point (its batch-matmul fold),
/// so the matmul is rank 2 between the reshapes that fold leaves:
///
///   %x  = dequantize_affine(%codes : [1, M, K] i8, sx, zx)
///   %w  = broadcast(dequantize_affine(%wq : [K, N] i8 const, sw), [0])
///   %y  = matmul(collapse(%x), collapse(%w)) outs(collapse(fill 0.0))
///   %q  = quantize_affine(expand(%y) : [1, M, N], sy, zy)
///
/// M -- the batch of an FC, the sequence length of a transformer -- may be
/// symbolic; K and N are the weight's and static. Every tensor built here is
/// sized from the activation, so the image's width is M at run time and the
/// matcher reads it as a runtime dimension, the way a symbolic-H/W
/// convolution's width is read (agent-docs/runtime-shapes-design.md).
///
/// The arithmetic is the convolution's (see the file comment): the bias
/// scale is `sx * sw[n]`, the input zero point folds into the bias, and the
/// factors split as `scale * m[n]`.
struct FuseQdqMatmul : public OpRewritePattern<QuantizeAffineOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeAffineOp quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Affine8> output = matchOutputQuant(quant);
    if (!output) {
      return failure();
    }
    Value value = output->codes;
    auto resultType = dyn_cast<RankedTensorType>(value.getType());
    if (!resultType || !resultType.getElementType().isF32()) {
      return failure();
    }
    // [M, N], or [1, M, N] over a unit batch.
    int64_t rank = resultType.getRank();
    if ((rank != 2 && rank != 3) ||
        (rank == 3 && resultType.getDimSize(0) != 1) ||
        ShapedType::isDynamic(resultType.getDimSize(rank - 1))) {
      return failure();
    }
    MLIRContext *context = rewriter.getContext();

    // A GELU between the bias add and the quantization (what
    // `FoldGeluEpilogue` leaves of a QDQ FFN up): the requantization looks
    // it up in the DPU's LUT. Offload-only, like the fold.
    bool gelu = false;
    if (Value x = matchGeluChain(value)) {
      value = x;
      gelu = true;
    }

    // The optional bias add: the matmul result plus a rank-1 DQ'd bias
    // broadcast over rows.
    DequantizeAffineOp biasDequant;
    if (auto add = value.getDefiningOp<linalg::ElementwiseOp>()) {
      SmallVector<AffineMap> maps = add.getIndexingMapsArray();
      AffineMap identity = AffineMap::getMultiDimIdentityMap(rank, context);
      AffineMap row = AffineMap::get(
          rank, 0, {getAffineDimExpr(rank - 1, context)}, context);
      // Under a GELU the sum feeds the chain's division and product, which
      // `matchGeluChain` checked are its only uses.
      if (add.getKind() != linalg::ElementwiseKind::add ||
          add.getNumDpsInputs() != 2 || maps.size() != 3 ||
          maps[0] != identity || maps[1] != row || maps[2] != identity ||
          (!gelu && !rocket_shape::hasOneDataUse(value))) {
        return rewriter.notifyMatchFailure(quant, "not a matmul + bias");
      }
      biasDequant = add.getDpsInputs()[1].getDefiningOp<DequantizeAffineOp>();
      if (!biasDequant || !(isPerTensor(biasDequant) || isPerChannel(biasDequant)) ||
          zeroPointOf(biasDequant) != 0 ||
          biasDequant.getInputType().getRank() != 1 ||
          !biasDequant.getInputType().getElementType().isSignlessInteger(32) ||
          !biasDequant.getOutputType().getElementType().isF32()) {
        return rewriter.notifyMatchFailure(quant, "bias is not a DQ'd i32");
      }
      value = add.getDpsInputs()[0];
    }
    // The unit batch restored around the rank-2 matmul.
    if (rank == 3) {
      auto expand = value.getDefiningOp<tensor::ExpandShapeOp>();
      if (!expand || !rocket_shape::hasOneDataUse(value)) {
        return rewriter.notifyMatchFailure(quant, "no unit batch to drop");
      }
      SmallVector<ReassociationIndices> reassociation =
          expand.getReassociationIndices();
      if (expand.getSrcType().getRank() != 2 || reassociation.size() != 2 ||
          reassociation[0].size() != 2) {
        return rewriter.notifyMatchFailure(quant, "no unit batch to drop");
      }
      value = expand.getSrc();
    }
    // Plain row-major [M, K] x [K, N]: the default maps, no broadcast or
    // transpose folded into the op itself.
    auto matmul = value.getDefiningOp<linalg::MatmulOp>();
    if (!matmul || !rocket_shape::hasOneDataUse(value) ||
        matmul.getDpsInits().size() != 1 || matmul.hasUserDefinedMaps()) {
      return rewriter.notifyMatchFailure(quant, "not fed by a matmul");
    }
    if (std::optional<std::string> section = rocketFloatNumerics(matmul)) {
      return rewriter.notifyMatchFailure(quant, *section);
    }
    if (gelu && (!biasDequant || rocketSectionRefusal(matmul))) {
      return rewriter.notifyMatchFailure(
          quant, "a GELU epilogue is offload-only and follows a bias");
    }
    Value initValue = matmul.getDpsInits()[0];
    if (Value source = unitBatchSource(initValue)) {
      initValue = source;
    }
    auto init = initValue.getDefiningOp<linalg::FillOp>();
    std::optional<double> fillValue =
        init ? constantFloat(init.getInputs()[0]) : std::nullopt;
    if (!fillValue || *fillValue != 0.0) {
      return rewriter.notifyMatchFailure(quant, "matmul init is not zero");
    }

    // The activation: the DQ'd codes, `[M, K]` or `[1, M, K]` behind the
    // unit-batch collapse. A symbolic model may compute K at run time
    // (BERT's attention output is reshaped to `[1, s, 12 * 64]` through
    // `tensor.reshape`, whose extents are values) and cast it back to the
    // static K the weight has; the codes take the same cast.
    Value lhs = matmul.getDpsInputs()[0];
    if (Value source = unitBatchSource(lhs)) {
      lhs = source;
    }
    auto lhsCast = lhs.getDefiningOp<tensor::CastOp>();
    if (lhsCast) {
      lhs = lhsCast.getSource();
    }
    auto lhsDequant = lhs.getDefiningOp<DequantizeAffineOp>();
    std::optional<Affine8> input = matchActivationDequant(lhsDequant);
    // Behind the unit-batch collapse, the weight is one matrix broadcast to
    // the batch.
    Value rhs = matmul.getDpsInputs()[1];
    if (Value source = unitBatchSource(rhs)) {
      auto broadcast = source.getDefiningOp<linalg::BroadcastOp>();
      if (!broadcast || broadcast.getDimensions() != ArrayRef<int64_t>{0}) {
        return rewriter.notifyMatchFailure(quant, "weight is not one matrix");
      }
      rhs = broadcast.getInput();
    }
    FailureOr<LayoutChain> filterChain = walkToDequant(rhs);
    if (!input || failed(filterChain)) {
      return rewriter.notifyMatchFailure(quant, "operands are not DQ'd");
    }
    // The weight is the ONNX `Gemm` [N, K] tensor behind one [1, 0]
    // transpose, its per-channel scales on dimension 0 as a filter's are; or
    // the ONNX `MatMul` [K, N] tensor as it stands, its scales on dimension 1.
    bool columnMajor;
    if (filterChain->ops.empty()) {
      columnMajor = true;
    } else if (filterChain->ops.size() == 1) {
      auto transpose = dyn_cast<linalg::TransposeOp>(filterChain->ops[0]);
      if (!transpose || transpose.getPermutation() != ArrayRef<int64_t>{1, 0}) {
        return failure();
      }
      columnMajor = false;
    } else {
      return failure();
    }
    std::optional<WeightDequant> weights =
        matchWeightDequant(filterChain->dequant, columnMajor ? 1 : 0);
    if (!weights) {
      return rewriter.notifyMatchFailure(quant, "weight DQ is not supported");
    }
    int64_t channels = resultType.getDimSize(rank - 1);
    auto codesType = cast<RankedTensorType>(
        lhsCast ? withElementType(lhsCast.getType(),
                                  getElementTypeOrSelf(input->codes.getType()))
                : input->codes.getType());
    auto weightType = cast<RankedTensorType>(weights->codes.getType());
    if (weightType.getRank() != 2 || !weightType.hasStaticShape()) {
      return failure();
    }
    int64_t depth = weightType.getDimSize(columnMajor ? 0 : 1);
    int64_t codesRank = codesType.getRank();
    if (weightType.getDimSize(columnMajor ? 1 : 0) != channels ||
        (codesRank != 2 && codesRank != 3) ||
        codesType.getDimSize(codesRank - 1) != depth ||
        (codesRank == 3 && codesType.getDimSize(0) != 1)) {
      return failure();
    }
    if (biasDequant &&
        (biasDequant.getInputType().getDimSize(0) != channels ||
         !biasScaleMatches(biasDequant, input->scale, *weights, channels))) {
      return rewriter.notifyMatchFailure(quant, "bias scale is not sx * sw");
    }
    // Under a GELU the per-tensor half is the BS unit `sx * max sw`, which
    // the LUT's domain map takes, not the ratio to the output scale.
    std::optional<RequantScales> scales = computeRequantScales(
        *input, *weights, biasDequant, gelu ? 1.0 : output->scale, channels);
    if (!scales) {
      return rewriter.notifyMatchFailure(
          quant, "requantization ratio out of range, or a live channel's "
                 "factor below what the BS lanes carry");
    }
    // A dead channel's refolded bias is a linear output code.
    if (gelu && !scales->deadChannels.empty()) {
      return rewriter.notifyMatchFailure(quant, "dead channel under a GELU");
    }
    // The dead-channel fold reads and rewrites a filter channel-major, which
    // a [K, N] weight is not: with a channel that needs it, the layer stays
    // as it is (no stock model has one since the BS shift lanes).
    if (columnMajor && !scales->deadChannels.empty()) {
      return rewriter.notifyMatchFailure(quant, "dead channel on a [K, N] weight");
    }

    Location loc = matmul.getLoc();
    rewriter.setInsertionPoint(quant);
    auto [filterCodes, biasCodes] = foldDeadChannels(
        rewriter, loc, *scales, weights->codes,
        biasDequant ? biasDequant.getInput() : Value(), channels);
    Type i8 = rewriter.getI8Type();
    Type i32 = rewriter.getI32Type();

    // [M, K] or [1, M, K] -> NHWC [1, 1, M, K], M from the codes.
    Value codes = input->codes;
    if (codes.getType() != codesType) {
      codes = tensor::CastOp::create(rewriter, loc, codesType, codes);
    }
    if (input->isUnsigned) {
      codes = emitShift(rewriter, loc, codes);
    }
    SmallVector<ReassociationIndices> toImage =
        codesRank == 2 ? SmallVector<ReassociationIndices>{{0, 1, 2}, {3}}
                       : SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}};
    OpFoldResult rows = tensor::getMixedSize(rewriter, loc, codes, codesRank - 2);
    OpFoldResult one = rewriter.getIndexAttr(1);
    SmallVector<OpFoldResult> imageSizes = {one, one, rows,
                                            rewriter.getIndexAttr(depth)};
    auto imageType = RankedTensorType::get(
        {1, 1, codesType.getDimSize(codesRank - 2), depth}, i8);
    Value image = tensor::ExpandShapeOp::create(rewriter, loc, imageType, codes,
                                                toImage, imageSizes);
    // [K, N] -> HWCF [1, 1, K, N]; the [N, K] form is transposed first.
    Value matrix = filterCodes;
    if (!columnMajor) {
      Value weightEmpty =
          tensor::EmptyOp::create(rewriter, loc, {depth, channels}, i8);
      matrix = linalg::TransposeOp::create(rewriter, loc, filterCodes,
                                           weightEmpty, ArrayRef<int64_t>{1, 0})
                   .getResult()[0];
    }
    SmallVector<ReassociationIndices> toFilter = {{0, 1, 2}, {3}};
    Value filter = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get({1, 1, depth, channels}, i8),
        matrix, toFilter);

    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
    SmallVector<OpFoldResult> accSizes = {one, one, rows,
                                          rewriter.getIndexAttr(channels)};
    Value accEmpty = tensor::EmptyOp::create(rewriter, loc, accSizes, i32);
    Value accInit = linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                           ValueRange{accEmpty})
                        .getResult(0);
    auto attrType = RankedTensorType::get({2}, rewriter.getIntegerType(64));
    Value integerAcc =
        linalg::Conv2DNhwcHwcfOp::create(
            rewriter, loc, TypeRange{accInit.getType()},
            ValueRange{image, filter}, ValueRange{accInit},
            DenseIntElementsAttr::get(attrType, ArrayRef<int64_t>{1, 1}),
            DenseIntElementsAttr::get(attrType, ArrayRef<int64_t>{1, 1}))
            .getResult(0);
    Value bias = emitFoldedBias(rewriter, loc, biasCodes, filter,
                                input->zeroPoint, channels);
    Value result = gelu
                       ? emitGeluRequantTail(rewriter, loc, integerAcc, bias,
                                             *scales, *output)
                       : emitRequantTail(rewriter, loc, integerAcc, bias,
                                         *scales, *output, ArrayRef<int64_t>{});
    if (gelu && output->isUnsigned) {
      result = emitShift(rewriter, loc, result);
    }
    SmallVector<ReassociationIndices> toMatrix =
        rank == 2 ? SmallVector<ReassociationIndices>{{0, 1, 2}, {3}}
                  : SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}};
    result = tensor::CollapseShapeOp::create(
        rewriter, loc, quant->getResult(0).getType(), result, toMatrix);
    rewriter.replaceOp(quant, result);
    return success();
  }
};

/// `linalg.transpose` of int8 `codes`, moved as 64-bit words when it can be.
///
/// A head split that keeps the innermost dimension in place (Q and V,
/// `[1, M, 12, 64] -> [1, 12, M, 64]`) only moves whole 64-byte rows, but
/// IREE's CPU codegen moves an i8 transpose a byte at a time: 51 us a call
/// in QDQ BERT, 80 us standalone. Bitcast to i64, transpose eight times
/// fewer elements, and bitcast back: 24 us standalone, the same bytes.
/// `iree_tensor_ext.bitcast` is cloned into the transpose's dispatch, so
/// it costs no copy of its own. A permutation that moves the innermost
/// dimension (K, `[1, M, 12, 64] -> [1, 12, 64, M]`) is a real byte
/// transpose and stays i8.
static Value transposeCodes(PatternRewriter &rewriter, Location loc,
                            Value codes, ArrayRef<int64_t> permutation) {
  auto type = cast<RankedTensorType>(codes.getType());
  int64_t rank = type.getRank();
  int64_t inner = rank > 0 ? type.getDimSize(rank - 1) : ShapedType::kDynamic;
  constexpr int64_t kWordBytes = 8;
  if (rank == 0 || permutation.back() != rank - 1 ||
      ShapedType::isDynamic(inner) || inner % kWordBytes != 0) {
    Value empty = tensor::EmptyOp::create(
        rewriter, loc, permutedSizes(rewriter, loc, codes, permutation),
        type.getElementType());
    return linalg::TransposeOp::create(rewriter, loc, codes, empty, permutation)
        .getResult()[0];
  }
  Type i64 = rewriter.getI64Type();
  auto dynamicDims = [&](Value value) {
    SmallVector<Value> dims;
    auto valueType = cast<RankedTensorType>(value.getType());
    for (int64_t d = 0; d < valueType.getRank(); ++d) {
      if (valueType.isDynamicDim(d)) {
        dims.push_back(tensor::DimOp::create(rewriter, loc, value, d));
      }
    }
    return dims;
  };
  SmallVector<int64_t> wordShape(type.getShape());
  wordShape.back() = inner / kWordBytes;
  auto wordType = RankedTensorType::get(wordShape, i64);
  // Only the innermost (static) extent changes, so a bitcast's dynamic
  // extents are its source's.
  SmallVector<Value> sourceDims = dynamicDims(codes);
  Value words = IREE::TensorExt::BitCastOp::create(
      rewriter, loc, wordType, codes, sourceDims, sourceDims);
  Value empty = tensor::EmptyOp::create(
      rewriter, loc, permutedSizes(rewriter, loc, words, permutation), i64);
  Value moved =
      linalg::TransposeOp::create(rewriter, loc, words, empty, permutation)
          .getResult()[0];
  auto movedType = cast<RankedTensorType>(moved.getType());
  SmallVector<int64_t> byteShape(movedType.getShape());
  byteShape.back() = inner;
  SmallVector<Value> movedDims = dynamicDims(moved);
  return IREE::TensorExt::BitCastOp::create(
      rewriter, loc, RankedTensorType::get(byteShape, type.getElementType()),
      moved, movedDims, movedDims);
}

/// What `FoldProjectionBias` and `FoldGeluEpilogue` both start from: a QDQ
/// transformer projection's bias add, which ORT's `quantize_static` puts
/// after the matmul output's own Q/DQ round trip,
///
///   %q1 = quantize_affine(expand(%mm) : [1, M, N], s1, z1)
///   %a  = elementwise <add>(%b : [N] f32 const, dequantize_affine(%q1))
///
/// (either operand order), over a matmul `DQ(x) @ DQ(w)` with a `[K, N]`
/// weight broadcast to the unit batch (FuseQdqMatmul's MatMul form), with
/// the bias already on the accumulator's grid `sx * sw[n]`.
struct ProjectionBias {
  linalg::ElementwiseOp add;
  /// `expand(%mm)`, the f32 `[1, M, N]` projection.
  Value product;
  linalg::MatmulOp matmul;
  QuantizeAffineOp roundTrip;
  SmallVector<int32_t> biasCodes;
  SmallVector<float> biasScales;
  int64_t channels = 0;
};

/// Matches the bias add `biased` is (see `ProjectionBias`); null when the
/// chain is not that, or the projection may not go to the NPU. The caller
/// checks `biased`'s own uses.
static std::optional<ProjectionBias> matchProjectionBias(Value biased) {
  MLIRContext *context = biased.getContext();
  auto add = biased.getDefiningOp<linalg::ElementwiseOp>();
  if (!add || add.getKind() != linalg::ElementwiseKind::add ||
      add.getNumDpsInputs() != 2 ||
      cast<RankedTensorType>(biased.getType()).getRank() != 3) {
    return std::nullopt;
  }
  AffineMap identity3 = AffineMap::getMultiDimIdentityMap(3, context);
  AffineMap column =
      AffineMap::get(3, 0, {getAffineDimExpr(2, context)}, context);
  SmallVector<AffineMap> addMaps = add.getIndexingMapsArray();
  int biasIndex = addMaps[0] == column ? 0 : 1;
  if (addMaps[biasIndex] != column || addMaps[1 - biasIndex] != identity3 ||
      addMaps[2] != identity3) {
    return std::nullopt;
  }
  Value projected = add.getDpsInputs()[1 - biasIndex];
  auto dequant = projected.getDefiningOp<DequantizeAffineOp>();
  std::optional<Affine8> middle = matchActivationDequant(dequant);
  if (!middle || middle->isUnsigned ||
      !rocket_shape::hasOneDataUse(projected)) {
    return std::nullopt;
  }
  auto roundTrip = middle->codes.getDefiningOp<QuantizeAffineOp>();
  std::optional<Affine8> rounded =
      roundTrip ? matchOutputQuant(roundTrip) : std::nullopt;
  if (!rounded || rounded->isUnsigned || rounded->scale != middle->scale ||
      rounded->zeroPoint != middle->zeroPoint ||
      !rocket_shape::hasOneDataUse(middle->codes) ||
      !roundTrip.getZeroPoint()) {
    return std::nullopt;
  }
  // The projection: a matmul's [1, M, N] result, `DQ(x) @ DQ(w)` with a
  // [K, N] weight broadcast to the unit batch (FuseQdqMatmul's MatMul form).
  Value product = rounded->codes;
  auto productType = cast<RankedTensorType>(product.getType());
  auto productExpand = product.getDefiningOp<tensor::ExpandShapeOp>();
  auto matmul = productExpand
                    ? productExpand.getSrc().getDefiningOp<linalg::MatmulOp>()
                    : nullptr;
  if (!matmul || matmul.hasUserDefinedMaps() ||
      productType.getDimSize(0) != 1 ||
      ShapedType::isDynamic(productType.getDimSize(2))) {
    return std::nullopt;
  }
  // Offload-only. On the CPU IREE fuses the int8 transpose into the
  // projection's own dispatch, which then misses the data-tiled int8
  // ukernel: QDQ BERT `--no-offload --int8-data-tiling all` went 68 ->
  // 144 ms with the fold.
  if (rocketSectionRefusal(matmul) || rocketFloatNumerics(matmul)) {
    return std::nullopt;
  }
  int64_t channels = productType.getDimSize(2);
  Value lhs = matmul.getDpsInputs()[0];
  if (Value source = unitBatchSource(lhs)) {
    lhs = source;
  }
  if (auto cast = lhs.getDefiningOp<tensor::CastOp>()) {
    lhs = cast.getSource();
  }
  std::optional<Affine8> input =
      matchActivationDequant(lhs.getDefiningOp<DequantizeAffineOp>());
  Value rhs = matmul.getDpsInputs()[1];
  Value rhsSource = unitBatchSource(rhs);
  auto broadcast =
      rhsSource ? rhsSource.getDefiningOp<linalg::BroadcastOp>() : nullptr;
  if (!input || !broadcast ||
      broadcast.getDimensions() != ArrayRef<int64_t>{0}) {
    return std::nullopt;
  }
  std::optional<WeightDequant> weights = matchWeightDequant(
      broadcast.getInput().getDefiningOp<DequantizeAffineOp>(), 1);
  if (!weights || (weights->scales.size() != 1 &&
                   static_cast<int64_t>(weights->scales.size()) != channels)) {
    return std::nullopt;
  }
  std::optional<SmallVector<double>> bias =
      constantF32Vector(add.getDpsInputs()[biasIndex], channels);
  if (!bias) {
    return std::nullopt;
  }
  // The bias on the accumulator's grid, and the grid as its scale.
  ProjectionBias result;
  result.add = add;
  result.product = product;
  result.matmul = matmul;
  result.roundTrip = roundTrip;
  result.channels = channels;
  for (int64_t n = 0; n < channels; ++n) {
    double grid = input->scale * weightScaleOf(*weights, n);
    double code = std::nearbyint((*bias)[n] / grid);
    if (!(std::abs(code) < 2147483647.0)) {
      return std::nullopt;
    }
    result.biasCodes.push_back(static_cast<int32_t>(code));
    result.biasScales.push_back(static_cast<float>(grid));
  }
  return result;
}

/// `expand(%mm) + DQ(round(b / (sx * sw[n])), sx * sw[n])`: the `Q(matmul +
/// DQ(bias))` operand FuseQdqMatmul's Gemm-bias path takes, the bias on the
/// BS plane.
static Value emitGridBias(PatternRewriter &rewriter, Location loc,
                          const ProjectionBias &projection) {
  MLIRContext *context = rewriter.getContext();
  int64_t channels = projection.channels;
  Type i32 = rewriter.getI32Type();
  auto biasType = RankedTensorType::get({channels}, i32);
  auto scaleType = RankedTensorType::get({channels}, rewriter.getF32Type());
  Value biasConst = arith::ConstantOp::create(
      rewriter, loc, biasType,
      DenseElementsAttr::get(biasType,
                             ArrayRef<int32_t>(projection.biasCodes)));
  Value scaleConst = arith::ConstantOp::create(
      rewriter, loc, scaleType,
      DenseElementsAttr::get(scaleType,
                             ArrayRef<float>(projection.biasScales)));
  Value biasEmpty =
      tensor::EmptyOp::create(rewriter, loc, {channels}, rewriter.getF32Type());
  AffineMap identity1 = AffineMap::getMultiDimIdentityMap(1, context);
  Value biasValue =
      DequantizeAffineOp::create(
          rewriter, loc, TypeRange{biasEmpty.getType()}, biasConst, scaleConst,
          Value(), biasEmpty,
          rewriter.getAffineMapArrayAttr({identity1, identity1, identity1}),
          IntegerAttr(), IntegerAttr(), /*input_unsigned=*/false,
          /*zp_unsigned=*/false)
          ->getResult(0);
  AffineMap identity3 = AffineMap::getMultiDimIdentityMap(3, context);
  AffineMap column =
      AffineMap::get(3, 0, {getAffineDimExpr(2, context)}, context);
  return linalg::ElementwiseOp::create(
             rewriter, loc, ValueRange{projection.product, biasValue},
             ValueRange{linalg::ElementwiseOp(projection.add).getDpsInits()[0]},
             linalg::ElementwiseKind::add,
             rewriter.getAffineMapArrayAttr({identity3, column, identity3}))
      ->getResult(0);
}

/// A QDQ transformer's Q/K/V projection and the head split after it, made
/// one requantization on the NPU and a layout change on the CPU. ORT's
/// `quantize_static` adds a projection's bias after the matmul output's own
/// Q/DQ, and the head split then reshapes, transposes, scales (Q and K, by
/// `1/sqrt(sqrt(head_dim))`) and quantizes again:
///
///   %q1 = quantize_affine(expand(%mm) : [1, M, N], s1, z1)
///   %d1 = dequantize_affine(%q1, s1, z1)
///   %a  = elementwise <add>(%b : [N] f32 const, %d1)  // either order
///   %e  = expand_shape(%a) : [1, M, H, D]          // or tensor.reshape
///   %t  = transpose(%e)
///   %m  = elementwise <mul>(%t, %c : f32 scalar)       // optional, c > 0
///   %q2 = quantize_affine(%m, s2, z2)
///
/// On the CPU that is a dequantize, a bias add, a scale and a quantize per
/// element, 36 dispatches and 3.5 ms of QDQ BERT-base
/// (agent-docs/qdq-bert-profile.md lever 5). Rewritten:
///
///   %bq  = round(%b[n] / (sx * sw[n])) : [N] i32 const
///   %a'  = elementwise <add>(expand(%mm), dequantize_affine(%bq, sx * sw[n]))
///   %q'  = quantize_affine(%a', s2 / c, z2) : [1, M, N] i8
///   %q2' = transpose(expand_shape(%q'))               // i8, layout only
///
/// `%q'` is exactly the `Q(matmul + DQ(bias))` form `FuseQdqMatmul` puts on
/// the requantized NPU path, with the bias on the BS plane and `s2 / c` in
/// the output scale. What stays on the CPU moves bytes.
///
/// Only where the projection may go to the NPU: under `rocket.no_npu`
/// (`--cpu`, `--no-offload`) or a `--place` rule that keeps it off, the
/// chain is left as it is, as the other offload-only rewrites leave theirs.
///
/// Not bit-exact, by design: the `Q1`/`DQ1` round trip is gone, so the
/// output is rounded once, to `s2 / c`, instead of first to `s1` and then to
/// `s2` -- closer to the float model, and away from ORT's emulation of the
/// QDQ graph by up to one code. The bias is rounded to the accumulator's
/// grid `sx * sw[n]`, as `quantize_static` rounds a convolution's bias.
struct FoldProjectionBias : public OpRewritePattern<QuantizeAffineOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeAffineOp quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Affine8> output = matchOutputQuant(quant);
    if (!output || output->isUnsigned) {
      return failure();
    }
    MLIRContext *context = rewriter.getContext();
    Value value = output->codes;
    // The optional scale by a positive scalar constant.
    double factor = 1.0;
    if (auto mul = value.getDefiningOp<linalg::ElementwiseOp>()) {
      SmallVector<AffineMap> maps = mul.getIndexingMapsArray();
      int64_t rank = cast<RankedTensorType>(value.getType()).getRank();
      AffineMap identity = AffineMap::getMultiDimIdentityMap(rank, context);
      if (mul.getKind() != linalg::ElementwiseKind::mul ||
          mul.getNumDpsInputs() != 2 || maps.size() != 3 ||
          maps[0] != identity || maps[1].getNumResults() != 0 ||
          maps[2] != identity || !rocket_shape::hasOneDataUse(value)) {
        return failure();
      }
      Attribute attr;
      auto dense = matchPattern(mul.getDpsInputs()[1], m_Constant(&attr))
                       ? dyn_cast<DenseFPElementsAttr>(attr)
                       : nullptr;
      if (!dense || !dense.isSplat() || !dense.getElementType().isF32()) {
        return failure();
      }
      factor = dense.getSplatValue<APFloat>().convertToDouble();
      if (!isPositiveFinite(factor)) {
        return failure();
      }
      value = mul.getDpsInputs()[0];
    }
    auto transpose = value.getDefiningOp<linalg::TransposeOp>();
    if (!transpose || !rocket_shape::hasOneDataUse(value)) {
      return failure();
    }
    // The split into heads: an `expand_shape`, or, on a model imported with
    // a symbolic sequence length, a `tensor.reshape` to extents computed at
    // run time. Either means the same on the codes.
    Operation *split = transpose.getInput().getDefiningOp();
    auto expand = dyn_cast_or_null<tensor::ExpandShapeOp>(split);
    auto reshape = dyn_cast_or_null<tensor::ReshapeOp>(split);
    Value biased = expand    ? expand.getSrc()
                   : reshape ? reshape.getSource()
                             : Value();
    if (!biased || !rocket_shape::hasOneDataUse(transpose.getInput()) ||
        cast<RankedTensorType>(biased.getType()).getRank() != 3) {
      return failure();
    }
    // The bias add, on the [1, M, N] dequantized projection.
    if (!rocket_shape::hasOneDataUse(biased)) {
      return failure();
    }
    std::optional<ProjectionBias> projection = matchProjectionBias(biased);
    if (!projection) {
      return failure();
    }
    double newScale = output->scale / factor;
    if (!isPositiveFinite(newScale) ||
        !std::isfinite(static_cast<float>(newScale))) {
      return failure();
    }

    Location loc = quant.getLoc();
    rewriter.setInsertionPoint(quant);
    Value sum = emitGridBias(rewriter, loc, *projection);
    // The round trip's quantization, cloned onto the sum at the final scale
    // and zero point: same [1, M, N] shape, maps and range.
    QuantizeAffineOp roundTrip = projection->roundTrip;
    auto requant = cast<QuantizeAffineOp>(rewriter.clone(*roundTrip));
    Value scaleValue = arith::ConstantOp::create(
        rewriter, loc, rewriter.getF32FloatAttr(static_cast<float>(newScale)));
    Value zeroValue = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getIntegerAttr(roundTrip.getZeroPoint().getType(),
                                output->zeroPoint));
    rewriter.modifyOpInPlace(requant, [&] {
      requant.getInputMutable().assign(sum);
      requant.getScaleMutable().assign(scaleValue);
      requant.getZeroPointMutable().assign(zeroValue);
    });
    // The head split, on the codes.
    Type i8 = rewriter.getI8Type();
    Value codes =
        expand ? tensor::ExpandShapeOp::create(
                     rewriter, loc, withElementType(expand.getResultType(), i8),
                     requant->getResult(0), expand.getReassociationIndices(),
                     expand.getMixedOutputShape())
                     .getResult()
               : tensor::ReshapeOp::create(
                     rewriter, loc,
                     withElementType(reshape.getResult().getType(), i8),
                     requant->getResult(0), reshape.getShape())
                     .getResult();
    rewriter.replaceOp(quant, transposeCodes(rewriter, loc, codes,
                                             transpose.getPermutation()));
    return success();
  }
};

/// A QDQ transformer's FFN up and the GELU after it, made one requantization
/// on the NPU with GELU in its DPU pass (P14 lever 2b). ORT's
/// `quantize_static` adds the bias after the matmul output's own Q/DQ, and
/// quantizes again after the GELU:
///
///   %q1 = quantize_affine(expand(%mm) : [1, M, N], s1, z1)
///   %a  = elementwise <add>(%b : [N] f32 const, dequantize_affine(%q1))
///   %g  = GELU(%a)                          // `matchGeluChain`'s five ops
///   %q2 = quantize_affine(%g, s2, z2)
///
/// On the CPU that is lever 2's `[N x 256]` GELU table, its own dispatch
/// between FFN up and FFN down. Rewritten, as `FoldProjectionBias` rewrites
/// a Q/K/V projection:
///
///   %a' = elementwise <add>(expand(%mm), dequantize_affine(round(%b[n] /
///         (sx * sw[n])), sx * sw[n]))
///   %q2 = quantize_affine(GELU(%a'), s2, z2)
///
/// which `FuseQdqMatmul` then puts on the requantized NPU path with a LUT
/// epilogue: the bias on the BS plane, GELU in the DPU's LUT, `s2` in the
/// output conversion. FFN up writes GELU's codes and FFN down reads them,
/// with no CPU dispatch between.
///
/// Only where the projection may go to the NPU: under `rocket.no_npu`
/// (`--cpu`, `--no-offload`) or a `--place` rule that keeps it off, the
/// chain is left to lever 2's table (`rocket-tabulate-int8-elementwise`),
/// which needs the `Q1`/`DQ1` codes this removes.
///
/// Not bit-exact, by design: `Q1` is gone, so GELU sees `x @ W + b`
/// unrounded instead of rounded to `s1` -- closer to the float model. The
/// LUT's own error is under 0.01 of an output step
/// (`iree-rocket-hal/tests/conv_lut_epilogue_hw.rs`).
struct FoldGeluEpilogue : public OpRewritePattern<QuantizeAffineOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeAffineOp quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Affine8> output = matchOutputQuant(quant);
    if (!output || output->isUnsigned) {
      return failure();
    }
    Value biased = matchGeluChain(output->codes);
    if (!biased) {
      return failure();
    }
    std::optional<ProjectionBias> projection = matchProjectionBias(biased);
    if (!projection) {
      return failure();
    }
    rewriter.setInsertionPoint(quant);
    Value sum = emitGridBias(rewriter, quant.getLoc(), *projection);
    // The chain reads the sum where it read the round trip's bias add.
    rewriter.replaceAllUsesWith(biased, sum);
    return success();
  }
};

/// Rebuilds the elementwise ops between `from` and `to` (a chain
/// `matchGeluChain` accepted, `to` its result and `from` its input) over
/// `replacement`, a rank-2 value standing for `from`: each op keeps its kind
/// and its rank-0 scalar operands, and every other operand and the result
/// take the rank-2 identity. Returns `to`'s counterpart.
static Value rebuildChainAtRank2(PatternRewriter &rewriter, Location loc,
                                 Value to, Value from, Value replacement) {
  MLIRContext *context = rewriter.getContext();
  llvm::SetVector<Operation *> chain;
  std::function<void(Value)> visit = [&](Value v) {
    if (v == from) {
      return;
    }
    auto op = v.getDefiningOp<linalg::ElementwiseOp>();
    if (!op || chain.contains(op)) {
      return;
    }
    for (Value in : op.getDpsInputs()) {
      visit(in);
    }
    chain.insert(op);
  };
  visit(to);
  AffineMap identity2 = AffineMap::getMultiDimIdentityMap(2, context);
  AffineMap scalar2 = AffineMap::get(2, 0, {}, context);
  IRMapping mapping;
  mapping.map(from, replacement);
  SmallVector<OpFoldResult> sizes =
      tensor::getMixedSizes(rewriter, loc, replacement);
  Type f32 = rewriter.getF32Type();
  for (Operation *op : chain) {
    auto elementwise = cast<linalg::ElementwiseOp>(op);
    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;
    for (Value in : elementwise.getDpsInputs()) {
      if (cast<RankedTensorType>(in.getType()).getRank() == 0) {
        inputs.push_back(in);
        maps.push_back(scalar2);
      } else {
        inputs.push_back(mapping.lookup(in));
        maps.push_back(identity2);
      }
    }
    maps.push_back(identity2);
    Value empty = tensor::EmptyOp::create(rewriter, loc, sizes, f32);
    Value result =
        linalg::ElementwiseOp::create(rewriter, loc, inputs, ValueRange{empty},
                                      elementwise.getKind(),
                                      rewriter.getAffineMapArrayAttr(maps))
            ->getResult(0);
    mapping.map(elementwise->getResult(0), result);
  }
  return mapping.lookup(to);
}

/// `FoldGeluEpilogue` for the other spelling of a QDQ FFN up: ONNX
/// Runtime's `MatMulAddFusion` (which `tools/export_onnx.py bert_base`'s
/// constant folding runs) writes FFN up as `Reshape -> Gemm (bias inside)
/// -> Reshape`, so `quantize_static` quantizes the bias as the Gemm's int32
/// input and the matmul's round trip comes after it:
///
///   %s  = elementwise <add>(%mm : [M, N], dequantize_affine(%bq : [N] i32))
///   %d1 = dequantize_affine(quantize_affine(%s, s1, z1), s1, z1)
///   %g  = GELU(expand_shape(%d1) : [1, M, N])  // `matchGeluChain`'s ops
///   %q2 = quantize_affine(collapse_shape(%g) : [M, N], s2, z2)
///
/// Rewritten, the GELU rebuilt at rank 2 on the sum:
///
///   %q2 = quantize_affine(GELU(%s) : [M, N], s2, z2)
///
/// which is `FuseQdqMatmul`'s rank-2 `Q(GELU(matmul + DQ(bias)))`: the
/// requantized NPU path with GELU in the DPU's LUT, and FFN up writing the
/// codes FFN down reads. The bias needs no regridding: `quantize_static`
/// already put it on `sx * sw[n]`, and `FuseQdqMatmul` checks that.
///
/// Same conditions and the same arithmetic change as `FoldGeluEpilogue`:
/// offload-only (under `rocket.no_npu` or a `--place` rule that keeps it off
/// the chain stays as it is), and not bit-exact, since `Q1` is gone and GELU
/// sees the unrounded sum.
struct FoldGemmGeluEpilogue : public OpRewritePattern<QuantizeAffineOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeAffineOp quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Affine8> output = matchOutputQuant(quant);
    if (!output || output->isUnsigned) {
      return failure();
    }
    // [M, N] over the unit batch: collapse_shape [[0, 1], [2]] of [1, M, N].
    auto isUnitBatch = [](ArrayRef<ReassociationIndices> reassociation) {
      return reassociation.size() == 2 && reassociation[0].size() == 2 &&
             reassociation[1].size() == 1;
    };
    auto collapse = output->codes.getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse || collapse.getSrcType().getRank() != 3 ||
        collapse.getSrcType().getDimSize(0) != 1 ||
        !isUnitBatch(collapse.getReassociationIndices()) ||
        !rocket_shape::hasOneDataUse(output->codes) ||
        !rocket_shape::hasOneDataUse(collapse.getSrc())) {
      return failure();
    }
    Value gelu = collapse.getSrc();
    Value x = matchGeluChain(gelu);
    auto expand = x ? x.getDefiningOp<tensor::ExpandShapeOp>() : nullptr;
    if (!expand || expand.getSrcType().getRank() != 2 ||
        !isUnitBatch(expand.getReassociationIndices()) ||
        !rocket_shape::hasOneDataUse(expand.getSrc())) {
      return failure();
    }
    // The matmul's own round trip, int8 in and out at one scale.
    std::optional<Affine8> middle = matchActivationDequant(
        expand.getSrc().getDefiningOp<DequantizeAffineOp>());
    if (!middle || middle->isUnsigned ||
        !rocket_shape::hasOneDataUse(middle->codes)) {
      return failure();
    }
    auto roundTrip = middle->codes.getDefiningOp<QuantizeAffineOp>();
    std::optional<Affine8> rounded =
        roundTrip ? matchOutputQuant(roundTrip) : std::nullopt;
    if (!rounded || rounded->isUnsigned || rounded->scale != middle->scale ||
        rounded->zeroPoint != middle->zeroPoint ||
        !rocket_shape::hasOneDataUse(rounded->codes)) {
      return failure();
    }
    // The Gemm's sum: a rank-2 matmul plus a DQ'd int32 bias over rows.
    Value sum = rounded->codes;
    auto add = sum.getDefiningOp<linalg::ElementwiseOp>();
    MLIRContext *context = rewriter.getContext();
    AffineMap identity2 = AffineMap::getMultiDimIdentityMap(2, context);
    AffineMap row = AffineMap::get(2, 0, {getAffineDimExpr(1, context)}, context);
    if (!add || add.getKind() != linalg::ElementwiseKind::add ||
        add.getNumDpsInputs() != 2 ||
        add.getIndexingMapsArray() !=
            SmallVector<AffineMap>{identity2, row, identity2}) {
      return failure();
    }
    auto matmul = add.getDpsInputs()[0].getDefiningOp<linalg::MatmulOp>();
    auto bias = add.getDpsInputs()[1].getDefiningOp<DequantizeAffineOp>();
    if (!matmul || matmul.hasUserDefinedMaps() || !bias ||
        !bias.getInputType().getElementType().isSignlessInteger(32)) {
      return failure();
    }
    // Offload-only, as `matchProjectionBias` is.
    if (rocketSectionRefusal(matmul) || rocketFloatNumerics(matmul)) {
      return failure();
    }
    rewriter.setInsertionPoint(quant);
    Value rebuilt = rebuildChainAtRank2(rewriter, quant.getLoc(), gelu, x, sum);
    rewriter.modifyOpInPlace(quant,
                             [&] { quant.getInputMutable().assign(rebuilt); });
    return success();
  }
};

struct RocketFuseQdqConvPass
    : public PassWrapper<RocketFuseQdqConvPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketFuseQdqConvPass)

  StringRef getArgument() const final { return "rocket-fuse-qdq-conv"; }
  StringRef getDescription() const final {
    return "Rewrites an ONNX QDQ convolution, Q(conv(DQ(x), DQ(w)) + DQ(b)), "
           "or fully-connected layer as a 1x1 convolution, "
           "with per-tensor or per-channel weight scales, into the canonical "
           "requantized int8 form "
           "the Rocket int8_requant matchers claim, folding the input zero "
           "point into the bias.";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    math::MathDialect, tensor::TensorDialect,
                    IREE::TensorExt::IREETensorExtDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    GreedyRewriteConfig config;
    config.enableFolding(false);
    // First, on its own: the head-split fold needs the projection's output
    // Q/DQ round trip, which FuseQdqMatmul would otherwise claim as it is.
    {
      RewritePatternSet fold(context);
      fold.add<FoldProjectionBias, FoldGeluEpilogue, FoldGemmGeluEpilogue>(
          context);
      if (failed(applyPatternsGreedily(getOperation(), std::move(fold),
                                       config))) {
        return signalPassFailure();
      }
    }
    RewritePatternSet patterns(context);
    patterns.add<FuseQdqConv, FuseQdqDepthwiseConv, FuseQdqMatmul>(context);
    // Retire the shape queries the patterns skip, so the f32 chain a rewrite
    // replaced dies (RocketShapeQueries.h). None with static extents.
    rocket_shape::populateShapeQueryResolutionPatterns(patterns);
    // No folding, as in the other int8 fusions: the folder would hoist the
    // canonical generic's scalar operands and fold its transposes before
    // the matchers see them.
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketFuseQdqConvPass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
