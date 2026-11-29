// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Two passes that put a quantized op the ONNX importer leaves in float, between
// a DequantizeLinear and a QuantizeLinear, into the int8 form a Rocket matcher
// claims: `rocket-fuse-int8-residual-add` (the residual tail, below) and
// `rocket-fuse-int8-max-pool` (see `FuseInt8MaxPool`).
//
// The residual add: puts a quantized residual block's tail --
// `Q(relu(DQ(a) + DQ(b)))` with both operands int8 -- into the one canonical
// form the int8 element-wise add matcher claims.
//
// An ONNX QOperator model whose residual Add reads both operands through
// DequantizeLinear (tools/quantize_onnx_int8.py --quantize-residual-skip)
// arrives here as five ops on NCHW `ui8` tensors:
//
//   %fa  = generic(%a)        // extui, subi za, sitofp, mulf sa
//   %fb  = generic(%b)        // the same, or uitofp, mulf sb when zb is 0
//   %sum = linalg.add(%fa, %fb)
//   %r   = generic(%sum)      // cmpf ugt 0, select: ReLU
//   %q   = generic(%r)        // divf so, roundeven, addf zo, clamp [0, 255],
//                             // fptoui
//
// The NPU's int8 EW add computes exactly that, apart from rounding ties
// (iree-rocket-hal tests/ew_int8_add_hw.rs), on signed int8 NHWC cubes. So
// this pass emits, for each match:
//
//   %as  = transpose(addi(%a, -128)) to NHWC      // and %bs
//   %out = generic(%as, %bs, sa, za-128, sb, zb-128, so, zo-128, 0, -128, 127)
//   %q'  = addi(transpose(%out) to NCHW, -128)    // replaces %q
//
// The canonical generic is the same arithmetic in the signed encoding --
// `u8 - zp == s8 - (zp - 128)`, and `clamp(round(y) + zo, 0, 255) - 128 ==
// clamp(round(y) + zo - 128, -128, 127)` -- so a build whose matcher declines
// it (or `--no-offload`) is still exact. Its scalars are operands rather
// than body constants for the reason `rocket-fuse-int8-requant-epilogue`
// gives: `cast_compatible_dag_from_root` cannot match a captured value, and
// the canonicaliser hoists body constants out anyway.
//
// The shifts and transposes are not new work on a chained path. The conv
// producing `%a` ends in `transpose(addi(nhwc_s8, -128))` and every conv
// reading `%q` starts with `transpose(addi(nchw_u8, -128))`; with this
// rewrite each pair meets its inverse, and dispatch formation folds them.
//
// The ReLU is required, but it may be folded into the QuantizeLinear: ONNX
// Runtime's `quantize_static` (QDQ) deletes a Relu whose QuantizeLinear has
// `zero_point == quant_min`, since with that zero point the clamp alone sends
// every negative value to the code of 0. So `Q(DQ(a) + DQ(b))` whose output
// zero point equals its `quant_min` is the same tail as `Q(relu(...))`, code
// for code, and is rewritten the same way. A residual Add with no activation
// and any other zero point (a MobileNetV2 linear bottleneck's) has no target
// yet and is declined.
//
// Signed codes. ORT's default QDQ (S8S8) stores activations as `i8` in
// [-128, 127], with the zero point already in that encoding. Such an operand
// or result is already what the canonical form and the matcher want, so it
// gets no `addi -128` shift and no zero-point adjustment; each operand and
// the result is shifted only when its own codes are `ui8`.
//
// Since IREE 3.14 the importer no longer spells DequantizeLinear and
// QuantizeLinear as the `linalg.generic`s drawn above: they arrive as
// `iree_linalg_ext.dequantize_affine` and `iree_linalg_ext.quantize_affine`.
// Both forms are accepted (`matchDequant`, `matchQuant`). The affine ops
// state the same arithmetic -- round half to even, clamp to
// `[quant_min, quant_max]` -- so the rewrite is unchanged.

#include "RocketSections.h"
#include "RocketShapeQueries.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

constexpr int64_t kEncodingShift = -128;

static bool isIdentityElementwise(linalg::GenericOp op) {
  return op.getNumResults() == 1 && op.isAllParallelLoops() &&
         llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap map) { return map.isIdentity(); });
}

static SmallVector<Operation *> matchBody(linalg::GenericOp op,
                                          ArrayRef<StringRef> opNames) {
  SmallVector<Operation *> matched;
  Block &body = op.getRegion().front();
  auto it = body.begin();
  for (StringRef name : opNames) {
    if (it == body.end() || it->getName().getStringRef() != name) {
      return {};
    }
    matched.push_back(&*it);
    ++it;
  }
  if (it == body.end() || !isa<linalg::YieldOp>(*it) ||
      std::next(it) != body.end()) {
    return {};
  }
  return matched;
}

static std::optional<double> constantFloat(linalg::GenericOp op, Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getArgNumber() >= op.getNumDpsInputs()) {
      return std::nullopt;
    }
    value = op.getDpsInputs()[arg.getArgNumber()];
  }
  APFloat result(0.0f);
  if (!matchPattern(value, m_ConstantFloat(&result))) {
    return std::nullopt;
  }
  return result.convertToDouble();
}

static std::optional<int64_t> constantInt(linalg::GenericOp op, Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getArgNumber() >= op.getNumDpsInputs()) {
      return std::nullopt;
    }
    value = op.getDpsInputs()[arg.getArgNumber()];
  }
  APInt result;
  if (!matchPattern(value, m_ConstantInt(&result))) {
    return std::nullopt;
  }
  return result.getSExtValue();
}

/// The block argument `value` is, as the generic's input index, when it is
/// one of the generic's own (non-init) inputs.
static std::optional<unsigned> inputIndex(linalg::GenericOp op, Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg || arg.getOwner() != &op.getRegion().front() ||
      arg.getArgNumber() >= op.getNumDpsInputs()) {
    return std::nullopt;
  }
  return arg.getArgNumber();
}

/// One 8-bit dequantization: the tensor it reads, its scale, its zero point
/// (in the codes' own encoding), and whether those codes are `ui8`.
struct Dequant {
  Value source;
  double scale = 0.0;
  int64_t zeroPoint = 0;
  bool isUnsigned = true;
};

/// A scalar float constant, or a splat of one.
static std::optional<double> constantFloat(Value value) {
  APFloat result(0.0f);
  if (!value || !matchPattern(value, m_ConstantFloat(&result))) {
    return std::nullopt;
  }
  return result.convertToDouble();
}

/// An 8-bit zero point given as an affine quantization op's operand: absent
/// means 0, and `zp_unsigned` says how to read a narrow integer. It has to be
/// a code of the tensor's own encoding: [0, 255] for `ui8` codes, [-128, 127]
/// for signed ones.
static std::optional<int64_t> affineZeroPoint(Value zeroPoint, bool zpUnsigned,
                                              bool codesUnsigned) {
  if (!zeroPoint) {
    return 0;
  }
  APInt result;
  if (!matchPattern(zeroPoint, m_ConstantInt(&result))) {
    return std::nullopt;
  }
  int64_t value = zpUnsigned ? static_cast<int64_t>(result.getZExtValue())
                             : result.getSExtValue();
  int64_t low = codesUnsigned ? 0 : -128;
  if (value < low || value > low + 255) {
    return std::nullopt;
  }
  return value;
}

/// The maps of a per-tensor affine quantization op over an identity
/// elementwise loop: identity input and output, scalar scale and zero point.
template <typename AffineOp>
static bool isPerTensorIdentity(AffineOp op) {
  return op->getNumResults() == 1 && op.getInputMap().isIdentity() &&
         op.getOutputMap().isIdentity() &&
         op.getScaleMap().getNumResults() == 0 &&
         (!op.getZeroPoint() || op.getZeroPointMap().getNumResults() == 0);
}

/// `iree_linalg_ext.dequantize_affine` over 8-bit codes, `ui8` or signed, per
/// tensor, into f32: the form the IREE 3.14 importer gives DequantizeLinear.
static std::optional<Dequant>
matchAffineDequant(IREE::LinalgExt::DequantizeAffineOp op, Value value) {
  if (!value.hasOneUse() || !isPerTensorIdentity(op) ||
      !op.getInputType().getElementType().isInteger(8) ||
      !op.getOutputType().getElementType().isF32() ||
      !op.getScaleElementType().isF32()) {
    return std::nullopt;
  }
  std::optional<double> scale = constantFloat(op.getScale());
  std::optional<int64_t> zeroPoint = affineZeroPoint(
      op.getZeroPoint(), op.getZpUnsigned(), op.getInputUnsigned());
  if (!scale || !zeroPoint) {
    return std::nullopt;
  }
  Dequant found;
  found.source = op.getInput();
  found.scale = *scale;
  found.zeroPoint = *zeroPoint;
  found.isUnsigned = op.getInputUnsigned();
  return found;
}

static std::optional<Dequant> matchDequant(Value value) {
  if (auto affine =
          value.getDefiningOp<IREE::LinalgExt::DequantizeAffineOp>()) {
    return matchAffineDequant(affine, value);
  }
  auto op = value.getDefiningOp<linalg::GenericOp>();
  if (!op || !value.hasOneUse() || !isIdentityElementwise(op)) {
    return std::nullopt;
  }
  auto sourceType = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!sourceType || !resultType || !sourceType.getElementType().isInteger(8) ||
      !resultType.getElementType().isF32()) {
    return std::nullopt;
  }
  Dequant found;
  found.source = op.getDpsInputs()[0];
  // Zero point 0: the importer spells it uitofp, mulf.
  if (auto ops = matchBody(op, {"arith.uitofp", "arith.mulf"}); !ops.empty()) {
    if (inputIndex(op, ops[0]->getOperand(0)) != 0u ||
        ops[1]->getOperand(0) != ops[0]->getResult(0)) {
      return std::nullopt;
    }
    std::optional<double> scale = constantFloat(op, ops[1]->getOperand(1));
    if (!scale) {
      return std::nullopt;
    }
    found.scale = *scale;
    found.zeroPoint = 0;
    return found;
  }
  auto ops = matchBody(op, {"arith.extui", "arith.subi", "arith.sitofp",
                            "arith.mulf"});
  if (ops.empty() || inputIndex(op, ops[0]->getOperand(0)) != 0u ||
      ops[1]->getOperand(0) != ops[0]->getResult(0) ||
      ops[2]->getOperand(0) != ops[1]->getResult(0) ||
      ops[3]->getOperand(0) != ops[2]->getResult(0)) {
    return std::nullopt;
  }
  std::optional<int64_t> zeroPoint = constantInt(op, ops[1]->getOperand(1));
  std::optional<double> scale = constantFloat(op, ops[3]->getOperand(1));
  if (!zeroPoint || !scale || *zeroPoint < 0 || *zeroPoint > 255) {
    return std::nullopt;
  }
  found.scale = *scale;
  found.zeroPoint = *zeroPoint;
  return found;
}

/// `cmpf ugt %x, 0; select %c, %x, 0` -- the importer's ReLU.
/// An elementwise add whose maps are all identities: what the named
/// `linalg.add` was until LLVM removed the named elementwise ops (IREE 3.14),
/// after which `linalg-specialize-generic-ops` produces
/// `linalg.elementwise kind=#linalg.elementwise_kind<add>` instead. The
/// identity check keeps the old op's semantics: the category op may also
/// carry broadcasting maps, which `linalg.add` could not.
static linalg::ElementwiseOp asIdentityElementwiseAdd(Operation *op) {
  auto add = dyn_cast_or_null<linalg::ElementwiseOp>(op);
  if (!add || add.getKind() != linalg::ElementwiseKind::add ||
      add.getNumDpsInputs() != 2 ||
      !llvm::all_of(add.getIndexingMapsArray(),
                    [](AffineMap map) { return map.isIdentity(); })) {
    return {};
  }
  return add;
}

static bool isRelu(linalg::GenericOp op) {
  if (!isIdentityElementwise(op) || op.getNumDpsInputs() < 1) {
    return false;
  }
  auto ops = matchBody(op, {"arith.cmpf", "arith.select"});
  if (ops.empty()) {
    return false;
  }
  auto cmp = cast<arith::CmpFOp>(ops[0]);
  auto select = cast<arith::SelectOp>(ops[1]);
  std::optional<double> floor = constantFloat(op, cmp.getRhs());
  std::optional<double> otherwise = constantFloat(op, select.getFalseValue());
  return cmp.getPredicate() == arith::CmpFPredicate::UGT &&
         inputIndex(op, cmp.getLhs()) == 0u && floor && *floor == 0.0 &&
         select.getCondition() == cmp.getResult() &&
         select.getTrueValue() == cmp.getLhs() && otherwise &&
         *otherwise == 0.0;
}

/// One 8-bit quantization: the f32 tensor it reads, its scale, its zero point
/// (in the codes' own encoding), and whether it writes `ui8` codes. The clamp
/// is always the encoding's full range, so its floor -- the smallest code --
/// is 0 for `ui8` and -128 for signed codes.
struct Quant {
  Value input;
  double scale = 0.0;
  int64_t zeroPoint = 0;
  bool isUnsigned = true;

  int64_t quantMin() const { return isUnsigned ? 0 : -128; }
};

/// `iree_linalg_ext.quantize_affine` from f32 to 8-bit codes, per tensor,
/// clamped to the encoding's full range -- [0, 255] for `ui8`, [-128, 127]
/// for signed: the form the IREE 3.14 importer gives QuantizeLinear. Its
/// rounding is half to even, as the generic form's `roundeven` is. A narrower
/// clamp (a 7-bit `reduce_range`, or symmetric [-127, 127]) is declined.
static std::optional<Quant>
matchAffineQuant(IREE::LinalgExt::QuantizeAffineOp op) {
  bool isUnsigned = op.getStorageUnsigned();
  int64_t low = isUnsigned ? 0 : -128;
  if (!isPerTensorIdentity(op) || op.getQuantMin() != low ||
      op.getQuantMax() != low + 255 ||
      !op.getInputType().getElementType().isF32() ||
      !op.getOutputType().getElementType().isInteger(8) ||
      !op.getScaleElementType().isF32() ||
      !isa<RankedTensorType>(op->getResult(0).getType())) {
    return std::nullopt;
  }
  std::optional<double> scale = constantFloat(op.getScale());
  std::optional<int64_t> zeroPoint =
      affineZeroPoint(op.getZeroPoint(), op.getZpUnsigned(), isUnsigned);
  if (!scale || !zeroPoint) {
    return std::nullopt;
  }
  return Quant{op.getInput(), *scale, *zeroPoint, isUnsigned};
}

/// `divf so; roundeven; addf zo; maximumf 0; minimumf 255; fptoui` -- the
/// importer's `ui8` QuantizeLinear before IREE 3.14 -- or its
/// `quantize_affine` spelling since.
static std::optional<Quant> matchQuant(Operation *root) {
  if (auto affine = dyn_cast<IREE::LinalgExt::QuantizeAffineOp>(root)) {
    return matchAffineQuant(affine);
  }
  auto op = dyn_cast<linalg::GenericOp>(root);
  if (!op || !isIdentityElementwise(op)) {
    return std::nullopt;
  }
  auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!resultType || !resultType.getElementType().isInteger(8)) {
    return std::nullopt;
  }
  auto ops = matchBody(op, {"arith.divf", "math.roundeven", "arith.addf",
                            "arith.maximumf", "arith.minimumf",
                            "arith.fptoui"});
  if (ops.empty() || inputIndex(op, ops[0]->getOperand(0)) != 0u) {
    return std::nullopt;
  }
  for (size_t i = 1; i < ops.size(); ++i) {
    if (ops[i]->getOperand(0) != ops[i - 1]->getResult(0)) {
      return std::nullopt;
    }
  }
  std::optional<double> divisor = constantFloat(op, ops[0]->getOperand(1));
  std::optional<double> zeroPoint = constantFloat(op, ops[2]->getOperand(1));
  std::optional<double> low = constantFloat(op, ops[3]->getOperand(1));
  std::optional<double> high = constantFloat(op, ops[4]->getOperand(1));
  if (!divisor || !zeroPoint || !low || !high || *low != 0.0 ||
      *high != 255.0 || *zeroPoint != std::floor(*zeroPoint) ||
      *zeroPoint < 0.0 || *zeroPoint > 255.0) {
    return std::nullopt;
  }
  return Quant{op.getDpsInputs()[0], *divisor,
               static_cast<int64_t>(*zeroPoint), /*isUnsigned=*/true};
}

static Value emitShift(PatternRewriter &rewriter, Location loc, Value source) {
  auto type = cast<RankedTensorType>(source.getType());
  // Sized with values, so a symbolic extent works (and a static one is the
  // same empty as before).
  Value empty = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, source),
      type.getElementType());
  Value shift = arith::ConstantOp::create(
      rewriter, loc, rewriter.getIntegerAttr(type.getElementType(),
                                             kEncodingShift));
  SmallVector<AffineMap> maps(2,
                              rewriter.getMultiDimIdentityMap(type.getRank()));
  SmallVector<utils::IteratorType> iterators(type.getRank(),
                                             utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             rewriter, loc, TypeRange{type}, ValueRange{source},
             ValueRange{empty}, maps, iterators,
             [&](OpBuilder &b, Location nested, ValueRange args) {
               Value shifted =
                   arith::AddIOp::create(b, nested, args[0], shift);
               linalg::YieldOp::create(b, nested, shifted);
             })
      .getResult(0);
}

/// `source` in the signed encoding: shifted by -128 when its codes are `ui8`,
/// as it is otherwise. Also the inverse direction, since `addi -128` is its
/// own inverse on 8 bits.
static Value toSigned(PatternRewriter &rewriter, Location loc, Value source,
                      bool isUnsigned) {
  return isUnsigned ? emitShift(rewriter, loc, source) : source;
}

/// A zero point moved into the signed encoding along with its codes.
static int64_t signedZeroPoint(int64_t zeroPoint, bool isUnsigned) {
  return isUnsigned ? zeroPoint + kEncodingShift : zeroPoint;
}

static Value emitTranspose(PatternRewriter &rewriter, Location loc,
                           Value source, ArrayRef<int64_t> permutation) {
  auto type = cast<RankedTensorType>(source.getType());
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, source);
  SmallVector<OpFoldResult> shape;
  for (int64_t dim : permutation) {
    shape.push_back(sizes[dim]);
  }
  Value empty =
      tensor::EmptyOp::create(rewriter, loc, shape, type.getElementType());
  return linalg::TransposeOp::create(rewriter, loc, source, empty, permutation)
      .getResult()[0];
}

/// Anchored on any op because the QuantizeLinear at the root is a
/// `linalg.generic` or an `iree_linalg_ext.quantize_affine`.
struct FuseInt8ResidualAdd : public RewritePattern {
  explicit FuseInt8ResidualAdd(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Quant> output = matchQuant(quant);
    if (!output) {
      return failure();
    }
    double outputScale = output->scale;
    int64_t outputZeroPoint = output->zeroPoint;
    // The ReLU, explicit or folded into the quantization's clamp (see the
    // file comment): with `zo == quant_min` every negative sum quantizes to
    // the code of 0 already.
    Value sumValue = output->input;
    auto relu = sumValue.getDefiningOp<linalg::GenericOp>();
    if (relu && rocket_shape::hasOneDataUse(relu->getResult(0)) && isRelu(relu)) {
      sumValue = relu.getDpsInputs()[0];
    } else if (outputZeroPoint != output->quantMin()) {
      return failure();
    }
    auto add = asIdentityElementwiseAdd(sumValue.getDefiningOp());
    if (!add || !rocket_shape::hasOneDataUse(add->getResult(0))) {
      return failure();
    }
    if (std::optional<std::string> section = rocketFloatNumerics(add)) {
      return rewriter.notifyMatchFailure(quant, *section);
    }
    std::optional<Dequant> a = matchDequant(add.getDpsInputs()[0]);
    std::optional<Dequant> b = matchDequant(add.getDpsInputs()[1]);
    if (!a || !b) {
      return failure();
    }
    // NCHW in, as every residual from the importer is; the transposes below
    // assume it.
    // Height and width may be symbolic (agent-docs/runtime-shapes-design.md,
    // Phase 3); the batch and channels may not.
    auto type = cast<RankedTensorType>(quant->getResult(0).getType());
    if (type.getRank() != 4 || type.isDynamicDim(0) || type.isDynamicDim(1) ||
        type.getDimSize(0) != 1 || a->source.getType() != type ||
        b->source.getType() != type) {
      return failure();
    }
    for (double scale : {a->scale, b->scale, outputScale}) {
      if (!(scale > 0.0) || !std::isfinite(scale)) {
        return failure();
      }
    }

    Location loc = quant->getLoc();
    const int64_t toNhwc[] = {0, 2, 3, 1};
    const int64_t toNchw[] = {0, 3, 1, 2};
    Value aNhwc = emitTranspose(
        rewriter, loc, toSigned(rewriter, loc, a->source, a->isUnsigned),
        toNhwc);
    Value bNhwc = emitTranspose(
        rewriter, loc, toSigned(rewriter, loc, b->source, b->isUnsigned),
        toNhwc);
    auto nhwcType = cast<RankedTensorType>(aNhwc.getType());

    auto f32 = [&](double value) -> Value {
      return arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getF32FloatAttr(value));
    };
    auto i32 = [&](int64_t value) -> Value {
      return arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getI32IntegerAttr(value));
    };
    SmallVector<Value> inputs = {
        aNhwc,
        bNhwc,
        f32(a->scale),
        i32(signedZeroPoint(a->zeroPoint, a->isUnsigned)),
        f32(b->scale),
        i32(signedZeroPoint(b->zeroPoint, b->isUnsigned)),
        f32(outputScale),
        i32(signedZeroPoint(outputZeroPoint, output->isUnsigned)),
        f32(0.0),
        f32(-128.0),
        f32(127.0),
    };
    AffineMap identity = rewriter.getMultiDimIdentityMap(4);
    AffineMap scalar = AffineMap::get(4, 0, rewriter.getContext());
    SmallVector<AffineMap> maps = {identity, identity};
    maps.append(9, scalar);
    maps.push_back(identity);
    SmallVector<utils::IteratorType> iterators(4,
                                               utils::IteratorType::parallel);
    Value init = tensor::EmptyOp::create(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, aNhwc),
        nhwcType.getElementType());
    Value fused =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{nhwcType}, inputs, ValueRange{init}, maps,
            iterators,
            [&](OpBuilder &bld, Location nested, ValueRange args) {
              Type i32Type = bld.getI32Type();
              Type f32Type = bld.getF32Type();
              auto dequant = [&](Value x, Value zero, Value scale) {
                Value wide = arith::ExtSIOp::create(bld, nested, i32Type, x);
                Value centred = arith::SubIOp::create(bld, nested, wide, zero);
                Value real =
                    arith::SIToFPOp::create(bld, nested, f32Type, centred);
                return arith::MulFOp::create(bld, nested, real, scale)
                    .getResult();
              };
              Value fa = dequant(args[0], args[3], args[2]);
              Value fb = dequant(args[1], args[5], args[4]);
              Value sum = arith::AddFOp::create(bld, nested, fa, fb);
              Value positive = arith::CmpFOp::create(
                  bld, nested, arith::CmpFPredicate::UGT, sum, args[8]);
              Value relu =
                  arith::SelectOp::create(bld, nested, positive, sum, args[8]);
              Value scaled = arith::DivFOp::create(bld, nested, relu, args[6]);
              Value rounded = math::RoundEvenOp::create(bld, nested, scaled);
              Value zero =
                  arith::SIToFPOp::create(bld, nested, f32Type, args[7]);
              Value offset = arith::AddFOp::create(bld, nested, rounded, zero);
              Value low = arith::MaximumFOp::create(bld, nested, offset, args[9]);
              Value clamped =
                  arith::MinimumFOp::create(bld, nested, low, args[10]);
              Value narrowed = arith::FPToSIOp::create(
                  bld, nested, bld.getI8Type(), clamped);
              linalg::YieldOp::create(bld, nested, narrowed);
            })
            .getResult(0);
    Value back =
        toSigned(rewriter, loc, emitTranspose(rewriter, loc, fused, toNchw),
                 output->isUnsigned);
    rewriter.replaceOp(quant, back);
    return success();
  }
};


/// The max pool: `Q(pooling_nchw_max(pad(DQ(x), -inf)))` where the
/// DequantizeLinear and QuantizeLinear share one scale and zero point
/// (tools/quantize_onnx_int8.py makes them), rewritten as an int8 max pool on
/// the codes themselves:
///
///   %p = pooling_nhwc_max(pad(transpose(addi(%x, -128)), -128), fill -128)
///   %q' = addi(transpose(%p) to NCHW, -128)
///
/// Exact, with no rounding anywhere: max commutes with a monotone
/// dequantization, and with equal parameters `Q(DQ(c)) == c` for every code
/// (the f32 round trip lands within an ulp of `c` and `roundeven` takes it
/// back). The `-inf` padding never wins because every window holds at least
/// one real element (the pad is narrower than the kernel), so padding with
/// the smallest code, -128 in the signed encoding, is the same result. And
/// signed max over `u8 - 128` orders exactly like unsigned max over `u8`.
///
/// Signed codes (ORT's default QDQ, S8S8) are already in that encoding: they
/// get no shifts, and -128 is still the smallest code.
struct FuseInt8MaxPool : public RewritePattern {
  explicit FuseInt8MaxPool(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Quant> output = matchQuant(quant);
    if (!output) {
      return failure();
    }
    double outputScale = output->scale;
    int64_t outputZeroPoint = output->zeroPoint;
    auto pool = output->input.getDefiningOp<linalg::PoolingNchwMaxOp>();
    if (!pool || !rocket_shape::hasOneDataUse(pool->getResult(0))) {
      return failure();
    }
    if (std::optional<std::string> section = rocketFloatNumerics(pool)) {
      return rewriter.notifyMatchFailure(quant, *section);
    }
    // The init has to be -inf: anything else is a different reduction.
    auto initFill = pool.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
    APFloat initValue(0.0f);
    if (!initFill ||
        !matchPattern(initFill.getInputs()[0], m_ConstantFloat(&initValue)) ||
        !initValue.isInfinity() || !initValue.isNegative()) {
      return failure();
    }
    auto pad = pool.getDpsInputs()[0].getDefiningOp<tensor::PadOp>();
    if (!pad || !rocket_shape::hasOneDataUse(pad.getResult()) ||
        !pad.getLow().empty() || !pad.getHigh().empty()) {
      return failure();
    }
    Value fill = pad.getConstantPaddingValue();
    APFloat padValue(0.0f);
    if (!fill || !matchPattern(fill, m_ConstantFloat(&padValue)) ||
        !padValue.isInfinity() || !padValue.isNegative()) {
      return failure();
    }
    std::optional<Dequant> dequant = matchDequant(pad.getSource());
    if (!dequant || dequant->scale != outputScale ||
        dequant->zeroPoint != outputZeroPoint ||
        dequant->isUnsigned != output->isUnsigned) {
      return failure();
    }
    auto sourceType = cast<RankedTensorType>(dequant->source.getType());
    auto resultType = cast<RankedTensorType>(quant->getResult(0).getType());
    // Height and width may be symbolic; batch and channels may not.
    if (sourceType.getRank() != 4 || sourceType.isDynamicDim(0) ||
        sourceType.isDynamicDim(1) || sourceType.getDimSize(0) != 1 ||
        resultType.getRank() != 4 || resultType.isDynamicDim(1)) {
      return failure();
    }
    ArrayRef<int64_t> low = pad.getStaticLow();
    ArrayRef<int64_t> high = pad.getStaticHigh();
    if (low[0] != 0 || low[1] != 0 || high[0] != 0 || high[1] != 0) {
      return failure();
    }
    auto windowType = cast<RankedTensorType>(pool.getDpsInputs()[1].getType());
    if (windowType.getRank() != 2 || !windowType.hasStaticShape()) {
      return failure();
    }
    // Every window must hold a real element, or a -inf window would come out
    // as the smallest code rather than -inf (and then saturate).
    for (int64_t axis = 0; axis < 2; ++axis) {
      int64_t kernel = windowType.getDimSize(axis);
      if (low[2 + axis] >= kernel || high[2 + axis] >= kernel) {
        return failure();
      }
    }

    Location loc = quant->getLoc();
    const int64_t toNhwc[] = {0, 2, 3, 1};
    const int64_t toNchw[] = {0, 3, 1, 2};
    Value nhwc = emitTranspose(
        rewriter, loc,
        toSigned(rewriter, loc, dequant->source, dequant->isUnsigned), toNhwc);
    Type i8 = rewriter.getI8Type();
    Value smallest = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(i8, -128));
    SmallVector<OpFoldResult> padLow = {
        rewriter.getIndexAttr(0), rewriter.getIndexAttr(low[2]),
        rewriter.getIndexAttr(low[3]), rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> padHigh = {
        rewriter.getIndexAttr(0), rewriter.getIndexAttr(high[2]),
        rewriter.getIndexAttr(high[3]), rewriter.getIndexAttr(0)};
    auto nhwcType = cast<RankedTensorType>(nhwc.getType());
    auto grown = [&](int64_t dim, int64_t by) {
      int64_t size = nhwcType.getDimSize(dim);
      return ShapedType::isDynamic(size) ? ShapedType::kDynamic : size + by;
    };
    auto paddedType = RankedTensorType::get(
        {1, grown(1, low[2] + high[2]), grown(2, low[3] + high[3]),
         nhwcType.getDimSize(3)},
        i8);
    Value padded = tensor::PadOp::create(rewriter, loc, paddedType, nhwc,
                                         padLow, padHigh, smallest)
                       .getResult();
    // The NCHW init's sizes, permuted to NHWC.
    SmallVector<OpFoldResult> initSizes =
        tensor::getMixedSizes(rewriter, loc, pool.getDpsInits()[0]);
    SmallVector<OpFoldResult> outShape = {initSizes[0], initSizes[2], initSizes[3],
                                          initSizes[1]};
    Value outEmpty = tensor::EmptyOp::create(rewriter, loc, outShape, i8);
    Value outInit =
        linalg::FillOp::create(rewriter, loc, smallest, outEmpty).getResult(0);
    Value window = tensor::EmptyOp::create(rewriter, loc,
                                           windowType.getShape(), i8);
    Value pooled =
        linalg::PoolingNhwcMaxOp::create(
            rewriter, loc, TypeRange{outInit.getType()},
            ValueRange{padded, window}, ValueRange{outInit},
            pool.getStridesAttr(), pool.getDilationsAttr())
            .getResult(0);
    Value back =
        toSigned(rewriter, loc, emitTranspose(rewriter, loc, pooled, toNchw),
                 output->isUnsigned);
    rewriter.replaceOp(quant, back);
    return success();
  }
};

/// A global average pool between a DequantizeLinear and a QuantizeLinear,
/// `Q(pooling_nchw_sum(DQ(x)) / k)` over the whole `H x W` image -- ONNX
/// `GlobalAveragePool`, the step before every ResNet and MobileNet
/// classifier -- rewritten to integer arithmetic on the codes:
///
///   %sum = generic(reduce over h, w)(extsi(%x)) : [N, C] i32
///   %q'  = generic(%sum)(clamp(roundeven(sitofp(%sum - k * zx) * r) + zy))
///
/// with `r = sx / (k * sy)`, rounded once to f32. That is ORT's
/// `round((mean(x) - zx) * sx / sy) + zy` in exact integer sums, where the
/// float graph sums dequantized values in f32; the two can differ by a code
/// only next to a rounding tie.
///
/// This leaves the pool on the CPU deliberately. A 7x7x2048 average is
/// 100K additions, a few tens of microseconds on one core, against a flat
/// per-dispatch NPU cost several times that (agent-docs/
/// offload-cost-is-flat-per-dispatch); what it removes is the float form's
/// glue -- a CPU i8 -> f16 conversion of the whole cube before an fp16 NPU
/// pool, and a CPU f16 -> i8 quantization after it -- so the integer sum
/// reads the codes once and fuses with its quantization into one dispatch.
///
/// Only a global pool (an `H x W` window over an unpadded image, so one
/// output pixel) with a batch of 1: no window arithmetic to rebuild.
///
/// With symbolic height and width (agent-docs/runtime-shapes-design.md,
/// Phase 3) the window size is not a constant: torch divides by
/// `sitofp(H * W)` computed from the pool input's own dims, and that product
/// is what this matches. `k * zx` and `r` are then computed per call, inside
/// the requantization generic, with the static form's operations in the
/// static form's order -- `sx / (k * sy)` in f64, rounded once to f32 -- so
/// the codes are bit-identical to the static module's at the same extent.
/// The window is not checked against the image: a 1x1 output at unit
/// stride and dilation is only possible when it covers it.
struct FuseInt8GlobalAvgPool : public RewritePattern {
  explicit FuseInt8GlobalAvgPool(MLIRContext *context)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation *quant,
                                PatternRewriter &rewriter) const override {
    std::optional<Quant> output = matchQuant(quant);
    if (!output) {
      return failure();
    }
    // The divide by the window size: an elementwise divide by a scalar
    // constant, as `linalg-specialize-generic-ops` leaves it.
    auto divide = output->input.getDefiningOp<linalg::ElementwiseOp>();
    if (!divide || divide.getKind() != linalg::ElementwiseKind::div ||
        divide.getNumDpsInputs() != 2 || !output->input.hasOneUse()) {
      return failure();
    }
    std::optional<double> divisor;
    {
      APFloat value(0.0f);
      if (matchPattern(divide.getDpsInputs()[1], m_ConstantFloat(&value))) {
        divisor = value.convertToDouble();
      }
    }
    auto pool =
        divide.getDpsInputs()[0].getDefiningOp<linalg::PoolingNchwSumOp>();
    if (!pool || !pool->hasOneUse()) {
      return failure();
    }
    if (std::optional<std::string> section = rocketFloatNumerics(pool)) {
      return rewriter.notifyMatchFailure(quant, *section);
    }
    if (!divisor) {
      return rewriteSymbolic(quant, *output, divide, pool, rewriter);
    }
    auto initFill = pool.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
    APFloat initValue(1.0f);
    if (!initFill ||
        !matchPattern(initFill.getInputs()[0], m_ConstantFloat(&initValue)) ||
        !initValue.isZero()) {
      return failure();
    }
    std::optional<Dequant> dequant = matchDequant(pool.getDpsInputs()[0]);
    if (!dequant) {
      return failure();
    }
    auto sourceType = cast<RankedTensorType>(dequant->source.getType());
    auto windowType = cast<RankedTensorType>(pool.getDpsInputs()[1].getType());
    auto resultType =
        dyn_cast<RankedTensorType>(quant->getResult(0).getType());
    if (sourceType.getRank() != 4 || !sourceType.hasStaticShape() ||
        sourceType.getDimSize(0) != 1 || !resultType ||
        resultType.getShape() !=
            ArrayRef<int64_t>{1, sourceType.getDimSize(1), 1, 1} ||
        windowType.getRank() != 2 || !windowType.hasStaticShape() ||
        windowType.getDimSize(0) != sourceType.getDimSize(2) ||
        windowType.getDimSize(1) != sourceType.getDimSize(3)) {
      return failure();
    }
    int64_t count = sourceType.getDimSize(2) * sourceType.getDimSize(3);
    // The float graph divides by the window size; anything else is not an
    // average.
    if (*divisor != static_cast<double>(count)) {
      return failure();
    }
    double ratio = dequant->scale / (static_cast<double>(count) * output->scale);
    if (!std::isfinite(ratio) || !(ratio > 0.0) ||
        !std::isfinite(static_cast<float>(ratio))) {
      return failure();
    }

    Location loc = quant->getLoc();
    Type i8 = rewriter.getI8Type();
    Type i32 = rewriter.getI32Type();
    Type f32 = rewriter.getF32Type();
    MLIRContext *context = rewriter.getContext();
    int64_t channels = sourceType.getDimSize(1);
    // The codes usually arrive as the NCHW transpose of an NHWC producer's
    // output (every Rocket dispatch writes NHWC). The sum reads through it
    // rather than keeping a CPU transpose of the whole cube alive.
    Value source = dequant->source;
    AffineMap image = AffineMap::getMultiDimIdentityMap(4, context);
    if (auto transpose = source.getDefiningOp<linalg::TransposeOp>()) {
      if (transpose.getPermutation() == ArrayRef<int64_t>{0, 3, 1, 2}) {
        source = transpose.getInput();
        image = AffineMap::get(
            4, 0,
            {getAffineDimExpr(0, context), getAffineDimExpr(2, context),
             getAffineDimExpr(3, context), getAffineDimExpr(1, context)},
            context);
      }
    }
    Value codes = toSigned(rewriter, loc, source, dequant->isUnsigned);
    int64_t inputZeroPoint =
        signedZeroPoint(dequant->zeroPoint, dequant->isUnsigned);
    int64_t outputZeroPoint =
        signedZeroPoint(output->zeroPoint, output->isUnsigned);

    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
    Value sumEmpty = tensor::EmptyOp::create(rewriter, loc, {1, channels}, i32);
    Value sumInit =
        linalg::FillOp::create(rewriter, loc, zero, sumEmpty).getResult(0);
    AffineMap channel = AffineMap::get(
        4, 0, {getAffineDimExpr(0, context), getAffineDimExpr(1, context)},
        context);
    Value sum =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{sumInit.getType()}, ValueRange{codes},
            ValueRange{sumInit}, SmallVector<AffineMap>{image, channel},
            SmallVector<utils::IteratorType>{
                utils::IteratorType::parallel, utils::IteratorType::parallel,
                utils::IteratorType::reduction,
                utils::IteratorType::reduction},
            [&](OpBuilder &b, Location nested, ValueRange args) {
              Value wide = arith::ExtSIOp::create(b, nested, i32, args[0]);
              Value total = arith::AddIOp::create(b, nested, wide, args[1]);
              linalg::YieldOp::create(b, nested, total);
            })
            .getResult(0);

    Value outEmpty = tensor::EmptyOp::create(rewriter, loc, {1, channels}, i8);
    AffineMap identity2 = AffineMap::getMultiDimIdentityMap(2, context);
    Value requantized =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{outEmpty.getType()}, ValueRange{sum},
            ValueRange{outEmpty}, SmallVector<AffineMap>{identity2, identity2},
            SmallVector<utils::IteratorType>(2, utils::IteratorType::parallel),
            [&](OpBuilder &b, Location nested, ValueRange args) {
              Value offset = arith::ConstantOp::create(
                  b, nested, b.getI32IntegerAttr(count * inputZeroPoint));
              Value centred = arith::SubIOp::create(b, nested, args[0], offset);
              Value real = arith::SIToFPOp::create(b, nested, f32, centred);
              Value scale = arith::ConstantOp::create(
                  b, nested, b.getF32FloatAttr(static_cast<float>(ratio)));
              Value scaled = arith::MulFOp::create(b, nested, real, scale);
              Value rounded = math::RoundEvenOp::create(b, nested, scaled);
              Value zp = arith::ConstantOp::create(
                  b, nested, b.getF32FloatAttr(static_cast<float>(outputZeroPoint)));
              Value shifted = arith::AddFOp::create(b, nested, rounded, zp);
              Value low = arith::ConstantOp::create(b, nested, b.getF32FloatAttr(-128.0f));
              Value high = arith::ConstantOp::create(b, nested, b.getF32FloatAttr(127.0f));
              Value clamped = arith::MinimumFOp::create(
                  b, nested, arith::MaximumFOp::create(b, nested, shifted, low),
                  high);
              Value narrowed = arith::FPToSIOp::create(b, nested, i8, clamped);
              linalg::YieldOp::create(b, nested, narrowed);
            })
            .getResult(0);
    Value expanded = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get({1, channels, 1, 1}, i8),
        requantized, SmallVector<ReassociationIndices>{{0}, {1, 2, 3}});
    Value back = toSigned(rewriter, loc, expanded, output->isUnsigned);
    if (back.getType() != quant->getResult(0).getType()) {
      return failure();
    }
    rewriter.replaceOp(quant, back);
    return success();
  }

private:
  /// Whether `factor` (an i64 or an index) is provably dim `dim` of
  /// `shaped`. Torch spells an extent in i64 and casts it to index for the
  /// tensor it sizes, so a cast in either direction is looked through.
  static bool isExtentOf(Value factor, Value shaped, int64_t dim) {
    // A tensor.empty's dynamic size operand is its extent.
    if (auto empty = shaped.getDefiningOp<tensor::EmptyOp>()) {
      auto type = cast<RankedTensorType>(empty.getType());
      if (type.isDynamicDim(dim)) {
        Value size = empty.getDynamicSize(static_cast<unsigned>(dim));
        if (size == factor) {
          return true;
        }
        if (auto cast = size.getDefiningOp<arith::IndexCastOp>();
            cast && cast.getIn() == factor) {
          return true;
        }
      }
    }
    Value extent = factor;
    if (auto cast = extent.getDefiningOp<arith::IndexCastOp>()) {
      extent = cast.getIn();
    }
    if (!extent.getType().isIndex()) {
      return false;
    }
    if (auto dimOp = extent.getDefiningOp<tensor::DimOp>()) {
      if (dimOp.getSource() == shaped && dimOp.getConstantIndex() == dim) {
        return true;
      }
    }
    FailureOr<bool> equal = ValueBoundsConstraintSet::areEqual(
        ValueBoundsConstraintSet::Variable(extent),
        ValueBoundsConstraintSet::Variable(shaped, dim));
    return succeeded(equal) && *equal;
  }

  /// The symbolic form; see the struct comment.
  LogicalResult rewriteSymbolic(Operation *quant, const Quant &output,
                                linalg::ElementwiseOp divide,
                                linalg::PoolingNchwSumOp pool,
                                PatternRewriter &rewriter) const {
    // The divisor: sitofp(a * b), a and b the pool input's H and W.
    auto toFloat = divide.getDpsInputs()[1].getDefiningOp<arith::SIToFPOp>();
    auto product = toFloat ? toFloat.getIn().getDefiningOp<arith::MulIOp>()
                           : arith::MulIOp();
    if (!product || !product.getType().isInteger(64)) {
      return failure();
    }
    // An average divides the sum by the window's size, so the factors must
    // be the window's extents -- or, equivalently here, the image's, which
    // a 1x1 output at unit stride makes the same thing. The window is
    // checked first: it is a `tensor.empty` of exactly these extents,
    // where the image comes out of a dequantization the bound analysis has
    // no model for.
    Value poolInput = pool.getDpsInputs()[0];
    Value window = pool.getDpsInputs()[1];
    Value lhs = product.getLhs(), rhs = product.getRhs();
    auto factorsAre = [&](Value shaped, int64_t first, int64_t second) {
      return (isExtentOf(lhs, shaped, first) && isExtentOf(rhs, shaped, second)) ||
             (isExtentOf(lhs, shaped, second) && isExtentOf(rhs, shaped, first));
    };
    if (!factorsAre(window, 0, 1) && !factorsAre(poolInput, 2, 3)) {
      return failure();
    }
    SmallVector<int64_t> strides(pool.getStrides().getValues<int64_t>());
    SmallVector<int64_t> dilations(pool.getDilations().getValues<int64_t>());
    if (strides != SmallVector<int64_t>{1, 1} ||
        dilations != SmallVector<int64_t>{1, 1}) {
      return failure();
    }
    auto initFill = pool.getDpsInits()[0].getDefiningOp<linalg::FillOp>();
    APFloat initValue(1.0f);
    if (!initFill ||
        !matchPattern(initFill.getInputs()[0], m_ConstantFloat(&initValue)) ||
        !initValue.isZero()) {
      return failure();
    }
    std::optional<Dequant> dequant = matchDequant(poolInput);
    if (!dequant) {
      return failure();
    }
    auto sourceType = cast<RankedTensorType>(dequant->source.getType());
    auto resultType = dyn_cast<RankedTensorType>(quant->getResult(0).getType());
    if (sourceType.getRank() != 4 || sourceType.isDynamicDim(0) ||
        sourceType.isDynamicDim(1) || sourceType.getDimSize(0) != 1 ||
        !resultType ||
        resultType.getShape() != ArrayRef<int64_t>{1, sourceType.getDimSize(1), 1, 1}) {
      return failure();
    }
    if (!(dequant->scale > 0.0) || !(output.scale > 0.0) ||
        !std::isfinite(dequant->scale) || !std::isfinite(output.scale)) {
      return failure();
    }

    Location loc = quant->getLoc();
    Type i8 = rewriter.getI8Type();
    Type i32 = rewriter.getI32Type();
    Type f32 = rewriter.getF32Type();
    Type f64 = rewriter.getF64Type();
    MLIRContext *context = rewriter.getContext();
    int64_t channels = sourceType.getDimSize(1);
    Value source = dequant->source;
    AffineMap image = AffineMap::getMultiDimIdentityMap(4, context);
    if (auto transpose = source.getDefiningOp<linalg::TransposeOp>()) {
      if (transpose.getPermutation() == ArrayRef<int64_t>{0, 3, 1, 2}) {
        source = transpose.getInput();
        image = AffineMap::get(
            4, 0,
            {getAffineDimExpr(0, context), getAffineDimExpr(2, context),
             getAffineDimExpr(3, context), getAffineDimExpr(1, context)},
            context);
      }
    }
    Value codes = toSigned(rewriter, loc, source, dequant->isUnsigned);
    int64_t inputZeroPoint = signedZeroPoint(dequant->zeroPoint, dequant->isUnsigned);
    int64_t outputZeroPoint = signedZeroPoint(output.zeroPoint, output.isUnsigned);

    Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
    Value sumEmpty = tensor::EmptyOp::create(rewriter, loc, {1, channels}, i32);
    Value sumInit = linalg::FillOp::create(rewriter, loc, zero, sumEmpty).getResult(0);
    AffineMap channel = AffineMap::get(
        4, 0, {getAffineDimExpr(0, context), getAffineDimExpr(1, context)}, context);
    Value sum =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{sumInit.getType()}, ValueRange{codes},
            ValueRange{sumInit}, SmallVector<AffineMap>{image, channel},
            SmallVector<utils::IteratorType>{
                utils::IteratorType::parallel, utils::IteratorType::parallel,
                utils::IteratorType::reduction, utils::IteratorType::reduction},
            [&](OpBuilder &b, Location nested, ValueRange args) {
              Value wide = arith::ExtSIOp::create(b, nested, i32, args[0]);
              Value total = arith::AddIOp::create(b, nested, wide, args[1]);
              linalg::YieldOp::create(b, nested, total);
            })
            .getResult(0);

    // The window size, as the float graph computes it, passed into the
    // requantization as a scalar operand.
    Value count = product.getResult();
    Value outEmpty = tensor::EmptyOp::create(rewriter, loc, {1, channels}, i8);
    AffineMap identity2 = AffineMap::getMultiDimIdentityMap(2, context);
    AffineMap scalar2 = AffineMap::get(2, 0, {}, context);
    double inputScale = dequant->scale;
    double outputScale = output.scale;
    Value requantized =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{outEmpty.getType()}, ValueRange{sum, count},
            ValueRange{outEmpty}, SmallVector<AffineMap>{identity2, scalar2, identity2},
            SmallVector<utils::IteratorType>(2, utils::IteratorType::parallel),
            [&](OpBuilder &b, Location nested, ValueRange args) {
              // k * zx, in i32 as the static form's constant is.
              Value k32 = arith::TruncIOp::create(b, nested, i32, args[1]);
              Value zx = arith::ConstantOp::create(
                  b, nested, b.getI32IntegerAttr(inputZeroPoint));
              Value offset = arith::MulIOp::create(b, nested, k32, zx);
              Value centred = arith::SubIOp::create(b, nested, args[0], offset);
              Value real = arith::SIToFPOp::create(b, nested, f32, centred);
              // r = sx / (k * sy) in f64, then f32: the static form's ratio.
              Value kd = arith::SIToFPOp::create(b, nested, f64, args[1]);
              Value sy = arith::ConstantOp::create(b, nested, b.getF64FloatAttr(outputScale));
              Value sx = arith::ConstantOp::create(b, nested, b.getF64FloatAttr(inputScale));
              Value denominator = arith::MulFOp::create(b, nested, kd, sy);
              Value ratio = arith::DivFOp::create(b, nested, sx, denominator);
              Value scale = arith::TruncFOp::create(b, nested, f32, ratio);
              Value scaled = arith::MulFOp::create(b, nested, real, scale);
              Value rounded = math::RoundEvenOp::create(b, nested, scaled);
              Value zp = arith::ConstantOp::create(
                  b, nested, b.getF32FloatAttr(static_cast<float>(outputZeroPoint)));
              Value shifted = arith::AddFOp::create(b, nested, rounded, zp);
              Value low = arith::ConstantOp::create(b, nested, b.getF32FloatAttr(-128.0f));
              Value high = arith::ConstantOp::create(b, nested, b.getF32FloatAttr(127.0f));
              Value clamped = arith::MinimumFOp::create(
                  b, nested, arith::MaximumFOp::create(b, nested, shifted, low), high);
              Value narrowed = arith::FPToSIOp::create(b, nested, i8, clamped);
              linalg::YieldOp::create(b, nested, narrowed);
            })
            .getResult(0);
    Value expanded = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get({1, channels, 1, 1}, i8), requantized,
        SmallVector<ReassociationIndices>{{0}, {1, 2, 3}});
    Value back = toSigned(rewriter, loc, expanded, output.isUnsigned);
    if (back.getType() != quant->getResult(0).getType()) {
      return failure();
    }
    rewriter.replaceOp(quant, back);
    return success();
  }
};

struct RocketFuseInt8ResidualAddPass
    : public PassWrapper<RocketFuseInt8ResidualAddPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketFuseInt8ResidualAddPass)

  StringRef getArgument() const final {
    return "rocket-fuse-int8-residual-add";
  }
  StringRef getDescription() const final {
    return "Rewrites a quantized residual tail Q(relu(DQ(a) + DQ(b))) on int8 "
           "operands -- the ReLU explicit or folded into Q's zero point -- "
           "into the canonical signed NHWC form the Rocket int8 element-wise "
           "add matcher claims.";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    math::MathDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<FuseInt8ResidualAdd>(context);
    // Retire the shape queries the pattern skips (RocketShapeQueries.h).
    rocket_shape::populateShapeQueryResolutionPatterns(patterns);
    // No folding: the driver's constant folder would hoist the canonical
    // generic's scalars and fold the transposes before the matcher sees
    // them. The rewrite itself is all this pass is for.
    GreedyRewriteConfig config;
    config.enableFolding(false);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketFuseInt8ResidualAddPass> reg;

struct RocketFuseInt8MaxPoolPass
    : public PassWrapper<RocketFuseInt8MaxPoolPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketFuseInt8MaxPoolPass)

  StringRef getArgument() const final { return "rocket-fuse-int8-max-pool"; }
  StringRef getDescription() const final {
    return "Rewrites Q(max_pool(pad(DQ(x), -inf))) with shared quantization "
           "into an int8 NHWC max pool on the codes, which the Rocket int8 "
           "max-pool matcher claims.";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<FuseInt8MaxPool>(context);
    // Retire the shape queries the pattern skips (RocketShapeQueries.h).
    rocket_shape::populateShapeQueryResolutionPatterns(patterns);
    GreedyRewriteConfig config;
    config.enableFolding(false);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketFuseInt8MaxPoolPass> maxPoolReg;

struct RocketFuseInt8GlobalAvgPoolPass
    : public PassWrapper<RocketFuseInt8GlobalAvgPoolPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketFuseInt8GlobalAvgPoolPass)

  StringRef getArgument() const final {
    return "rocket-fuse-int8-global-avg-pool";
  }
  StringRef getDescription() const final {
    return "Rewrites a quantized global average pool, Q(sum_pool(DQ(x)) / k) "
           "over the whole image, into an integer sum of the codes and one "
           "requantization, left on the CPU.";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    math::MathDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<FuseInt8GlobalAvgPool>(context);
    // Retire the shape queries the pattern skips (RocketShapeQueries.h).
    rocket_shape::populateShapeQueryResolutionPatterns(patterns);
    GreedyRewriteConfig config;
    config.enableFolding(false);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};

static PassRegistration<RocketFuseInt8GlobalAvgPoolPass> globalAvgPoolReg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
