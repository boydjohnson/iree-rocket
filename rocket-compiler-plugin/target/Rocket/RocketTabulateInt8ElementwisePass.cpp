// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Replaces an elementwise chain from one i8 tensor to an i8 result -- a QDQ
// model's `Q(gelu(DQ(x) + bias))` -- with a lookup in a table computed at
// compile time.
//
// # Why
//
// In an int8 transformer every activation function sits between a
// dequantization and a quantization: QDQ BERT-base's FFN is
// `Q(gelu(DQ(matmul_out) + bias))`, a CPU dispatch between two NPU
// projections. Per element it widens, subtracts the zero point, scales, adds
// the per-channel bias, divides, evaluates `erf`'s polynomial, multiplies
// twice, divides by the output scale, rounds and clamps: about 20 A76 cycles
// per element, 12.5 ms of BERT's 90 ms (agent-docs/qdq-bert-profile.md). But
// the input is one of 256 codes and the only other thing the result depends
// on is the channel, through the bias. So the whole chain is a function of
// (channel, code), and a `[channels x 256]` table of i8 holds every answer.
// A lookup dispatch measured 0.195 ms against the chain's 1.04 ms on the same
// 128 x 3072 shape.
//
// # What it matches
//
// A root op with an i8 tensor result, and the ops it reads back to a single
// i8 tensor `x`, all of them:
//
//   - elementwise over the root's iteration space: a `linalg` structured op
//     (`linalg.elementwise`, `linalg.generic`, the named elementwise ops) with
//     only parallel loops, one init the body never reads, an identity output
//     map and no `linalg.index`; or `iree_linalg_ext.quantize_affine` /
//     `dequantize_affine`, read through their own decomposition so their
//     arithmetic is exactly what IREE would compile;
//   - fed only by each other, through identity maps, by `x` through an
//     identity map, and by constants (scalars, splats, or dense tensors read
//     through a projected permutation -- a per-channel bias);
//   - read by nothing outside the chain except through the root.
//
// The dimensions the non-splat constants vary along are the table's key: for
// BERT's GELU, the 3072 channels. The table is `[key extents..., 256] x i8`,
// at most `kMaxTableBytes`.
//
// The chain must contain a transcendental `math` op (`erf`, `exp`, `tanh`,
// `log`, ...). Without one the arithmetic is a handful of vector ops per
// element and a gather is not obviously faster, so a plain requantization or
// a ReLU between two quantizations is left alone.
//
// # Exactness
//
// Every table entry is the chain's own scalar code evaluated in `float`:
// each `arith` op is one IEEE single-precision operation rounded to nearest
// even, as it is on the CPU. The one difference is the transcendental:
// `math.erf` is `std::erf` here, while IREE's CPU codegen uses a polynomial
// approximation. Where the two land on different sides of a quantization
// rounding boundary an entry can differ by one code. The inputs are a code
// and a channel, so the table is otherwise exact; no calibration and no
// change to the model's quantization parameters are involved.
//
// # Where it runs
//
// Last in the transform spec, after every Rocket match: an NPU dispatch's
// i8 result is just another `x` to it, and no matcher sees the table. It runs
// in `--no-offload` too, because it is a CPU rewrite, not an offload, and a
// like-for-like baseline should get it.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

using IREE::LinalgExt::DequantizeAffineOp;
using IREE::LinalgExt::QuantizeAffineOp;

/// The largest table this pass will write. BERT-base's FFN is 3072 channels,
/// 768 KiB; this leaves room for a 4096-wide one.
constexpr int64_t kMaxTableBytes = int64_t{1} << 20;

/// The longest chain it will evaluate.
constexpr size_t kMaxChainOps = 64;

//===----------------------------------------------------------------------===//
// The scalar program
//===----------------------------------------------------------------------===//

/// One value of the program: an f32, or an integer held sign-extended from
/// its bit width (`arith`'s signless integers, with signedness decided by
/// the op that reads them).
union Slot {
  float f;
  int64_t i;
};

enum class Code : uint8_t {
  // f32 x f32 -> f32
  AddF,
  SubF,
  MulF,
  DivF,
  MaxNumF,
  MinNumF,
  MaximumF,
  MinimumF,
  PowF,
  CopySign,
  // f32 -> f32
  NegF,
  AbsF,
  Erf,
  Exp,
  Exp2,
  ExpM1,
  Log,
  Log1P,
  Log2,
  Tanh,
  Sqrt,
  Rsqrt,
  RoundEven,
  Round,
  Floor,
  Ceil,
  Trunc,
  Sin,
  Cos,
  Atan,
  // integers, all with a result width
  AddI,
  SubI,
  MulI,
  ExtSI,
  ExtUI,
  TruncI,
  MaxSI,
  MinSI,
  // conversions
  SIToFP,
  UIToFP,
  FPToSI,
  FPToUI,
  // comparisons -> i1, and select
  CmpF,
  CmpI,
  Select,
};

struct Inst {
  Code code;
  uint32_t dst = 0, a = 0, b = 0, c = 0;
  /// Result width for integer results; source width for ExtUI/UIToFP.
  unsigned width = 0;
  unsigned srcWidth = 0;
  /// The predicate of a CmpF/CmpI.
  int64_t predicate = 0;
};

static int64_t signExtend(uint64_t value, unsigned width) {
  if (width >= 64) {
    return static_cast<int64_t>(value);
  }
  uint64_t mask = (uint64_t{1} << width) - 1;
  value &= mask;
  uint64_t sign = uint64_t{1} << (width - 1);
  return static_cast<int64_t>((value ^ sign) - sign);
}

static uint64_t zeroExtend(int64_t value, unsigned width) {
  if (width >= 64) {
    return static_cast<uint64_t>(value);
  }
  return static_cast<uint64_t>(value) & ((uint64_t{1} << width) - 1);
}

static bool cmpF(arith::CmpFPredicate p, float x, float y) {
  bool unordered = std::isnan(x) || std::isnan(y);
  switch (p) {
  case arith::CmpFPredicate::AlwaysFalse:
    return false;
  case arith::CmpFPredicate::OEQ:
    return !unordered && x == y;
  case arith::CmpFPredicate::OGT:
    return !unordered && x > y;
  case arith::CmpFPredicate::OGE:
    return !unordered && x >= y;
  case arith::CmpFPredicate::OLT:
    return !unordered && x < y;
  case arith::CmpFPredicate::OLE:
    return !unordered && x <= y;
  case arith::CmpFPredicate::ONE:
    return !unordered && x != y;
  case arith::CmpFPredicate::ORD:
    return !unordered;
  case arith::CmpFPredicate::UEQ:
    return unordered || x == y;
  case arith::CmpFPredicate::UGT:
    return unordered || x > y;
  case arith::CmpFPredicate::UGE:
    return unordered || x >= y;
  case arith::CmpFPredicate::ULT:
    return unordered || x < y;
  case arith::CmpFPredicate::ULE:
    return unordered || x <= y;
  case arith::CmpFPredicate::UNE:
    return unordered || x != y;
  case arith::CmpFPredicate::UNO:
    return unordered;
  case arith::CmpFPredicate::AlwaysTrue:
    return true;
  }
  return false;
}

static bool cmpI(arith::CmpIPredicate p, int64_t x, int64_t y, unsigned w) {
  uint64_t ux = zeroExtend(x, w), uy = zeroExtend(y, w);
  switch (p) {
  case arith::CmpIPredicate::eq:
    return x == y;
  case arith::CmpIPredicate::ne:
    return x != y;
  case arith::CmpIPredicate::slt:
    return x < y;
  case arith::CmpIPredicate::sle:
    return x <= y;
  case arith::CmpIPredicate::sgt:
    return x > y;
  case arith::CmpIPredicate::sge:
    return x >= y;
  case arith::CmpIPredicate::ult:
    return ux < uy;
  case arith::CmpIPredicate::ule:
    return ux <= uy;
  case arith::CmpIPredicate::ugt:
    return ux > uy;
  case arith::CmpIPredicate::uge:
    return ux >= uy;
  }
  return false;
}

/// `float -> integer` for a value already in range. Out of range (or NaN) is
/// poison in `arith`; anything deterministic is a valid refinement of that.
static int64_t floatToInt(float value, unsigned width, bool isUnsigned) {
  if (std::isnan(value)) {
    return 0;
  }
  double t = std::trunc(static_cast<double>(value));
  if (isUnsigned) {
    double hi =
        width >= 64 ? 1.8446744073709552e19 : std::ldexp(1.0, width) - 1;
    t = std::min(std::max(t, 0.0), hi);
    return signExtend(static_cast<uint64_t>(t), width);
  }
  double lo = -std::ldexp(1.0, width - 1), hi = std::ldexp(1.0, width - 1) - 1;
  t = std::min(std::max(t, lo), hi);
  return signExtend(static_cast<uint64_t>(static_cast<int64_t>(t)), width);
}

static void run(ArrayRef<Inst> program, MutableArrayRef<Slot> slots) {
  for (const Inst &in : program) {
    Slot &d = slots[in.dst];
    const Slot &a = slots[in.a], &b = slots[in.b], &c = slots[in.c];
    switch (in.code) {
    case Code::AddF:
      d.f = a.f + b.f;
      break;
    case Code::SubF:
      d.f = a.f - b.f;
      break;
    case Code::MulF:
      d.f = a.f * b.f;
      break;
    case Code::DivF:
      d.f = a.f / b.f;
      break;
    case Code::MaxNumF:
      d.f = std::fmax(a.f, b.f);
      break;
    case Code::MinNumF:
      d.f = std::fmin(a.f, b.f);
      break;
    case Code::MaximumF:
      d.f = (std::isnan(a.f) || std::isnan(b.f))
                ? NAN
                : (a.f == b.f ? (std::signbit(a.f) ? b.f : a.f)
                              : std::fmax(a.f, b.f));
      break;
    case Code::MinimumF:
      d.f = (std::isnan(a.f) || std::isnan(b.f))
                ? NAN
                : (a.f == b.f ? (std::signbit(a.f) ? a.f : b.f)
                              : std::fmin(a.f, b.f));
      break;
    case Code::PowF:
      d.f = std::pow(a.f, b.f);
      break;
    case Code::CopySign:
      d.f = std::copysign(a.f, b.f);
      break;
    case Code::NegF:
      d.f = -a.f;
      break;
    case Code::AbsF:
      d.f = std::fabs(a.f);
      break;
    case Code::Erf:
      d.f = std::erf(a.f);
      break;
    case Code::Exp:
      d.f = std::exp(a.f);
      break;
    case Code::Exp2:
      d.f = std::exp2(a.f);
      break;
    case Code::ExpM1:
      d.f = std::expm1(a.f);
      break;
    case Code::Log:
      d.f = std::log(a.f);
      break;
    case Code::Log1P:
      d.f = std::log1p(a.f);
      break;
    case Code::Log2:
      d.f = std::log2(a.f);
      break;
    case Code::Tanh:
      d.f = std::tanh(a.f);
      break;
    case Code::Sqrt:
      d.f = std::sqrt(a.f);
      break;
    case Code::Rsqrt:
      d.f = 1.0f / std::sqrt(a.f);
      break;
    case Code::RoundEven:
      d.f = std::nearbyint(a.f);
      break;
    case Code::Round:
      d.f = std::round(a.f);
      break;
    case Code::Floor:
      d.f = std::floor(a.f);
      break;
    case Code::Ceil:
      d.f = std::ceil(a.f);
      break;
    case Code::Trunc:
      d.f = std::trunc(a.f);
      break;
    case Code::Sin:
      d.f = std::sin(a.f);
      break;
    case Code::Cos:
      d.f = std::cos(a.f);
      break;
    case Code::Atan:
      d.f = std::atan(a.f);
      break;
    case Code::AddI:
      d.i = signExtend(static_cast<uint64_t>(a.i) + static_cast<uint64_t>(b.i),
                       in.width);
      break;
    case Code::SubI:
      d.i = signExtend(static_cast<uint64_t>(a.i) - static_cast<uint64_t>(b.i),
                       in.width);
      break;
    case Code::MulI:
      d.i = signExtend(static_cast<uint64_t>(a.i) * static_cast<uint64_t>(b.i),
                       in.width);
      break;
    case Code::ExtSI:
      d.i = a.i;
      break;
    case Code::ExtUI:
      d.i = signExtend(zeroExtend(a.i, in.srcWidth), in.width);
      break;
    case Code::TruncI:
      d.i = signExtend(static_cast<uint64_t>(a.i), in.width);
      break;
    case Code::MaxSI:
      d.i = std::max(a.i, b.i);
      break;
    case Code::MinSI:
      d.i = std::min(a.i, b.i);
      break;
    case Code::SIToFP:
      d.f = static_cast<float>(a.i);
      break;
    case Code::UIToFP:
      d.f = static_cast<float>(zeroExtend(a.i, in.srcWidth));
      break;
    case Code::FPToSI:
      d.i = floatToInt(a.f, in.width, false);
      break;
    case Code::FPToUI:
      d.i = floatToInt(a.f, in.width, true);
      break;
    case Code::CmpF:
      d.i = cmpF(static_cast<arith::CmpFPredicate>(in.predicate), a.f, b.f)
                ? -1 // i1 true, sign-extended
                : 0;
      break;
    case Code::CmpI:
      d.i = cmpI(static_cast<arith::CmpIPredicate>(in.predicate), a.i, b.i,
                 in.srcWidth)
                ? -1
                : 0;
      break;
    case Code::Select:
      d = a.i ? b : c;
      break;
    }
  }
}

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//

/// A constant operand of the chain: a scalar, a splat, or a dense tensor
/// read through a projected permutation of the root's loops.
struct ConstantLeaf {
  uint32_t slot = 0;
  bool isFloat = false;
  unsigned bitWidth = 0;
  /// Empty for a scalar or a splat.
  ArrayRef<char> bytes;
  std::optional<Slot> uniform;
  /// For each tensor dimension, the root loop it is indexed by, and its
  /// row-major stride in elements.
  SmallVector<int64_t> loops;
  SmallVector<int64_t> strides;

  Slot load(ArrayRef<int64_t> point) const {
    if (uniform) {
      return *uniform;
    }
    int64_t offset = 0;
    for (size_t dim = 0; dim < loops.size(); ++dim) {
      offset += point[loops[dim]] * strides[dim];
    }
    unsigned elementBytes = bitWidth / 8;
    uint64_t raw = 0;
    std::memcpy(&raw, bytes.data() + offset * elementBytes, elementBytes);
    return decode(raw);
  }

  Slot decode(uint64_t raw) const {
    Slot s;
    if (isFloat) {
      uint32_t bits = static_cast<uint32_t>(raw);
      std::memcpy(&s.f, &bits, sizeof(float));
    } else {
      s.i = signExtend(raw, bitWidth);
    }
    return s;
  }
};

static bool isSupportedScalarType(Type type) {
  if (type.isF32()) {
    return true;
  }
  auto integer = dyn_cast<IntegerType>(type);
  return integer && integer.getWidth() <= 64;
}

static unsigned bitWidthOf(Type type) {
  return type.isF32() ? 32 : cast<IntegerType>(type).getWidth();
}

/// Reads `value`, an operand indexed by `map` in a `rank`-loop iteration
/// space, as a constant leaf. Integer widths below 8 are stored as bytes.
static std::optional<ConstantLeaf> readConstant(Value value, AffineMap map) {
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr))) {
    return std::nullopt;
  }
  ConstantLeaf leaf;
  Type type = value.getType();
  auto tensorType = dyn_cast<RankedTensorType>(type);
  Type elementType = tensorType ? tensorType.getElementType() : type;
  if (!isSupportedScalarType(elementType)) {
    return std::nullopt;
  }
  leaf.isFloat = elementType.isF32();
  leaf.bitWidth = bitWidthOf(elementType);
  auto storeUniform = [&](Attribute element) -> bool {
    Slot s;
    if (auto f = dyn_cast<FloatAttr>(element)) {
      s.f = static_cast<float>(f.getValueAsDouble());
    } else if (auto i = dyn_cast<IntegerAttr>(element)) {
      s.i = signExtend(i.getValue().getZExtValue(), leaf.bitWidth);
    } else {
      return false;
    }
    leaf.uniform = s;
    return true;
  };
  if (!tensorType) {
    if (!storeUniform(attr)) {
      return std::nullopt;
    }
    return leaf;
  }
  if (!tensorType.hasStaticShape() || !map.isProjectedPermutation() ||
      map.getNumResults() != static_cast<unsigned>(tensorType.getRank())) {
    return std::nullopt;
  }
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    if (dense.isSplat()) {
      if (!storeUniform(dense.getSplatValue<Attribute>())) {
        return std::nullopt;
      }
      return leaf;
    }
    leaf.bytes = dense.getRawData();
  } else if (auto resource = dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob *blob = resource.getRawHandle().getBlob();
    if (!blob) {
      return std::nullopt;
    }
    leaf.bytes = blob->getData();
  } else {
    return std::nullopt;
  }
  // Sub-byte and i1 tensors are stored in a packed form not read here.
  if (leaf.bitWidth % 8 != 0 ||
      leaf.bytes.size() != static_cast<size_t>(tensorType.getNumElements()) *
                               (leaf.bitWidth / 8)) {
    return std::nullopt;
  }
  if (tensorType.getNumElements() == 1) {
    uint64_t raw = 0;
    std::memcpy(&raw, leaf.bytes.data(), leaf.bitWidth / 8);
    leaf.uniform = leaf.decode(raw);
    return leaf;
  }
  int64_t stride = 1;
  leaf.loops.resize(tensorType.getRank());
  leaf.strides.resize(tensorType.getRank());
  for (int64_t dim = tensorType.getRank() - 1; dim >= 0; --dim) {
    leaf.loops[dim] = map.getDimPosition(dim);
    leaf.strides[dim] = stride;
    stride *= tensorType.getDimSize(dim);
  }
  return leaf;
}

//===----------------------------------------------------------------------===//
// The chain
//===----------------------------------------------------------------------===//

/// One op of the chain, seen as a structured elementwise computation: its
/// inputs, their maps, and the body block that computes one element.
/// `owned` is the temporary `linalg.generic` a quantize/dequantize was
/// decomposed into, erased once the program is built.
struct ChainOp {
  Operation *op = nullptr;
  linalg::GenericOp owned;
  SmallVector<Value> inputs;
  SmallVector<AffineMap> maps;
  Block *body = nullptr;
};

static bool isOwnElementwise(linalg::LinalgOp linalgOp, int64_t rank) {
  if (linalgOp.getNumDpsInits() != 1 || linalgOp->getNumResults() != 1 ||
      linalgOp.getNumLoops() != static_cast<unsigned>(rank) ||
      linalgOp.getNumParallelLoops() != linalgOp.getNumLoops() ||
      linalgOp.hasIndexSemantics()) {
    return false;
  }
  OpOperand *init = linalgOp.getDpsInitOperand(0);
  if (!linalgOp.getMatchingIndexingMap(init).isIdentity() ||
      linalgOp.payloadUsesValueFromOperand(init)) {
    return false;
  }
  return linalgOp.getBlock() != nullptr;
}

/// Whether `op` can be part of a chain over a `rank`-loop space.
static bool isChainCandidate(Operation *op, int64_t rank) {
  if (!op || op->getNumResults() != 1) {
    return false;
  }
  auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!type || type.getRank() != rank) {
    return false;
  }
  if (isa<QuantizeAffineOp, DequantizeAffineOp>(op)) {
    return true;
  }
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  return linalgOp && isOwnElementwise(linalgOp, rank);
}

/// The structured view of `op`, decomposing a quantize/dequantize into a
/// temporary generic right before it.
static std::optional<ChainOp> viewOf(Operation *op) {
  ChainOp view;
  view.op = op;
  linalg::LinalgOp linalgOp;
  if (auto q = dyn_cast<QuantizeAffineOp>(op)) {
    OpBuilder b(op);
    FailureOr<SmallVector<Value>> results = q.decomposeOperation(b);
    if (failed(results) || results->size() != 1) {
      return std::nullopt;
    }
    view.owned = (*results)[0].getDefiningOp<linalg::GenericOp>();
  } else if (auto dq = dyn_cast<DequantizeAffineOp>(op)) {
    OpBuilder b(op);
    FailureOr<SmallVector<Value>> results = dq.decomposeOperation(b);
    if (failed(results) || results->size() != 1) {
      return std::nullopt;
    }
    view.owned = (*results)[0].getDefiningOp<linalg::GenericOp>();
  }
  if (isa<QuantizeAffineOp, DequantizeAffineOp>(op)) {
    if (!view.owned) {
      return std::nullopt;
    }
    linalgOp = view.owned;
  } else {
    linalgOp = cast<linalg::LinalgOp>(op);
  }
  for (OpOperand *input : linalgOp.getDpsInputOperands()) {
    view.inputs.push_back(input->get());
    view.maps.push_back(linalgOp.getMatchingIndexingMap(input));
  }
  view.body = linalgOp.getBlock();
  return view;
}

/// Everything needed to fill and emit one table.
struct Chain {
  Operation *root = nullptr;
  Value x;
  SmallVector<ChainOp> ops; // in block order, root last
  std::vector<Inst> program;
  SmallVector<ConstantLeaf> leaves;
  SmallVector<std::pair<uint32_t, Slot>> literals;
  uint32_t xSlot = 0, resultSlot = 0, slotCount = 0;
  SmallVector<int64_t> keyLoops; // sorted root loops the table is keyed on
  bool transcendental = false;

  ~Chain() {
    for (ChainOp &op : ops) {
      if (op.owned) {
        op.owned->erase();
      }
    }
  }
};

/// Collects the chain behind `root`, or fails.
static bool collect(Operation *root, Chain &chain) {
  auto rootType = cast<RankedTensorType>(root->getResult(0).getType());
  int64_t rank = rootType.getRank();
  llvm::SetVector<Operation *> members;
  SmallVector<Operation *> worklist{root};
  members.insert(root);
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (op->getBlock() != root->getBlock()) {
      return false;
    }
    // The operands read through the op's indexing maps.
    SmallVector<std::pair<Value, AffineMap>> reads;
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      for (OpOperand *input : linalgOp.getDpsInputOperands()) {
        reads.push_back({input->get(), linalgOp.getMatchingIndexingMap(input)});
      }
    } else {
      auto maps = isa<QuantizeAffineOp>(op)
                      ? cast<QuantizeAffineOp>(op).getIndexingMapsArray()
                      : cast<DequantizeAffineOp>(op).getIndexingMapsArray();
      // Inputs first, then the output: (input, scale[, zero_point], output).
      for (unsigned i = 0; i + 1 < op->getNumOperands(); ++i) {
        reads.push_back({op->getOperand(i), maps[i]});
      }
    }
    for (auto [value, map] : reads) {
      if (matchPattern(value, m_Constant())) {
        continue; // a leaf, read when the program is built
      }
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || !map.isIdentity()) {
        return false;
      }
      if (type.getElementType().isInteger(8)) {
        if (chain.x && chain.x != value) {
          return false;
        }
        if (type !=
            RankedTensorType::get(rootType.getShape(), type.getElementType())) {
          return false;
        }
        chain.x = value;
        continue;
      }
      Operation *producer = value.getDefiningOp();
      if (!isChainCandidate(producer, rank) ||
          producer->getResult(0).getType() !=
              RankedTensorType::get(rootType.getShape(),
                                    type.getElementType())) {
        return false;
      }
      if (members.insert(producer)) {
        if (members.size() > kMaxChainOps) {
          return false;
        }
        worklist.push_back(producer);
      }
    }
  }
  if (!chain.x) {
    return false;
  }
  // Nothing outside the chain may read an intermediate result: it would
  // keep the op alive and the table would save nothing.
  for (Operation *op : members) {
    if (op == root) {
      continue;
    }
    for (Operation *user : op->getResult(0).getUsers()) {
      if (!members.contains(user)) {
        return false;
      }
    }
  }
  SmallVector<Operation *> ordered(members.begin(), members.end());
  llvm::sort(ordered,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  chain.root = root;
  for (Operation *op : ordered) {
    std::optional<ChainOp> view = viewOf(op);
    if (!view) {
      return false;
    }
    chain.ops.push_back(std::move(*view));
  }
  return chain.ops.back().op == root;
}

/// Turns the chain's bodies into one straight-line program.
static bool compile(Chain &chain) {
  llvm::DenseMap<Value, uint32_t> slotOf; // values of the outer IR
  uint32_t next = 0;
  chain.xSlot = next++;
  llvm::SmallSetVector<int64_t, 4> keys;

  for (ChainOp &op : chain.ops) {
    llvm::DenseMap<Value, uint32_t> local; // values inside this body
    for (auto [index, input] : llvm::enumerate(op.inputs)) {
      BlockArgument arg = op.body->getArgument(index);
      if (input == chain.x) {
        local[arg] = chain.xSlot;
        continue;
      }
      if (auto it = slotOf.find(input); it != slotOf.end()) {
        local[arg] = it->second;
        continue;
      }
      std::optional<ConstantLeaf> leaf = readConstant(input, op.maps[index]);
      if (!leaf) {
        return false;
      }
      leaf->slot = next++;
      for (int64_t loop : leaf->loops) {
        keys.insert(loop);
      }
      local[arg] = leaf->slot;
      chain.leaves.push_back(std::move(*leaf));
    }
    for (Operation &inner : op.body->getOperations()) {
      if (auto yield = dyn_cast<linalg::YieldOp>(inner)) {
        if (yield->getNumOperands() != 1) {
          return false;
        }
        auto it = local.find(yield->getOperand(0));
        if (it == local.end()) {
          return false;
        }
        slotOf[op.op->getResult(0)] = it->second;
        continue;
      }
      if (inner.getNumResults() != 1 ||
          !isSupportedScalarType(inner.getResult(0).getType())) {
        return false;
      }
      Value result = inner.getResult(0);
      Type resultType = result.getType();
      // Constants inside the body (and captured from above) become literals.
      Attribute literal;
      if (matchPattern(result, m_Constant(&literal))) {
        Slot s;
        if (auto f = dyn_cast<FloatAttr>(literal)) {
          s.f = static_cast<float>(f.getValueAsDouble());
        } else if (auto i = dyn_cast<IntegerAttr>(literal)) {
          s.i = signExtend(i.getValue().getZExtValue(), bitWidthOf(resultType));
        } else {
          return false;
        }
        uint32_t slot = next++;
        chain.literals.push_back({slot, s});
        local[result] = slot;
        continue;
      }
      Inst in;
      bool ok = true;
      auto operandSlot = [&](unsigned i) -> uint32_t {
        Value v = inner.getOperand(i);
        if (auto it = local.find(v); it != local.end()) {
          return it->second;
        }
        // A scalar constant defined outside the body.
        Attribute attr;
        if (matchPattern(v, m_Constant(&attr)) &&
            isSupportedScalarType(v.getType())) {
          Slot s;
          if (auto f = dyn_cast<FloatAttr>(attr)) {
            s.f = static_cast<float>(f.getValueAsDouble());
          } else if (auto iattr = dyn_cast<IntegerAttr>(attr)) {
            s.i = signExtend(iattr.getValue().getZExtValue(),
                             bitWidthOf(v.getType()));
          } else {
            ok = false;
            return 0;
          }
          uint32_t slot = next++;
          chain.literals.push_back({slot, s});
          local[v] = slot;
          return slot;
        }
        ok = false;
        return 0;
      };
      for (Value operand : inner.getOperands()) {
        if (!isSupportedScalarType(operand.getType())) {
          return false;
        }
      }
      auto intWidth = [](Type t) { return cast<IntegerType>(t).getWidth(); };
      bool isF32 = resultType.isF32();
      auto binaryF = [&](Code code) {
        if (!isF32 || !inner.getOperand(0).getType().isF32()) {
          ok = false;
          return;
        }
        in.code = code;
        in.a = operandSlot(0);
        in.b = operandSlot(1);
      };
      auto unaryF = [&](Code code, bool counts) {
        if (!isF32 || !inner.getOperand(0).getType().isF32()) {
          ok = false;
          return;
        }
        in.code = code;
        in.a = operandSlot(0);
        chain.transcendental |= counts;
      };
      auto binaryI = [&](Code code) {
        if (isF32) {
          ok = false;
          return;
        }
        in.code = code;
        in.a = operandSlot(0);
        in.b = operandSlot(1);
        in.width = intWidth(resultType);
      };
      llvm::TypeSwitch<Operation *>(&inner)
          .Case([&](arith::AddFOp) { binaryF(Code::AddF); })
          .Case([&](arith::SubFOp) { binaryF(Code::SubF); })
          .Case([&](arith::MulFOp) { binaryF(Code::MulF); })
          .Case([&](arith::DivFOp) { binaryF(Code::DivF); })
          .Case([&](arith::MaxNumFOp) { binaryF(Code::MaxNumF); })
          .Case([&](arith::MinNumFOp) { binaryF(Code::MinNumF); })
          .Case([&](arith::MaximumFOp) { binaryF(Code::MaximumF); })
          .Case([&](arith::MinimumFOp) { binaryF(Code::MinimumF); })
          .Case([&](math::PowFOp) {
            binaryF(Code::PowF);
            chain.transcendental = true;
          })
          .Case([&](math::CopySignOp) { binaryF(Code::CopySign); })
          .Case([&](arith::NegFOp) { unaryF(Code::NegF, false); })
          .Case([&](math::AbsFOp) { unaryF(Code::AbsF, false); })
          .Case([&](math::ErfOp) { unaryF(Code::Erf, true); })
          .Case([&](math::ExpOp) { unaryF(Code::Exp, true); })
          .Case([&](math::Exp2Op) { unaryF(Code::Exp2, true); })
          .Case([&](math::ExpM1Op) { unaryF(Code::ExpM1, true); })
          .Case([&](math::LogOp) { unaryF(Code::Log, true); })
          .Case([&](math::Log1pOp) { unaryF(Code::Log1P, true); })
          .Case([&](math::Log2Op) { unaryF(Code::Log2, true); })
          .Case([&](math::TanhOp) { unaryF(Code::Tanh, true); })
          .Case([&](math::SqrtOp) { unaryF(Code::Sqrt, true); })
          .Case([&](math::RsqrtOp) { unaryF(Code::Rsqrt, true); })
          .Case([&](math::SinOp) { unaryF(Code::Sin, true); })
          .Case([&](math::CosOp) { unaryF(Code::Cos, true); })
          .Case([&](math::AtanOp) { unaryF(Code::Atan, true); })
          .Case([&](math::RoundEvenOp) { unaryF(Code::RoundEven, false); })
          .Case([&](math::RoundOp) { unaryF(Code::Round, false); })
          .Case([&](math::FloorOp) { unaryF(Code::Floor, false); })
          .Case([&](math::CeilOp) { unaryF(Code::Ceil, false); })
          .Case([&](math::TruncOp) { unaryF(Code::Trunc, false); })
          .Case([&](arith::AddIOp) { binaryI(Code::AddI); })
          .Case([&](arith::SubIOp) { binaryI(Code::SubI); })
          .Case([&](arith::MulIOp) { binaryI(Code::MulI); })
          .Case([&](arith::MaxSIOp) { binaryI(Code::MaxSI); })
          .Case([&](arith::MinSIOp) { binaryI(Code::MinSI); })
          .Case([&](arith::ExtSIOp) {
            in.code = Code::ExtSI;
            in.a = operandSlot(0);
            in.width = intWidth(resultType);
          })
          .Case([&](arith::ExtUIOp op) {
            in.code = Code::ExtUI;
            in.a = operandSlot(0);
            in.width = intWidth(resultType);
            in.srcWidth = intWidth(op.getIn().getType());
          })
          .Case([&](arith::TruncIOp) {
            in.code = Code::TruncI;
            in.a = operandSlot(0);
            in.width = intWidth(resultType);
          })
          .Case([&](arith::SIToFPOp) {
            ok = isF32;
            in.code = Code::SIToFP;
            in.a = operandSlot(0);
          })
          .Case([&](arith::UIToFPOp op) {
            ok = isF32;
            in.code = Code::UIToFP;
            in.a = operandSlot(0);
            in.srcWidth = intWidth(op.getIn().getType());
          })
          .Case([&](arith::FPToSIOp op) {
            ok = !isF32 && op.getIn().getType().isF32();
            in.code = Code::FPToSI;
            in.a = operandSlot(0);
            in.width = ok ? intWidth(resultType) : 0;
          })
          .Case([&](arith::FPToUIOp op) {
            ok = !isF32 && op.getIn().getType().isF32();
            in.code = Code::FPToUI;
            in.a = operandSlot(0);
            in.width = ok ? intWidth(resultType) : 0;
          })
          .Case([&](arith::CmpFOp op) {
            ok = op.getLhs().getType().isF32();
            in.code = Code::CmpF;
            in.a = operandSlot(0);
            in.b = operandSlot(1);
            in.predicate = static_cast<int64_t>(op.getPredicate());
            in.width = 1;
          })
          .Case([&](arith::CmpIOp op) {
            ok = isa<IntegerType>(op.getLhs().getType());
            in.code = Code::CmpI;
            in.a = operandSlot(0);
            in.b = operandSlot(1);
            in.predicate = static_cast<int64_t>(op.getPredicate());
            in.srcWidth = ok ? intWidth(op.getLhs().getType()) : 0;
            in.width = 1;
          })
          .Case([&](arith::SelectOp) {
            in.code = Code::Select;
            in.a = operandSlot(0);
            in.b = operandSlot(1);
            in.c = operandSlot(2);
          })
          .Default([&](Operation *) { ok = false; });
      if (!ok) {
        return false;
      }
      in.dst = next++;
      local[result] = in.dst;
      chain.program.push_back(in);
    }
  }
  auto it = slotOf.find(chain.root->getResult(0));
  if (it == slotOf.end()) {
    return false;
  }
  chain.resultSlot = it->second;
  chain.slotCount = next;
  chain.keyLoops.assign(keys.begin(), keys.end());
  llvm::sort(chain.keyLoops);
  return true;
}

/// Fills the table and swaps the root for a lookup.
static bool tabulate(Chain &chain) {
  auto rootType = cast<RankedTensorType>(chain.root->getResult(0).getType());
  SmallVector<int64_t> tableShape;
  int64_t entries = 256;
  for (int64_t loop : chain.keyLoops) {
    int64_t extent = rootType.getDimSize(loop);
    if (ShapedType::isDynamic(extent)) {
      return false;
    }
    tableShape.push_back(extent);
    entries *= extent;
  }
  if (entries > kMaxTableBytes) {
    return false;
  }
  tableShape.push_back(256);

  std::vector<int8_t> table(entries);
  std::vector<Slot> slots(chain.slotCount);
  for (auto [slot, value] : chain.literals) {
    slots[slot] = value;
  }
  SmallVector<int64_t> point(rootType.getRank(), 0);
  int64_t rows = entries / 256;
  for (int64_t row = 0; row < rows; ++row) {
    // Row-major over the key loops.
    int64_t rest = row;
    for (int64_t k = static_cast<int64_t>(chain.keyLoops.size()) - 1; k >= 0;
         --k) {
      int64_t extent = tableShape[k];
      point[chain.keyLoops[k]] = rest % extent;
      rest /= extent;
    }
    for (const ConstantLeaf &leaf : chain.leaves) {
      slots[leaf.slot] = leaf.load(point);
    }
    for (int code = -128; code < 128; ++code) {
      slots[chain.xSlot].i = code;
      run(chain.program, slots);
      table[row * 256 + (code + 128)] =
          static_cast<int8_t>(slots[chain.resultSlot].i);
    }
  }

  // The table is flat, and the row each element reads comes in as an
  // operand -- `offsets[key] = row(key) * 256 + 128`, read through the key
  // loops -- rather than from `linalg.index`. With `linalg.index` IREE
  // collapses BERT's 128 x 3072 loops into one and recovers the channel with
  // a `remsi` by 3072 on every element; a broadcast operand keeps the loops
  // apart and the per-element work to two adds and a byte load.
  Operation *root = chain.root;
  OpBuilder b(root);
  Location loc = root->getLoc();
  auto tableType = RankedTensorType::get({entries}, b.getI8Type());
  Value tableValue = arith::ConstantOp::create(
      b, loc, tableType,
      DenseElementsAttr::get(tableType, ArrayRef<int8_t>(table)));
  Value init = cast<DestinationStyleOpInterface>(root).getDpsInits()[0];
  int64_t rank = rootType.getRank();
  AffineMap identity = b.getMultiDimIdentityMap(rank);
  SmallVector<utils::IteratorType> iterators(rank,
                                             utils::IteratorType::parallel);
  SmallVector<Value> inputs{chain.x};
  SmallVector<AffineMap> maps{identity};
  if (!chain.keyLoops.empty()) {
    SmallVector<int64_t> keyShape(tableShape.begin(), tableShape.end() - 1);
    auto offsetType = RankedTensorType::get(keyShape, b.getI32Type());
    std::vector<int32_t> offsets(rows);
    for (int64_t row = 0; row < rows; ++row) {
      offsets[row] = static_cast<int32_t>(row * 256 + 128);
    }
    inputs.push_back(arith::ConstantOp::create(
        b, loc, offsetType,
        DenseElementsAttr::get(offsetType, ArrayRef<int32_t>(offsets))));
    SmallVector<AffineExpr> keyExprs;
    for (int64_t loop : chain.keyLoops) {
      keyExprs.push_back(b.getAffineDimExpr(loop));
    }
    maps.push_back(AffineMap::get(rank, 0, keyExprs, b.getContext()));
  }
  maps.push_back(identity);
  bool keyed = !chain.keyLoops.empty();
  auto lookup = linalg::GenericOp::create(
      b, loc, TypeRange{rootType}, inputs, ValueRange{init}, maps, iterators,
      [&](OpBuilder &nb, Location nl, ValueRange args) {
        Value code =
            arith::IndexCastOp::create(nb, nl, nb.getIndexType(), args[0]);
        Value base =
            keyed
                ? arith::IndexCastOp::create(nb, nl, nb.getIndexType(), args[1])
                      .getResult()
                : arith::ConstantIndexOp::create(nb, nl, 128).getResult();
        Value index = arith::AddIOp::create(nb, nl, code, base);
        Value entry =
            tensor::ExtractOp::create(nb, nl, tableValue, ValueRange{index});
        linalg::YieldOp::create(nb, nl, entry);
      });
  root->getResult(0).replaceAllUsesWith(lookup.getResult(0));
  return true;
}

struct RocketTabulateInt8ElementwisePass
    : public PassWrapper<RocketTabulateInt8ElementwisePass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      RocketTabulateInt8ElementwisePass)

  StringRef getArgument() const final {
    return "rocket-tabulate-int8-elementwise";
  }
  StringRef getDescription() const final {
    return "Replaces an elementwise chain from one i8 tensor to an i8 result "
           "that contains a transcendental op (a QDQ GELU) with a lookup in a "
           "[channels x 256] table computed at compile time "
           "(agent-docs/qdq-bert-profile.md lever 2).";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() final {
    SmallVector<Operation *> roots;
    getOperation()->walk([&](Operation *op) {
      if (op->getNumResults() != 1) {
        return;
      }
      auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (type && type.hasStaticShape() && type.getElementType().isInteger(8) &&
          isChainCandidate(op, type.getRank())) {
        roots.push_back(op);
      }
    });
    int64_t tabulated = 0;
    for (Operation *root : roots) {
      SmallVector<Operation *> dead;
      {
        Chain chain;
        if (!collect(root, chain) || !compile(chain) || !chain.transcendental ||
            !tabulate(chain)) {
          continue;
        }
        for (ChainOp &op : llvm::reverse(chain.ops)) {
          dead.push_back(op.op);
        }
      } // erases the temporary decompositions
      for (Operation *op : dead) {
        if (op->use_empty()) {
          op->erase();
        }
      }
      ++tabulated;
    }
    if (tabulated > 0) {
      // On the location only: a remark attached to the module would print
      // the whole module with it.
      mlir::emitRemark(getOperation()->getLoc())
          << "rocket-tabulate-int8-elementwise: " << tabulated
          << " elementwise chain(s) replaced by a lookup table";
    }
  }
};

static PassRegistration<RocketTabulateInt8ElementwisePass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
