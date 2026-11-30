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
//   - read by nothing outside the chain except through the root, or by a
//     `tensor.dim`: with a dynamic dimension (the symbolic import's
//     `[1, ?, 3072]`), each op's size comes from a `tensor.dim` of the op
//     before it, the root's init among them. Every member has `x`'s shape,
//     so those `tensor.dim`s are pointed at `x` instead.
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
#include <limits>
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
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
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
  // `tensor.dim`s of intermediate results, to be read from `x` instead.
  SmallVector<tensor::DimOp> dims;
  bool transcendental = false;

  ~Chain() {
    for (ChainOp &op : ops) {
      if (op.owned) {
        op.owned->erase();
      }
    }
  }
};

/// Collects the chain behind `root`, or fails. Without `dominance`, a
/// `tensor.dim` of an intermediate result fails it like any other reader.
static bool collect(Operation *root, Chain &chain,
                    DominanceInfo *dominance = nullptr) {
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
  // keep the op alive and the table would save nothing. A `tensor.dim` only
  // reads the shape, which every member shares with `x` (identity maps
  // throughout), so it can read `x` instead -- where `x` is in scope.
  for (Operation *op : members) {
    if (op == root) {
      continue;
    }
    for (Operation *user : op->getResult(0).getUsers()) {
      if (members.contains(user)) {
        continue;
      }
      auto dim = dyn_cast<tensor::DimOp>(user);
      if (!dim || !dominance || !dominance->properlyDominates(chain.x, dim)) {
        return false;
      }
      chain.dims.push_back(dim);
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

//===----------------------------------------------------------------------===//
// The softmax of an int8 score
//===----------------------------------------------------------------------===//
//
// QDQ BERT's attention probabilities are
//
//   Q(softmax(DQ(s) + select(mask, 0, -inf)))
//
// over the last dimension, where `s` is the requantized int8 `Q·Kᵀ` score.
// IREE raises that back into a `linalg.softmax` whose decomposition runs
// the polynomial `exp` once for the row sum and once more for the
// normalization: about 20 A76 cycles per element, 5.9 ms of BERT's CPU wall
// (agent-docs/qdq-bert-profile.md lever 4).
//
// The `exp` argument is `x_j - max_k x_k` with `x = g(s)`, where `g` is the
// dequantization (plus the mask's finite term) and so a function of the code
// alone. When `g` is non-decreasing, the row max is `g` of the row's largest
// unmasked code, and every `exp` argument is `g(s_j) - g(s_max)`: a function
// of two codes. So:
//
//   - the row max is taken on the int8 codes (`maxsi`, masked codes out);
//   - the `exp` becomes a gather from a [256 x 256] f32 table indexed by
//     (row max, code), holding the `exp` IREE would have computed for that
//     pair, and a masked position reads 0, as `exp(-inf)` is;
//   - the row sum, the division, any NaN guard and the quantization that
//     follow are left as they are.
//
// The table is two-dimensional on purpose: `fl(g(a) - g(b))` is not a
// function of `a - b` alone (at BERT's layer-0 scale 212 of the 256
// differences have more than one value), so a 256-entry table indexed by
// `s_j - s_max` would differ from today's `exp` in the last bits. A row
// reads one 1 KiB slice of it.
//
// # Exactness
//
// Each entry is the chain's own f32 arithmetic for the two codes, followed
// by `expLikeIreeCpu`: MLIR's Cephes `exp` approximation, which IREE's CPU
// backend applies to every `math.exp`, evaluated one IEEE op or fused
// multiply-add at a time. The sum, division and quantization are unchanged
// ops, so the result matches the unrewritten module as long as IREE sums the
// row in the same order (checked end to end in the profile note). A row
// whose every position is masked sums to 0 here and to NaN before; either
// way its quotients are NaN.
//
// # Where it runs
//
// Last in the transform spec, before `rocket-tabulate-int8-elementwise`. A
// CPU rewrite, so `--no-offload` gets it too.

/// `math.exp` on f32 as IREE's CPU codegen computes it: MLIR's
/// `ExpApproximation` (Cephes), which IREE's math transform applies on every
/// non-ROCm target.
static float expLikeIreeCpu(float x) {
  // clampWithNormals: select(v UGE lo, v, lo), then select(v ULE hi, v, hi).
  auto clampWithNormals = [](float v, float lo, float hi) {
    v = (std::isnan(v) || v >= lo) ? v : lo;
    v = (std::isnan(v) || v <= hi) ? v : hi;
    return v;
  };
  x = clampWithNormals(x, -87.8f, 88.8f);
  float n = std::floor(std::fma(x, 1.44269504088896341f, 0.5f));
  n = clampWithNormals(n, -127.0f, 127.0f);
  x = std::fma(-0.693359375f, n, x);
  x = std::fma(2.12194440e-4f, n, x);
  float z = std::fma(x, 1.9875691500E-4f, 1.3981999507E-3f);
  z = std::fma(z, x, 8.3334519073E-3f);
  z = std::fma(z, x, 4.1665795894E-2f);
  z = std::fma(z, x, 1.6666665459E-1f);
  z = std::fma(z, x, 5.0000001201E-1f);
  float xx = x * x;
  z = std::fma(z, xx, x);
  z = 1.0f + z;
  // 2^n built in the exponent field; n = -127 gives 0. A NaN n (from a NaN
  // input) is poison to `fptosi`, so any value will do.
  int32_t ni = std::isnan(n) ? 0 : static_cast<int32_t>(n);
  uint32_t bits = static_cast<uint32_t>(ni + 127) << 23;
  float pow2;
  std::memcpy(&pow2, &bits, sizeof(float));
  return z * pow2;
}

/// The body op of an elementwise op over `rank` loops whose body is exactly
/// `yield(OpTy(arg0, arg1, ...))`, or null.
template <typename OpTy>
static OpTy soleBodyOp(Operation *op, int64_t rank) {
  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(op);
  if (!linalgOp || !isOwnElementwise(linalgOp, rank)) {
    return nullptr;
  }
  Block *body = linalgOp.getBlock();
  if (body->getOperations().size() != 2) {
    return nullptr;
  }
  auto inner = dyn_cast<OpTy>(body->front());
  Operation *yield = body->getTerminator();
  if (!inner || inner->getNumResults() != 1 || yield->getNumOperands() != 1 ||
      yield->getOperand(0) != inner->getResult(0)) {
    return nullptr;
  }
  for (auto [index, operand] : llvm::enumerate(inner->getOperands())) {
    if (operand != body->getArgument(index)) {
      return nullptr;
    }
  }
  return inner;
}

/// A splat or scalar f32 constant.
static std::optional<float> uniformF32(Value value) {
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr))) {
    return std::nullopt;
  }
  if (auto f = dyn_cast<FloatAttr>(attr)) {
    if (!f.getType().isF32()) {
      return std::nullopt;
    }
    return static_cast<float>(f.getValueAsDouble());
  }
  auto dense = dyn_cast<DenseFPElementsAttr>(attr);
  if (!dense || !dense.getElementType().isF32() || !dense.isSplat()) {
    return std::nullopt;
  }
  return dense.getSplatValue<float>();
}

/// `(d0, ..., d{loops-1}) -> (d0, ..., d{loops-2}[, 0])`: a row's value read
/// from every position of the row.
static AffineMap rowMap(MLIRContext *context, int64_t loops, bool unitTail) {
  SmallVector<AffineExpr> exprs;
  for (int64_t d = 0; d + 1 < loops; ++d) {
    exprs.push_back(getAffineDimExpr(d, context));
  }
  if (unitTail) {
    exprs.push_back(getAffineConstantExpr(0, context));
  }
  return AffineMap::get(loops, 0, exprs, context);
}

/// The max over the last loop of a reduction's single input, read through an
/// identity map: result `result` of a `linalg.reduce` or `linalg.generic`
/// whose other results (an argmax, say) are unused. Returns the input and the
/// init's value.
static std::optional<std::pair<Value, float>> matchRowMax(OpResult result) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(result.getOwner());
  if (!linalgOp || linalgOp.getNumDpsInputs() != 1 ||
      !getElementTypeOrSelf(result.getType()).isF32()) {
    return std::nullopt;
  }
  for (OpResult other : linalgOp->getResults()) {
    if (other != result && !other.use_empty()) {
      return std::nullopt;
    }
  }
  int64_t loops = linalgOp.getNumLoops();
  SmallVector<utils::IteratorType> iterators =
      linalgOp.getIteratorTypesArray();
  for (int64_t d = 0; d < loops; ++d) {
    bool reduction = iterators[d] == utils::IteratorType::reduction;
    if (reduction != (d == loops - 1)) {
      return std::nullopt;
    }
  }
  OpOperand *input = linalgOp.getDpsInputOperand(0);
  OpOperand *init = linalgOp.getDpsInitOperand(result.getResultNumber());
  if (!linalgOp.getMatchingIndexingMap(input).isIdentity() ||
      linalgOp.getMatchingIndexingMap(init) !=
          rowMap(linalgOp->getContext(), loops, /*unitTail=*/false)) {
    return std::nullopt;
  }
  Block *body = linalgOp.getBlock();
  Value yielded =
      body->getTerminator()->getOperand(result.getResultNumber());
  Operation *max = yielded.getDefiningOp();
  if (!max || max->getBlock() != body ||
      !isa<arith::MaximumFOp, arith::MaxNumFOp>(max)) {
    return std::nullopt;
  }
  Value in = linalgOp.getMatchingBlockArgument(input);
  Value acc = linalgOp.getMatchingBlockArgument(init);
  if (!((max->getOperand(0) == in && max->getOperand(1) == acc) ||
        (max->getOperand(0) == acc && max->getOperand(1) == in))) {
    return std::nullopt;
  }
  Value initValue = init->get();
  if (auto fill = initValue.getDefiningOp<linalg::FillOp>()) {
    initValue = fill.getInputs()[0];
  }
  std::optional<float> initScalar = uniformF32(initValue);
  if (!initScalar) {
    return std::nullopt;
  }
  return std::make_pair(input->get(), *initScalar);
}

/// Rewrites the softmax around `expOp` if it is one of an int8 score.
/// Appends the ops it orphaned to `dead`.
static bool tabulateSoftmax(Operation *expOp,
                            llvm::SetVector<Operation *> &dead) {
  auto expType = dyn_cast<RankedTensorType>(expOp->getResult(0).getType());
  if (!expType || !expType.getElementType().isF32() || expType.getRank() < 2) {
    return false;
  }
  int64_t rank = expType.getRank();
  if (!soleBodyOp<math::ExpOp>(expOp, rank)) {
    return false;
  }
  MLIRContext *context = expOp->getContext();

  // exp(sub(X, rowmax(X)))
  Operation *subOp = expOp->getOperand(0).getDefiningOp();
  if (!soleBodyOp<arith::SubFOp>(subOp, rank)) {
    return false;
  }
  auto sub = cast<linalg::LinalgOp>(subOp);
  OpOperand *xOperand = sub.getDpsInputOperand(0);
  OpOperand *maxOperand = sub.getDpsInputOperand(1);
  Value x = xOperand->get();
  if (!sub.getMatchingIndexingMap(xOperand).isIdentity() ||
      x.getType() != expType) {
    return false;
  }
  // The row max comes in either as the reduction's result, or reshaped from
  // it with a unit dimension for the reduced one.
  Value maxValue = maxOperand->get();
  AffineMap maxMap = sub.getMatchingIndexingMap(maxOperand);
  SmallVector<ReassociationIndices> expandGroups;
  Operation *expandOp = nullptr;
  if (auto expand = maxValue.getDefiningOp<tensor::ExpandShapeOp>()) {
    if (maxMap != rowMap(context, rank, /*unitTail=*/true) ||
        expand.getResultType().getRank() != rank ||
        expand.getResultType().getDimSize(rank - 1) != 1) {
      return false;
    }
    expandGroups = expand.getReassociationIndices();
    expandOp = expand;
    maxValue = expand.getSrc();
  } else if (maxMap != rowMap(context, rank, /*unitTail=*/false)) {
    return false;
  }
  auto maxResult = dyn_cast<OpResult>(maxValue);
  if (!maxResult) {
    return false;
  }
  std::optional<std::pair<Value, float>> rowMax = matchRowMax(maxResult);
  if (!rowMax) {
    return false;
  }
  auto [reduced, maxInit] = *rowMax;
  SmallVector<ReassociationIndices> groups;
  Operation *collapseOp = nullptr;
  if (reduced == x) {
    for (int64_t d = 0; d < rank; ++d) {
      groups.push_back({d});
    }
  } else if (auto collapse = reduced.getDefiningOp<tensor::CollapseShapeOp>();
             collapse && collapse.getSrc() == x) {
    groups = collapse.getReassociationIndices();
    collapseOp = collapse;
  } else {
    return false;
  }
  // The reduced loop is X's last dimension alone, and the max is read back
  // at the row it was taken over.
  size_t reducedRank = groups.size();
  if (reducedRank < 2 || groups.back() != ReassociationIndices{rank - 1}) {
    return false;
  }
  if (expandOp) {
    if (expandGroups.size() != reducedRank - 1) {
      return false;
    }
    for (size_t i = 0; i + 1 < expandGroups.size(); ++i) {
      if (expandGroups[i] != groups[i]) {
        return false;
      }
    }
    ReassociationIndices last = groups[reducedRank - 2];
    last.push_back(rank - 1);
    if (expandGroups.back() != last) {
      return false;
    }
  } else if (reducedRank != static_cast<size_t>(rank)) {
    return false;
  }

  // X = Y [+ select(mask, finite, -inf)]
  Value y = x;
  Value mask;
  AffineMap maskMap;
  float maskAdd = 0.0f;
  Operation *addOp = x.getDefiningOp();
  Operation *selectOp = nullptr;
  if (soleBodyOp<arith::AddFOp>(addOp, rank)) {
    auto add = cast<linalg::LinalgOp>(addOp);
    for (unsigned k = 0; k < 2 && !mask; ++k) {
      OpOperand *maskTerm = add.getDpsInputOperand(k);
      OpOperand *other = add.getDpsInputOperand(1 - k);
      if (!add.getMatchingIndexingMap(other).isIdentity()) {
        continue;
      }
      auto termType = dyn_cast<RankedTensorType>(maskTerm->get().getType());
      Operation *select = maskTerm->get().getDefiningOp();
      if (!termType || !soleBodyOp<arith::SelectOp>(select, termType.getRank())) {
        continue;
      }
      auto selectLinalg = cast<linalg::LinalgOp>(select);
      OpOperand *cond = selectLinalg.getDpsInputOperand(0);
      std::optional<float> onTrue =
          uniformF32(selectLinalg.getDpsInputOperand(1)->get());
      std::optional<float> onFalse =
          uniformF32(selectLinalg.getDpsInputOperand(2)->get());
      if (!selectLinalg.getMatchingIndexingMap(cond).isIdentity() || !onTrue ||
          !onFalse || !std::isfinite(*onTrue) ||
          !(std::isinf(*onFalse) && *onFalse < 0)) {
        continue;
      }
      // The f32 term itself, not the i1 behind it: IREE materializes it once
      // for every layer, where the i1 mask's producers (a gather) would be
      // cloned into each dispatch and its loops collapsed behind a `remsi`.
      mask = maskTerm->get();
      maskMap = add.getMatchingIndexingMap(maskTerm);
      maskAdd = *onTrue;
      y = other->get();
      selectOp = select;
    }
  }

  // Y is a chain from one int8 tensor through per-tensor constants.
  std::vector<float> g(256);
  Value q;
  SmallVector<Operation *> chainOps;
  {
    Operation *yRoot = y.getDefiningOp();
    if (!yRoot || !isChainCandidate(yRoot, rank)) {
      return false;
    }
    Chain chain;
    if (!collect(yRoot, chain) || !compile(chain) || !chain.keyLoops.empty()) {
      return false;
    }
    std::vector<Slot> slots(chain.slotCount);
    for (auto [slot, value] : chain.literals) {
      slots[slot] = value;
    }
    SmallVector<int64_t> origin(rank, 0);
    for (const ConstantLeaf &leaf : chain.leaves) {
      slots[leaf.slot] = leaf.load(origin);
    }
    for (int code = -128; code < 128; ++code) {
      slots[chain.xSlot].i = code;
      run(chain.program, slots);
      float value = slots[chain.resultSlot].f;
      if (mask) {
        value = value + maskAdd;
      }
      g[code + 128] = value;
    }
    q = chain.x;
    for (ChainOp &op : chain.ops) {
      chainOps.push_back(op.op);
    }
  } // erases the temporary decompositions
  // Monotone and finite, and the max's init below every value, so the row
  // max is g of the row's largest unmasked code.
  for (int k = 0; k < 256; ++k) {
    if (!std::isfinite(g[k]) || (k > 0 && g[k] < g[k - 1])) {
      return false;
    }
  }
  if (!(maxInit <= g[0])) {
    return false;
  }

  // table[(m + 128) * 256 + (c + 128)] = exp(g(c) - g(m)), for c <= m.
  constexpr int64_t kEntries = 256 * 256;
  std::vector<float> table(kEntries, 0.0f);
  for (int m = 0; m < 256; ++m) {
    for (int c = 0; c <= m; ++c) {
      float diff = g[c] - g[m];
      table[m * 256 + c] = expLikeIreeCpu(diff);
    }
  }

  OpBuilder b(expOp);
  Location loc = expOp->getLoc();
  Type i8 = b.getI8Type();
  Type i32 = b.getI32Type();
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(b, loc, q);
  sizes.pop_back();
  Value rowInit = tensor::EmptyOp::create(b, loc, sizes, i8);
  Value lowest =
      arith::ConstantOp::create(b, loc, i8, b.getIntegerAttr(i8, -128));
  rowInit = linalg::FillOp::create(b, loc, ValueRange{lowest},
                                   ValueRange{rowInit})
                .getResult(0);
  AffineMap identity = b.getMultiDimIdentityMap(rank);
  AffineMap row = rowMap(context, rank, /*unitTail=*/false);
  SmallVector<Value> inputs{q};
  SmallVector<AffineMap> inputMaps{identity};
  if (mask) {
    inputs.push_back(mask);
    inputMaps.push_back(maskMap);
  }

  // The row's largest unmasked code.
  SmallVector<AffineMap> maxMaps(inputMaps);
  maxMaps.push_back(row);
  SmallVector<utils::IteratorType> maxIterators(rank,
                                                utils::IteratorType::parallel);
  maxIterators.back() = utils::IteratorType::reduction;
  bool masked = static_cast<bool>(mask);
  // The mask term is `finite` or `-inf`.
  auto isMasked = [](OpBuilder &nb, Location nl, Value term) -> Value {
    Value minusInf = arith::ConstantOp::create(
        nb, nl, nb.getF32Type(),
        nb.getF32FloatAttr(-std::numeric_limits<float>::infinity()));
    return arith::CmpFOp::create(nb, nl, arith::CmpFPredicate::OEQ, term,
                                 minusInf);
  };
  auto codeMax = linalg::GenericOp::create(
      b, loc, TypeRange{rowInit.getType()}, inputs, ValueRange{rowInit},
      maxMaps, maxIterators,
      [&](OpBuilder &nb, Location nl, ValueRange args) {
        Value code = args[0];
        if (masked) {
          Value floor =
              arith::ConstantOp::create(nb, nl, i8, nb.getIntegerAttr(i8, -128));
          code = arith::SelectOp::create(nb, nl, isMasked(nb, nl, args[1]),
                                         floor, code);
        }
        Value next = arith::MaxSIOp::create(nb, nl, code, args.back());
        linalg::YieldOp::create(nb, nl, next);
      });

  // exp(g(c) - g(m)) from the table; 0 where masked.
  auto tableType = RankedTensorType::get({kEntries}, b.getF32Type());
  Value tableValue = arith::ConstantOp::create(
      b, loc, tableType,
      DenseElementsAttr::get(tableType, ArrayRef<float>(table)));
  SmallVector<Value> lookupInputs(inputs);
  lookupInputs.push_back(codeMax.getResult(0));
  SmallVector<AffineMap> lookupMaps(inputMaps);
  lookupMaps.push_back(row);
  lookupMaps.push_back(identity);
  Value init = cast<DestinationStyleOpInterface>(expOp).getDpsInits()[0];
  auto lookup = linalg::GenericOp::create(
      b, loc, TypeRange{expType}, lookupInputs, ValueRange{init}, lookupMaps,
      SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
      [&](OpBuilder &nb, Location nl, ValueRange args) {
        Value code = arith::ExtSIOp::create(nb, nl, i32, args[0]);
        Value top = arith::ExtSIOp::create(nb, nl, i32, args[masked ? 2 : 1]);
        Value rowStride =
            arith::ConstantOp::create(nb, nl, i32, nb.getI32IntegerAttr(256));
        Value bias = arith::ConstantOp::create(
            nb, nl, i32, nb.getI32IntegerAttr(128 * 256 + 128));
        Value rowBase = arith::MulIOp::create(nb, nl, top, rowStride);
        Value offset = arith::AddIOp::create(nb, nl, code, bias);
        Value flat = arith::AddIOp::create(nb, nl, rowBase, offset);
        Value index =
            arith::IndexCastOp::create(nb, nl, nb.getIndexType(), flat);
        Value entry =
            tensor::ExtractOp::create(nb, nl, tableValue, ValueRange{index});
        if (masked) {
          Value zero = arith::ConstantOp::create(nb, nl, nb.getF32Type(),
                                                 nb.getF32FloatAttr(0.0f));
          entry = arith::SelectOp::create(nb, nl, isMasked(nb, nl, args[1]),
                                          zero, entry);
        }
        linalg::YieldOp::create(nb, nl, entry);
      });
  expOp->getResult(0).replaceAllUsesWith(lookup.getResult(0));

  for (Operation *op : {expOp, subOp, expandOp, maxResult.getOwner(),
                        collapseOp, addOp, selectOp}) {
    if (op) {
      dead.insert(op);
    }
  }
  for (Operation *op : llvm::reverse(chainOps)) {
    dead.insert(op);
  }
  return true;
}

/// Erases every op in `ops` whose results are all unused, until none is.
static void eraseUnused(SmallVector<Operation *> &ops) {
  bool erased = true;
  while (erased) {
    erased = false;
    for (Operation *&op : ops) {
      if (op && op->use_empty()) {
        op->erase();
        op = nullptr;
        erased = true;
      }
    }
  }
}

struct RocketTabulateInt8SoftmaxPass
    : public PassWrapper<RocketTabulateInt8SoftmaxPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketTabulateInt8SoftmaxPass)

  StringRef getArgument() const final { return "rocket-tabulate-int8-softmax"; }
  StringRef getDescription() const final {
    return "Replaces the exp of a softmax over a dequantized int8 tensor "
           "(plus a -inf mask) with a row max on the codes and a lookup in a "
           "[256 x 256] table of the exp IREE's CPU backend computes "
           "(agent-docs/qdq-bert-profile.md lever 4).";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() final {
    SmallVector<Operation *> exps;
    getOperation()->walk([&](Operation *op) {
      auto type = op->getNumResults() == 1
                      ? dyn_cast<RankedTensorType>(op->getResult(0).getType())
                      : nullptr;
      if (type && soleBodyOp<math::ExpOp>(op, type.getRank())) {
        exps.push_back(op);
      }
    });
    int64_t tabulated = 0;
    llvm::SetVector<Operation *> dead;
    for (Operation *expOp : exps) {
      if (tabulateSoftmax(expOp, dead)) {
        ++tabulated;
      }
    }
    // Only after every match: the layers' softmaxes can share a mask's ops.
    SmallVector<Operation *> pending(dead.begin(), dead.end());
    eraseUnused(pending);
    if (tabulated > 0) {
      mlir::emitRemark(getOperation()->getLoc())
          << "rocket-tabulate-int8-softmax: " << tabulated
          << " softmax exp(s) replaced by a lookup table";
    }
  }
};

static PassRegistration<RocketTabulateInt8SoftmaxPass> softmaxReg;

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
      // Dynamic dimensions are fine as long as the table's key loops are
      // static, which `tabulate` checks.
      if (type && type.getElementType().isInteger(8) &&
          isChainCandidate(op, type.getRank())) {
        roots.push_back(op);
      }
    });
    int64_t tabulated = 0;
    DominanceInfo dominance(getOperation());
    for (Operation *root : roots) {
      SmallVector<Operation *> dead;
      {
        Chain chain;
        if (!collect(root, chain, &dominance) || !compile(chain) ||
            !chain.transcendental || !tabulate(chain)) {
          continue;
        }
        for (tensor::DimOp dim : chain.dims) {
          dim.getSourceMutable().assign(chain.x);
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
