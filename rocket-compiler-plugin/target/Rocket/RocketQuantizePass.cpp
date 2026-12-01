// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Static int8 quantization of a float ONNX model, inside the compiler
// (agent-docs/quantize-in-compiler-design.md, Phase 0).
//
// Two passes share one planner:
//
//   rocket-quantize-taps   writes the ordered list of tensors that need a
//                          calibrated range (the "taps") as JSON and changes
//                          nothing;
//   rocket-quantize        reads those ranges back (`ranges.json`) and
//                          rewrites the model into the form
//                          `tools/quantize_onnx_int8.py` writes: QDQ convs
//                          for `--per-channel` (the default), QLinearConv
//                          for `--no-per-channel` (`per-tensor=true`).
//
// Both run on `torch.operator "onnx.*"` IR, before torch-mlir's onnx->torch
// conversion (RocketTarget.cpp's input-conversion preprocessing hook, the
// same place `rocket-expand-onnx-conv-integer` runs), and emit exactly the
// `onnx.QuantizeLinear` / `onnx.DequantizeLinear` ops an imported QDQ model
// already has. Nothing downstream changes: torch-mlir, the QDQ fusion passes
// and the planner see what they see for a Python-quantized model.
//
// The planner is a port of what ONNX Runtime 1.28's QOperator quantizer plus
// the script's rewrites do to the models Rocket runs, walking the ops in
// program order the way `ONNXQuantizer.quantize_model` walks nodes:
//
//   * Conv: uint8 asymmetric activations, int8 symmetric per-output-channel
//     weights in [-127, 127], an int32 bias at x_scale * w_scale[c]. The
//     conv's input is quantized by its first quantized reader; the output
//     takes a following Relu/Clip's range when that activation folds.
//     With per-tensor=true, one weight scale per conv and the conv written
//     as `onnx.QLinearConv` (QOperator's own form, which the script leaves
//     unrespelled), the bias at x_scale * w_scale.
//   * Relu / Clip fold into the quantized op in front of them (the uint8
//     saturation is the clamp) when that op's result has no other reader and,
//     for Clip, the bounds are constants that include 0. Otherwise they stay
//     float (the script's `unfoldable_activations`).
//   * MaxPool stays a float op between a DequantizeLinear and a
//     QuantizeLinear; that QuantizeLinear takes the pool input's scale and
//     zero point (`share_maxpool_quantization`).
//   * --quantize-residual-skip: a residual Add's float operand that is also
//     quantized for some convolution reads it back through int8
//     (`quantize_residual_skips`).
//   * --quantize-classifier: the classifier tail (`classifier_pool_adds`,
//     QLinearGlobalAveragePool, Flatten on codes, and the Gemm as a
//     per-tensor QLinearMatMul plus a float bias Add).
//   * --quantize-matmul: MatMul and Gemm as ORT's QDQ quantizer writes them
//     for a transformer (`quantize_static(QDQ, per_channel=True,
//     activation_type=weight_type=QInt8, op_types_to_quantize=[MatMul,
//     Gemm])`, agent-docs/int8-matmul-plan.md). Every activation input and
//     output gets one QuantizeLinear and one DequantizeLinear, **int8**
//     asymmetric, and every reader of the tensor, float ones included, reads
//     that DequantizeLinear (`_add_qdq_pair_for_activation`). A constant
//     weight is int8 symmetric per channel: axis 1 of a MatMul's `[K, N]`,
//     axis 0 of a Gemm's with `transB` (else 1). A Gemm's constant bias is
//     int32 at `x_scale * w_scale[n]`, with the weight-scale raise. Nothing
//     folds into a MatMul's result. Not with int8 sections.
//
// A shape set (one body per specialization) is quantized body by body from
// the one ranges file, whose fingerprint names the body calibration ran at;
// the int8 weights are shared between bodies, as the float ones are.
//
// Sections (agent-docs/device-placement-design.md, contract 2 and Phase 3):
// with `rocket.quantize_sections` on the module (RocketSections.h), only the
// ONNX nodes it names are quantized; every other node is planned exactly as
// `--quantize-exclude` plans it, so a section boundary is where an excluded
// node meets a quantized one. The scope is in the fingerprint. Each
// conversion a boundary needs goes on its consumer's side: the
// QuantizeLinear of a float tensor an int8 op reads carries that reader's
// location, and an int8 result read from another section is dequantized
// once per reading section, carrying that section's first reader's
// location. Locations are what places an op in a section, so the bytes do
// not depend on pass order. A module with no such attribute is quantized
// whole, exactly as before.
//
// Two behaviours are reproduced on purpose because the gated reference
// numbers (agent-docs/accuracy-gate-imagenet.md) were measured with them:
//
//   * The bias of a convolution that reads a shared MaxPool output is
//     quantized against the pool output's *own* calibrated scale, and
//     dequantized with the shared one. ORT computes the bias before the
//     script rewrites the pool's scale initializer in place.
//   * ORT raises a weight channel's scale when the int32 bias would overflow
//     (`_adjust_weight_scale_for_int32_bias`) and requantizes that channel;
//     per-tensor, it raises the one scale against the bias's absmax and
//     requantizes the whole weight.
//
// The scale math is ORT's `compute_scale_zp` / `quantize_nparray` /
// `quantize_bias_static_impl`, dtypes included: ranges and weight codes in
// float32, the scale and zero point in float64 with round-half-to-even,
// stored as float32.

#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "RocketPasses.h"
#include "RocketSections.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/Pass/Pass.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"

namespace mlir::iree_compiler::IREE::HAL {

namespace Torch = mlir::torch::Torch;

namespace {

//===----------------------------------------------------------------------===//
// ONNX op helpers
//===----------------------------------------------------------------------===//

// "Conv" for `torch.operator "onnx.Conv"`, empty for anything else.
StringRef onnxKind(Operation *op) {
  auto operatorOp = dyn_cast<Torch::OperatorOp>(op);
  if (!operatorOp) {
    return {};
  }
  StringRef name = operatorOp.getName();
  if (!name.consume_front("onnx.")) {
    return {};
  }
  return name;
}

bool isOnnx(Operation *op, StringRef kind) {
  return op && onnxKind(op) == kind;
}

// The ONNX node name the importer attached as a location, if any.
std::string nodeName(Operation *op) {
  Location loc = op->getLoc();
  if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location inner : fused.getLocations()) {
      if (auto name = dyn_cast<NameLoc>(inner)) {
        return name.getName().str();
      }
    }
  }
  if (auto name = dyn_cast<NameLoc>(loc)) {
    return name.getName().str();
  }
  return {};
}

std::string typeString(Type type) {
  std::string text;
  llvm::raw_string_ostream os(text);
  type.print(os);
  return text;
}

// The constant an ONNX operand is, or nullptr: an `onnx.Constant`'s
// `torch.onnx.value`, or a `torch.vtensor.literal`.
ElementsAttr constantValue(Value value) {
  Operation *def = value.getDefiningOp();
  if (!def) {
    return {};
  }
  if (isOnnx(def, "Constant")) {
    return def->getAttrOfType<ElementsAttr>("torch.onnx.value");
  }
  if (auto literal = dyn_cast<Torch::ValueTensorLiteralOp>(def)) {
    return dyn_cast<ElementsAttr>(literal.getValue());
  }
  return {};
}

// A float32 constant's elements, row-major. nullopt when |value| is not a
// float32 constant or its resource blob is not loaded.
std::optional<SmallVector<float>> readF32(Value value) {
  ElementsAttr attr = constantValue(value);
  if (!attr || !attr.getElementType().isF32()) {
    return std::nullopt;
  }
  if (auto resource = dyn_cast<DenseF32ResourceElementsAttr>(attr)) {
    std::optional<ArrayRef<float>> data = resource.tryGetAsArrayRef();
    if (!data) {
      return std::nullopt;
    }
    return SmallVector<float>(data->begin(), data->end());
  }
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    SmallVector<float> values;
    values.reserve(dense.getNumElements());
    for (float v : dense.getValues<float>()) {
      values.push_back(v);
    }
    return values;
  }
  return std::nullopt;
}

bool isNone(Value value) {
  return value.getDefiningOp<Torch::ConstantNoneOp>() != nullptr;
}

// One bound of an `onnx.Clip`, as the script's `unfoldable_activations`
// reads it: +-inf when absent, nullopt when not a constant.
std::optional<float> clipBound(Operation *clip, unsigned slot, StringRef attr) {
  if (auto floatAttr = clip->getAttrOfType<FloatAttr>(
          (Twine("torch.onnx.") + attr).str())) {  // opset < 11
    return static_cast<float>(floatAttr.getValueAsDouble());
  }
  if (clip->getNumOperands() <= slot || isNone(clip->getOperand(slot))) {
    return attr == "min" ? -std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::infinity();
  }
  std::optional<SmallVector<float>> values = readF32(clip->getOperand(slot));
  if (!values || values->size() != 1) {
    return std::nullopt;
  }
  return (*values)[0];
}

int64_t intAttrOr(Operation *op, StringRef name, int64_t fallback) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(name)) {
    return attr.getValue().getSExtValue();
  }
  return fallback;
}

// A conv whose ONNX `pads` differ between the begin and end of an axis
// (TF-style SAME padding at stride 2, or an even kernel). torch-mlir's
// QLinearConv lowering segfaults on these: its padding helper picks the pad
// value by `isa<IntegerType>` / `isa<FloatType>` on a quantized dtype, which
// is neither, and builds an aten.pad with a null operand (still so on IREE
// 3.14). The QDQ spelling imports as a float onnx.Conv and is unaffected.
bool hasAsymmetricPads(Operation *conv) {
  auto pads = conv->getAttrOfType<ArrayAttr>("torch.onnx.pads");
  if (!pads || pads.size() % 2 != 0) {
    return false;
  }
  size_t half = pads.size() / 2;
  for (size_t i = 0; i < half; ++i) {
    auto begin = dyn_cast<IntegerAttr>(pads[i]);
    auto end = dyn_cast<IntegerAttr>(pads[i + half]);
    if (!begin || !end || begin.getValue() != end.getValue()) {
      return true;
    }
  }
  return false;
}

double floatAttrOr(Operation *op, StringRef name, double fallback) {
  if (auto attr = op->getAttrOfType<FloatAttr>(name)) {
    return attr.getValueAsDouble();
  }
  return fallback;
}

//===----------------------------------------------------------------------===//
// Scale math: ORT 1.28 quant_utils.py, verbatim in its dtypes
//===----------------------------------------------------------------------===//

struct ActivationParams {
  float scale = 1.0f;
  // uint8 in [0, 255], or int8 in [-128, 127] when |isSigned|.
  int32_t zeroPoint = 0;
  bool isSigned = false;
};

// compute_scale_zp(rmin, rmax, qmin, qmin + 255, symmetric=False) on float32
// ranges: qmin 0 (uint8, the CNN path) or -128 (int8, --quantize-matmul).
ActivationParams activationParams(float low, float high, bool isSigned) {
  double qmin = isSigned ? -128.0 : 0.0;
  float rmin = std::min(low, 0.0f);
  float rmax = std::max(high, 0.0f);
  // `rmax - rmin` is a float32 subtraction (both are float32 arrays), and
  // only then widened: dr = numpy.array(rmax - rmin, dtype=float64).
  double range = static_cast<double>(rmax - rmin);
  double scale = range / 255.0;
  if (scale < static_cast<double>(std::numeric_limits<float>::min())) {
    return {1.0f, 0, isSigned};
  }
  // numpy.round is round-half-to-even; nearbyint under the default rounding
  // mode is the same. `qmin - rmin / scale` is float64 (an integer array
  // minus a float64 quotient).
  double zeroPoint = std::nearbyint(qmin - static_cast<double>(rmin) / scale);
  zeroPoint = std::min(qmin + 255.0, std::max(qmin, zeroPoint));
  return {static_cast<float>(scale), static_cast<int32_t>(zeroPoint), isSigned};
}

// compute_scale_zp(rmin, rmax, -127, 127, symmetric=True) over |data|, the
// int8 weight scale (zero point 0).
float symmetricWeightScale(ArrayRef<float> data) {
  float rmin = 0.0f;
  float rmax = 0.0f;
  if (!data.empty()) {
    rmin = rmax = data.front();
    for (float v : data) {
      rmin = std::min(rmin, v);
      rmax = std::max(rmax, v);
    }
  }
  rmin = std::min(rmin, 0.0f);
  rmax = std::max(rmax, 0.0f);
  float absmax = std::max(std::fabs(rmin), std::fabs(rmax));
  double range = static_cast<double>(absmax - (-absmax));
  double scale = range / 254.0;
  if (scale < static_cast<double>(std::numeric_limits<float>::min())) {
    return 1.0f;
  }
  return static_cast<float>(scale);
}

// quantize_nparray(INT8, x, scale, 0): a float32 division, rounded half to
// even, clipped to the full int8 range.
int8_t quantizeWeight(float value, float scale) {
  float q = std::nearbyint(value / scale) + 0.0f;
  q = std::min(127.0f, std::max(-128.0f, q));
  return static_cast<int8_t>(q);
}

// quantize_bias_static_impl: float64 division by the float32 bias scale.
int32_t quantizeBias(float bias, float biasScale) {
  double q = std::nearbyint(static_cast<double>(bias) /
                            static_cast<double>(biasScale));
  q = std::min(
      static_cast<double>(std::numeric_limits<int32_t>::max()),
      std::max(static_cast<double>(std::numeric_limits<int32_t>::min()), q));
  return static_cast<int32_t>(q);
}

// adjust_single_weight_scale_if_needed: the weight scale that keeps the
// int32 bias in range, or nullopt when |weightScale| already does.
std::optional<float> adjustedWeightScale(float bias, float inputScale,
                                         float weightScale) {
  // numpy float32 throughout until the division by the float64 qrange.
  float absmax = std::fabs(bias);
  float doubled = 2.0f * absmax;
  float padded = 1.0001f * doubled;
  double qrange = 2147483647.0 - (-2147483647.0);
  double smallest = static_cast<double>(padded) / qrange;
  double candidate =
      static_cast<double>(inputScale) * static_cast<double>(weightScale);
  if (candidate < smallest && candidate > 0.0) {
    double ratio = smallest / candidate;
    return static_cast<float>(static_cast<double>(weightScale) * ratio);
  }
  return std::nullopt;
}

// The per-tensor branch of _adjust_weight_scale_for_int32_bias: the one
// weight scale that keeps every int32 bias code in range, or nullopt when
// |weightScale| already does. Unlike the per-channel branch this is float64
// from the start: `np.minimum(bias.min(), np.array(0, dtype=np.float64))`
// widens the range before the epsilon is applied.
std::optional<float> adjustedTensorWeightScale(ArrayRef<float> bias,
                                               float inputScale,
                                               float weightScale) {
  if (bias.empty()) {
    return std::nullopt;
  }
  float low = bias.front();
  float high = bias.front();
  for (float v : bias) {
    low = std::min(low, v);
    high = std::max(high, v);
  }
  double rmin = std::min(static_cast<double>(low), 0.0);
  double rmax = std::max(static_cast<double>(high), 0.0);
  double absmax = std::max(std::fabs(rmin), std::fabs(rmax));
  double qrange = 2147483647.0 - (-2147483647.0);
  double smallest = 1.0001 * (2.0 * absmax) / qrange;
  double candidate =
      static_cast<double>(inputScale) * static_cast<double>(weightScale);
  if (candidate < smallest && candidate > 0.0) {
    double ratio = smallest / candidate;
    return static_cast<float>(static_cast<double>(weightScale) * ratio);
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// The plan: what gets quantized, decided without any range
//===----------------------------------------------------------------------===//

// The part of the model `rocket.quantize_sections` asks to quantize, or the
// whole model when the module has no such attribute.
struct Scope {
  // Node -> the device of its int8 section; null for the whole model.
  DictionaryAttr nodes;
  // `rocket.sections`: node -> device, for every node a rule placed.
  DictionaryAttr placed;

  bool active() const { return static_cast<bool>(nodes); }

  bool contains(Operation *op) const {
    if (!nodes) {
      return true;
    }
    std::string name = nodeName(op);
    return !name.empty() && nodes.get(name);
  }

  // Which section |op| is in, as far as conversions go: its device and
  // whether it is int8. Two ops with the same key need no conversion
  // between them placed on either side.
  std::string sectionKey(Operation *op) const {
    if (!op) {
      return "input";
    }
    std::string name = nodeName(op);
    StringRef device = "default";
    if (auto inScope = nodes ? dyn_cast_or_null<StringAttr>(nodes.get(name))
                             : StringAttr()) {
      return (inScope.getValue() + "/int8").str();
    }
    if (placed) {
      if (auto onDevice = dyn_cast_or_null<StringAttr>(placed.get(name))) {
        device = onDevice.getValue();
      }
    }
    return (device + "/float").str();
  }
};

// The module's scope, refusing a section on a device without int8.
FailureOr<Scope> readScope(ModuleOp module) {
  Scope scope;
  Attribute attr = module->getAttr(kRocketQuantizeSectionsAttrName);
  if (!attr) {
    return scope;
  }
  auto nodes = dyn_cast<DictionaryAttr>(attr);
  if (!nodes) {
    return module.emitError()
           << "rocket-quantize: " << kRocketQuantizeSectionsAttrName
           << " must be a dictionary from ONNX node name to device";
  }
  for (NamedAttribute entry : nodes) {
    auto device = dyn_cast<StringAttr>(entry.getValue());
    if (!device) {
      return module.emitError()
             << "rocket-quantize: " << kRocketQuantizeSectionsAttrName
             << " entry '" << entry.getName().getValue()
             << "' is not a device name";
    }
    if (device.getValue() == "gpu") {
      return module.emitError()
             << "rocket-quantize: ONNX node '" << entry.getName().getValue()
             << "' is in an int8 section on the gpu, and the GPU is "
                "float-only (device-placement-design.md, contract 2)";
    }
    if (device.getValue() != "npu" && device.getValue() != "cpu" &&
        device.getValue() != "default") {
      return module.emitError()
             << "rocket-quantize: ONNX node '" << entry.getName().getValue()
             << "' is in an int8 section on unknown device '"
             << device.getValue() << "' (npu, cpu or default)";
    }
  }
  scope.nodes = nodes;
  scope.placed = module->getAttrOfType<DictionaryAttr>(kRocketSectionsAttrName);
  return scope;
}

// One activation quantization (a scale and a zero point).
struct Param {
  // The tap whose range this is calibrated from.
  int tap = -1;
  // MaxPool sharing: the Q/DQ pair uses params[sharedFrom]'s values, while
  // a bias reading this tensor is still quantized against |tap|'s own scale.
  int sharedFrom = -1;
  // int8 codes (--quantize-matmul) rather than uint8.
  bool isSigned = false;
};

struct QuantizedInput {
  Value value;
  unsigned operand = 0;
};

struct Decision {
  enum class Kind {
    Conv,
    Add,
    GlobalAveragePool,
    Flatten,
    Gemm,
    // --quantize-matmul: a MatMul or Gemm with a constant weight, and a
    // MatMul of two activations.
    QdqWeighted,
    QdqActivations
  };
  Decision(Kind kind, Operation *op) : kind(kind), op(op) {}
  Kind kind;
  Operation *op;
  SmallVector<QuantizedInput> inputs;
  // Param of the quantized result (Gemm: of the product).
  int outParam = -1;
  // A Relu/Clip folded into this op's result.
  Operation *folded = nullptr;
};

struct ReportLine {
  std::string key;   // "Conv:3:result0" or "Relu:5"
  std::string name;  // ONNX node name, when the import kept it
  int tap = -1;
  int param = -1;
  std::string verdict;  // "quantized" / "float"
  std::string reason;
  // The op a "float" line is about.
  Operation *op = nullptr;
};

struct Plan {
  SmallVector<QuantTap> taps;
  SmallVector<Param> params;
  SmallVector<Decision> decisions;
  // Float tensors a QuantizeLinear is inserted for, in creation order.
  llvm::MapVector<Value, int> quantizers;
  // Results of quantized ops (and the folded activations aliasing them).
  llvm::MapVector<Value, int> produced;
  llvm::DenseSet<Operation *> foldedActivations;
  // --quantize-residual-skip: (Add, operand index).
  SmallVector<std::pair<Operation *, unsigned>> skipOperands;
  SmallVector<ReportLine> report;
  std::string fingerprint;
  std::string optionsKey;
  // QuantizeOptions::perTensor. Not in |optionsKey|: it changes no tap.
  bool perTensor = false;
  func::FuncOp function;
  Scope scope;
  // Section mode: MaxPool ops whose output shares its input's quantization.
  llvm::DenseSet<Operation *> sharedPools;
};

std::string optionsKey(const QuantizeOptions &options) {
  std::string key = "residual_skip=";
  key += options.residualSkip ? "1" : "0";
  key += ",classifier=";
  key += options.classifier ? "1" : "0";
  key += ",exclude=";
  for (auto [i, name] : llvm::enumerate(options.exclude)) {
    key += (i ? ";" : "") + name;
  }
  // Only when on, so every fingerprint without it stays what it was.
  if (options.matmul) {
    key += ",matmul=1";
  }
  return key;
}

class Planner {
 public:
  Planner(func::FuncOp function, const QuantizeOptions &options,
          const Scope &scope)
      : function(function), options(options), scope(scope) {}

  FailureOr<Plan> run() {
    plan.function = function;
    plan.scope = scope;
    plan.optionsKey = optionsKey(options);
    plan.perTensor = options.perTensor;
    Block &body = function.getBody().front();
    for (Operation &op : body) {
      StringRef kind = onnxKind(&op);
      if (!kind.empty()) {
        ordinals[&op] = counts[kind]++;
      }
    }
    for (Operation &op : body) {
      StringRef kind = onnxKind(&op);
      if (kind == "Conv") {
        planConv(&op);
      } else if (kind == "Relu" || kind == "Clip") {
        planActivation(&op);
      } else if (kind == "MaxPool") {
        if (quantized(op.getOperand(0)) && scope.contains(&op)) {
          poolShare[op.getResult(0)] = paramOf(op.getOperand(0));
          plan.sharedPools.insert(&op);
        }
      } else if (kind == "Add") {
        planAdd(&op);
      } else if (kind == "GlobalAveragePool") {
        if (options.classifier && quantized(op.getOperand(0)) &&
            skipReason(&op).empty()) {
          Decision d{Decision::Kind::GlobalAveragePool, &op};
          d.inputs.push_back({op.getOperand(0), 0});
          d.outParam = newParam(newTap(&op, "result0", op.getResult(0)));
          plan.produced[op.getResult(0)] = d.outParam;
          plan.decisions.push_back(std::move(d));
        }
      } else if (kind == "Flatten") {
        if (options.classifier && quantized(op.getOperand(0)) &&
            skipReason(&op).empty()) {
          // Direct8BitOp: the codes pass through with the input's
          // quantization.
          Decision d{Decision::Kind::Flatten, &op};
          d.inputs.push_back({op.getOperand(0), 0});
          d.outParam = paramOf(op.getOperand(0));
          plan.produced[op.getResult(0)] = d.outParam;
          plan.decisions.push_back(std::move(d));
        }
      } else if (kind == "Gemm") {
        planGemm(&op);
      } else if (kind == "MatMul" && options.matmul) {
        planMatMul(&op);
      }
    }
    plan.fingerprint = fingerprint();
    return std::move(plan);
  }

 private:
  std::string key(Operation *op) const {
    return (onnxKind(op) + ":" + Twine(ordinals.lookup(op))).str();
  }

  bool excluded(Operation *op) const {
    std::string k = key(op);
    std::string name = nodeName(op);
    for (const std::string &entry : options.exclude) {
      if (entry == k || (!name.empty() && entry == name)) {
        return true;
      }
    }
    return false;
  }

  // Why |op| is left float before anything else is asked of it: named by
  // --quantize-exclude, or outside every int8 section. Empty when neither.
  std::string skipReason(Operation *op) const {
    if (excluded(op)) {
      return "--quantize-exclude";
    }
    if (!scope.contains(op)) {
      return "outside the int8 sections (--place)";
    }
    return {};
  }

  bool quantized(Value v) const {
    return plan.produced.count(v) || plan.quantizers.count(v);
  }

  int paramOf(Value v) const {
    auto it = plan.produced.find(v);
    if (it != plan.produced.end()) {
      return it->second;
    }
    return plan.quantizers.lookup(v);
  }

  int newTap(Operation *owner, StringRef slot, Value value) {
    QuantTap tap;
    tap.index = plan.taps.size();
    tap.op = onnxKind(owner).str();
    tap.ordinal = ordinals.lookup(owner);
    tap.slot = slot.str();
    tap.value = value;
    tap.owner = owner;
    tap.name = nodeName(owner);
    plan.taps.push_back(std::move(tap));
    return plan.taps.size() - 1;
  }

  int newParam(int tap, int sharedFrom = -1, bool isSigned = false) {
    plan.params.push_back({tap, sharedFrom, isSigned});
    int param = plan.params.size() - 1;
    const QuantTap &t = plan.taps[tap];
    ReportLine line;
    line.key = t.op + ":" + std::to_string(t.ordinal) + ":" + t.slot;
    line.name = t.name;
    line.tap = tap;
    line.param = param;
    line.verdict = "quantized";
    if (sharedFrom >= 0) {
      line.reason = "MaxPool output: shares its input's scale and zero point";
    }
    plan.report.push_back(std::move(line));
    return param;
  }

  void reportFloat(Operation *op, StringRef reason) {
    ReportLine line;
    line.key = key(op);
    line.name = nodeName(op);
    line.verdict = "float";
    line.reason = reason.str();
    line.op = op;
    plan.report.push_back(std::move(line));
  }

  // Quantizes operand |index| of |op| for a quantized reader: reuses the
  // tensor's codes when it has them, else plans its QuantizeLinear.
  QuantizedInput quantizeInput(Operation *op, unsigned index,
                               bool isSigned = false) {
    Value v = op->getOperand(index);
    if (!quantized(v)) {
      int tap = newTap(op, ("input" + Twine(index)).str(), v);
      auto share = poolShare.find(v);
      plan.quantizers[v] = newParam(
          tap, share == poolShare.end() ? -1 : share->second, isSigned);
    }
    return {v, index};
  }

  // Whether |v| is already quantized with the other signedness: a tensor
  // gets one Q/DQ pair, so a uint8 (CNN) and an int8 (--quantize-matmul)
  // reader cannot share it.
  bool signednessConflict(Value v, bool isSigned) const {
    return quantized(v) && plan.params[paramOf(v)].isSigned != isSigned;
  }

  // A float32 activation operand, as --quantize-matmul quantizes one.
  static bool floatActivation(Value v) {
    auto type = dyn_cast<Torch::ValueTensorType>(v.getType());
    return type && type.hasDtype() && type.getDtype().isF32() &&
           !constantValue(v);
  }

  // A float32 2-D constant weight.
  static bool floatWeight2d(Value v) {
    auto type = dyn_cast<Torch::ValueTensorType>(v.getType());
    ElementsAttr weight = constantValue(v);
    return weight && weight.getElementType().isF32() && type &&
           type.hasSizes() && type.getSizes().size() == 2;
  }

  // --quantize-matmul's result: its own range, int8, nothing folded (ORT's
  // QDQ quantizer folds no activation into a MatMul or Gemm).
  int signedResult(Operation *op) {
    int param = newParam(newTap(op, "result0", op->getResult(0)), -1, true);
    plan.produced[op->getResult(0)] = param;
    return param;
  }

  // ORT's QDQMatMul: a constant `[K, N]` weight per channel on axis 1, or
  // two activations; every activation input and the output int8.
  void planMatMul(Operation *op) {
    if (std::string reason = skipReason(op); !reason.empty()) {
      reportFloat(op, reason);
      return;
    }
    if (plan.scope.active()) {
      reportFloat(op, "--quantize-matmul does not take int8 sections yet");
      return;
    }
    Value a = op->getOperand(0);
    Value b = op->getOperand(1);
    auto resultType =
        dyn_cast<Torch::ValueTensorType>(op->getResult(0).getType());
    if (!resultType || !resultType.hasDtype() ||
        !resultType.getDtype().isF32() || !floatActivation(a) ||
        !(floatActivation(b) || floatWeight2d(b))) {
      reportFloat(op, "not a float32 activation times a float32 activation "
                      "or 2-D constant weight");
      return;
    }
    bool weighted = !floatActivation(b);
    if (signednessConflict(a, true) ||
        (!weighted && signednessConflict(b, true))) {
      reportFloat(op, "an input is already quantized as uint8 for a "
                      "convolution");
      return;
    }
    Decision d{weighted ? Decision::Kind::QdqWeighted
                        : Decision::Kind::QdqActivations,
               op};
    d.inputs.push_back(quantizeInput(op, 0, true));
    if (!weighted) {
      d.inputs.push_back(quantizeInput(op, 1, true));
    }
    d.outParam = signedResult(op);
    plan.decisions.push_back(std::move(d));
  }

  // ORT's QDQGemm: input 0 and the output int8, the weight per channel, a
  // constant bias int32.
  void planQdqGemm(Operation *op) {
    if (std::string reason = skipReason(op); !reason.empty()) {
      reportFloat(op, reason);
      return;
    }
    if (plan.scope.active()) {
      reportFloat(op, "--quantize-matmul does not take int8 sections yet");
      return;
    }
    if (!plainGemm(op) || !floatActivation(op->getOperand(0))) {
      reportFloat(op, "not alpha = beta = 1, no transA, a float32 input, a "
                      "constant 2-D weight and 1-D bias");
      return;
    }
    if (signednessConflict(op->getOperand(0), true)) {
      reportFloat(op, "its input is already quantized as uint8 for a "
                      "convolution");
      return;
    }
    Decision d{Decision::Kind::QdqWeighted, op};
    d.inputs.push_back(quantizeInput(op, 0, true));
    d.outParam = signedResult(op);
    plan.decisions.push_back(std::move(d));
  }

  // Why the Relu/Clip reading |v| cannot fold into |v|'s producer, or empty
  // when it can. Mirrors ORT's adjust_tensor_ranges plus the script's
  // unfoldable_activations.
  std::string unfoldable(Operation *act) const {
    if (std::string reason = skipReason(act); !reason.empty()) {
      return reason;
    }
    if (!act->getOperand(0).hasOneUse()) {
      return "its input has other consumers";
    }
    if (isOnnx(act, "Clip")) {
      std::optional<float> low = clipBound(act, 1, "min");
      std::optional<float> high = clipBound(act, 2, "max");
      if (!low || !high) {
        return "clamp bound not constant";
      }
      if (*low > 0.0f || *high < 0.0f) {
        return "range excludes 0";
      }
    }
    return {};
  }

  // The Relu/Clip that folds into the op producing |v|, if any.
  Operation *foldableActivation(Value v) const {
    if (!v.hasOneUse()) {
      return nullptr;
    }
    Operation *user = *v.getUsers().begin();
    if (!isOnnx(user, "Relu") && !isOnnx(user, "Clip")) {
      return nullptr;
    }
    return unfoldable(user).empty() ? user : nullptr;
  }

  // The result param of a quantized op whose float result is |v|: the
  // folded activation's range when one folds, else |v|'s own.
  int resultParam(Operation *op, Value v, Decision &d) {
    if (Operation *act = foldableActivation(v)) {
      d.folded = act;
      int param = newParam(newTap(act, "result0", act->getResult(0)));
      plan.foldedActivations.insert(act);
      plan.produced[v] = param;
      plan.produced[act->getResult(0)] = param;
      return param;
    }
    int param = newParam(newTap(op, "result0", v));
    plan.produced[v] = param;
    return param;
  }

  void planConv(Operation *op) {
    if (std::string reason = skipReason(op); !reason.empty()) {
      reportFloat(op, reason);
      return;
    }
    auto weightType =
        dyn_cast<Torch::ValueTensorType>(op->getOperand(1).getType());
    auto resultType =
        dyn_cast<Torch::ValueTensorType>(op->getResult(0).getType());
    ElementsAttr weight = constantValue(op->getOperand(1));
    if (!weightType || !weightType.hasSizes() || !resultType ||
        !resultType.hasDtype() || !resultType.getDtype().isF32() || !weight ||
        !weight.getElementType().isF32() || weightType.getSizes().size() < 3) {
      reportFloat(op, "weight is not a float32 constant");
      return;
    }
    if (op->getNumOperands() > 2 && !isNone(op->getOperand(2))) {
      ElementsAttr bias = constantValue(op->getOperand(2));
      if (!bias || !bias.getElementType().isF32()) {
        reportFloat(op, "bias is not a float32 constant");
        return;
      }
    }
    Decision d{Decision::Kind::Conv, op};
    d.inputs.push_back(quantizeInput(op, 0));
    d.outParam = resultParam(op, op->getResult(0), d);
    plan.decisions.push_back(std::move(d));
  }

  void planActivation(Operation *op) {
    if (plan.foldedActivations.count(op)) {
      return;
    }
    Value input = op->getOperand(0);
    if (!plan.produced.count(input)) {
      return;  // a float op on a float tensor; nothing to decide
    }
    std::string reason = unfoldable(op);
    reportFloat(
        op, reason.empty() ? "its input's producer did not fold it" : reason);
  }

  // `classifier_pool_adds`: the Add whose ReLU only a GlobalAveragePool
  // reads, each edge single-consumer.
  bool isPoolAdd(Operation *add) const {
    if (!add->getResult(0).hasOneUse()) {
      return false;
    }
    Operation *relu = *add->getResult(0).getUsers().begin();
    if (!isOnnx(relu, "Relu") || !relu->getResult(0).hasOneUse()) {
      return false;
    }
    return isOnnx(*relu->getResult(0).getUsers().begin(), "GlobalAveragePool");
  }

  void planAdd(Operation *op) {
    if (options.classifier && isPoolAdd(op) && skipReason(op).empty()) {
      Decision d{Decision::Kind::Add, op};
      d.inputs.push_back(quantizeInput(op, 0));
      d.inputs.push_back(quantizeInput(op, 1));
      d.outParam = resultParam(op, op->getResult(0), d);
      plan.decisions.push_back(std::move(d));
      return;
    }
    if (!options.residualSkip || !scope.contains(op)) {
      return;
    }
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      if (!plan.produced.count(op->getOperand(i))) {
        plan.skipOperands.push_back({op, i});
      }
    }
  }

  // `split_gemms_for_quantization`'s plain classifier form.
  bool plainGemm(Operation *op) const {
    if (floatAttrOr(op, "torch.onnx.alpha", 1.0) != 1.0 ||
        floatAttrOr(op, "torch.onnx.beta", 1.0) != 1.0 ||
        intAttrOr(op, "torch.onnx.transA", 0) != 0) {
      return false;
    }
    auto weightType =
        dyn_cast<Torch::ValueTensorType>(op->getOperand(1).getType());
    ElementsAttr weight = constantValue(op->getOperand(1));
    if (!weight || !weight.getElementType().isF32() || !weightType ||
        !weightType.hasSizes() || weightType.getSizes().size() != 2) {
      return false;
    }
    if (op->getNumOperands() > 2 && !isNone(op->getOperand(2))) {
      ElementsAttr bias = constantValue(op->getOperand(2));
      if (!bias || !bias.getElementType().isF32() ||
          cast<ShapedType>(bias.getType()).getRank() != 1) {
        return false;
      }
    }
    return true;
  }

  void planGemm(Operation *op) {
    // --quantize-matmul takes every Gemm, unless --quantize-classifier's
    // tail already holds its input as uint8 codes.
    if (options.matmul &&
        !(options.classifier && quantized(op->getOperand(0)) &&
          !plan.params[paramOf(op->getOperand(0))].isSigned)) {
      planQdqGemm(op);
      return;
    }
    if (!options.classifier) {
      return;
    }
    if (std::string reason = skipReason(op); !reason.empty()) {
      reportFloat(op, reason);
      return;
    }
    if (!plainGemm(op)) {
      reportFloat(op,
                  "not the plain classifier form (alpha = beta = 1, no "
                  "transA, constant 2-D weight and 1-D bias)");
      return;
    }
    Decision d{Decision::Kind::Gemm, op};
    d.inputs.push_back(quantizeInput(op, 0));
    d.outParam = newParam(newTap(op, "product", op->getResult(0)));
    plan.decisions.push_back(std::move(d));
  }

  // FNV-1a over the options and each tap's key, operand type and the tapped
  // op's result types: a ranges file from a different import, or for
  // different options, cannot quietly mis-assign scales.
  std::string fingerprint() const {
    uint64_t hash = 0xcbf29ce484222325ULL;
    auto mix = [&](StringRef text) {
      for (unsigned char c : text) {
        hash ^= c;
        hash *= 0x100000001b3ULL;
      }
      hash ^= 0xff;
      hash *= 0x100000001b3ULL;
    };
    mix("rocket-quantize-taps v1");
    mix(plan.optionsKey);
    // The sections, by node: a ranges file calibrated for other sections is
    // refused even where the taps happen to agree. Not their devices, which
    // move no tap, so one file serves an NPU and a CPU build of a section.
    if (scope.active()) {
      mix("sections");
      for (NamedAttribute entry : scope.nodes) {
        mix(entry.getName().getValue());
      }
    }
    for (const QuantTap &tap : plan.taps) {
      mix(tap.op);
      mix(std::to_string(tap.ordinal));
      mix(tap.slot);
      mix(typeString(tap.value.getType()));
      for (Type type : tap.owner->getResultTypes()) {
        mix(typeString(type));
      }
    }
    std::string text;
    llvm::raw_string_ostream(text) << llvm::format_hex_no_prefix(hash, 16);
    return text;
  }

  func::FuncOp function;
  const QuantizeOptions &options;
  const Scope &scope;
  Plan plan;
  llvm::DenseMap<Operation *, unsigned> ordinals;
  llvm::StringMap<unsigned> counts;
  llvm::DenseMap<Value, int> poolShare;
};

// The functions holding ONNX ops: one for a plain import, one per body for
// a shape set (`import_onnx.py --dim NAME=V1,V2`, one `@main_graph$<tag>`
// per specialization).
FailureOr<SmallVector<func::FuncOp>> onnxFunctions(ModuleOp module) {
  SmallVector<func::FuncOp> found;
  for (auto function : module.getOps<func::FuncOp>()) {
    if (function.isExternal()) {
      continue;
    }
    bool hasOnnx = false;
    function.walk([&](Operation *op) {
      if (!onnxKind(op).empty()) {
        hasOnnx = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (!hasOnnx) {
      continue;
    }
    if (!function.getBody().hasOneBlock()) {
      return function.emitError() << "rocket-quantize: expected a single block";
    }
    found.push_back(function);
  }
  if (found.empty()) {
    return module.emitError()
           << "rocket-quantize: no torch.operator \"onnx.*\" ops in the "
              "module; quantize the import of an ONNX model";
  }
  return found;
}

// The plan for a single-body module. The tap list belongs to one shape, the
// one calibration ran at, so a shape set is refused here: list the taps of
// that shape's own import (`<stem>.shapes/<tag>/<stem>.mlir`).
FailureOr<Plan> buildPlan(ModuleOp module, const QuantizeOptions &options) {
  FailureOr<Scope> scope = readScope(module);
  if (failed(scope)) {
    return failure();
  }
  FailureOr<SmallVector<func::FuncOp>> functions = onnxFunctions(module);
  if (failed(functions)) {
    return failure();
  }
  if (functions->size() != 1) {
    return module.emitError()
           << "rocket-quantize-taps: " << functions->size()
           << " functions hold ONNX ops (a shape set); list the taps of the "
              "single-shape import calibration runs on (import_onnx.py keeps "
              "each one as <stem>.shapes/<tag>/<stem>.mlir)";
  }
  return Planner(functions->front(), options, *scope).run();
}

// One plan per body; rocket-quantize quantizes every body of a shape set
// from the same ranges.
FailureOr<SmallVector<Plan, 1>> buildPlans(ModuleOp module,
                                           const QuantizeOptions &options) {
  FailureOr<Scope> scope = readScope(module);
  if (failed(scope)) {
    return failure();
  }
  FailureOr<SmallVector<func::FuncOp>> functions = onnxFunctions(module);
  if (failed(functions)) {
    return failure();
  }
  SmallVector<Plan, 1> plans;
  for (func::FuncOp function : *functions) {
    FailureOr<Plan> plan = Planner(function, options, *scope).run();
    if (failed(plan)) {
      return failure();
    }
    plans.push_back(std::move(*plan));
  }
  return plans;
}

llvm::json::Value tapsJson(const Plan &plan, const QuantizeOptions &options) {
  llvm::json::Array taps;
  for (const QuantTap &tap : plan.taps) {
    llvm::json::Array shape;
    std::string dtype;
    if (auto type = dyn_cast<Torch::ValueTensorType>(tap.value.getType())) {
      if (type.hasSizes()) {
        for (int64_t d : type.getSizes()) {
          shape.push_back(d);
        }
      }
      if (type.hasDtype()) {
        dtype = typeString(type.getDtype());
      }
    }
    taps.push_back(llvm::json::Object{
        {"index", static_cast<int64_t>(tap.index)},
        {"op", tap.op},
        {"ordinal", static_cast<int64_t>(tap.ordinal)},
        {"slot", tap.slot},
        {"shape", std::move(shape)},
        {"dtype", dtype},
        {"name", tap.name},
    });
  }
  llvm::json::Array exclude;
  for (const std::string &name : options.exclude) {
    exclude.push_back(name);
  }
  llvm::json::Object optionsJson{{"residual_skip", options.residualSkip},
                                 {"classifier", options.classifier},
                                 {"exclude", std::move(exclude)}};
  // Only when on, like the options key.
  if (options.matmul) {
    optionsJson["matmul"] = true;
  }
  return llvm::json::Object{
      {"version", 1},
      {"fingerprint", plan.fingerprint},
      {"options", std::move(optionsJson)},
      {"taps", std::move(taps)},
  };
}

//===----------------------------------------------------------------------===//
// Ranges
//===----------------------------------------------------------------------===//

struct Range {
  float min = 0.0f;
  float max = 0.0f;
};

// The element type of a tapped value: what must agree between the bodies of
// a shape set, whose extents differ.
std::string tapDtype(const QuantTap &tap) {
  auto type = dyn_cast<Torch::ValueTensorType>(tap.value.getType());
  return type && type.hasDtype() ? typeString(type.getDtype()) : std::string();
}

StringRef bodyName(const Plan &plan) {
  return func::FuncOp(plan.function).getSymName();
}

// The plan |path|'s fingerprint names, as an index into |plans|. For a shape
// set that is the body of the shape calibration ran at; every other body must
// have the same taps (op, ordinal, slot and element type; extents differ), and
// is quantized with the same ranges.
FailureOr<unsigned> matchPlan(ModuleOp module, StringRef path,
                              StringRef fingerprint, ArrayRef<Plan> plans) {
  std::optional<unsigned> matched;
  for (auto [i, plan] : llvm::enumerate(plans)) {
    if (plan.fingerprint == fingerprint) {
      matched = i;
      break;
    }
  }
  if (!matched) {
    InFlightDiagnostic diag = module.emitError();
    diag << "rocket-quantize: '" << path << "' was made for tap list "
         << (fingerprint.empty() ? StringRef("<none>") : fingerprint)
         << ", but this module and these options give ";
    for (auto [i, plan] : llvm::enumerate(plans)) {
      diag << (i ? ", " : "") << plan.fingerprint << " (" << plan.taps.size()
           << " taps"
           << (plans.size() > 1 ? (", @" + bodyName(plan)).str()
                                : std::string())
           << ")";
    }
    diag << ". The ranges belong to a different import of the model or to "
            "other --quantize-* options; regenerate them from this module's "
            "rocket-quantize-taps list.";
    return diag;
  }
  const Plan &reference = plans[*matched];
  for (const Plan &plan : plans) {
    bool same = plan.taps.size() == reference.taps.size();
    for (size_t t = 0; same && t < plan.taps.size(); ++t) {
      const QuantTap &a = plan.taps[t];
      const QuantTap &b = reference.taps[t];
      same = a.op == b.op && a.ordinal == b.ordinal && a.slot == b.slot &&
             tapDtype(a) == tapDtype(b);
    }
    if (!same) {
      return module.emitError()
             << "rocket-quantize: shape-set body @" << bodyName(plan) << " has "
             << plan.taps.size() << " taps that do not line up with @"
             << bodyName(reference) << "'s " << reference.taps.size()
             << ", which '" << path << "' was made for";
    }
  }
  return *matched;
}

FailureOr<SmallVector<Range>> readRanges(ModuleOp module, StringRef path,
                                         ArrayRef<Plan> plans,
                                         unsigned &matched) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    return module.emitError() << "rocket-quantize: cannot read ranges file '"
                              << path << "': " << buffer.getError().message();
  }
  llvm::Expected<llvm::json::Value> parsed =
      llvm::json::parse((*buffer)->getBuffer());
  if (!parsed) {
    return module.emitError()
           << "rocket-quantize: '" << path
           << "' is not JSON: " << llvm::toString(parsed.takeError());
  }
  const llvm::json::Object *root = parsed->getAsObject();
  if (!root || root->getInteger("version") != 1) {
    return module.emitError() << "rocket-quantize: '" << path
                              << "' is not a version-1 ranges file";
  }
  std::optional<StringRef> fingerprint = root->getString("fingerprint");
  FailureOr<unsigned> index =
      matchPlan(module, path, fingerprint ? *fingerprint : StringRef(), plans);
  if (failed(index)) {
    return failure();
  }
  matched = *index;
  const Plan &plan = plans[matched];
  const llvm::json::Array *taps = root->getArray("taps");
  if (!taps || taps->size() != plan.taps.size()) {
    return module.emitError()
           << "rocket-quantize: '" << path << "' has "
           << (taps ? taps->size() : 0) << " tap range(s), the module "
           << plan.taps.size();
  }
  SmallVector<Range> ranges(plan.taps.size());
  SmallVector<bool> seen(plan.taps.size(), false);
  for (const llvm::json::Value &entry : *taps) {
    const llvm::json::Object *tap = entry.getAsObject();
    std::optional<int64_t> index =
        tap ? tap->getInteger("index") : std::nullopt;
    std::optional<double> low = tap ? tap->getNumber("min") : std::nullopt;
    std::optional<double> high = tap ? tap->getNumber("max") : std::nullopt;
    if (!index || !low || !high || *index < 0 ||
        *index >= static_cast<int64_t>(plan.taps.size()) || seen[*index]) {
      return module.emitError() << "rocket-quantize: '" << path
                                << "': malformed or duplicate tap entry";
    }
    // The ranges are ORT's float32 min/max. A value that is not exactly a
    // float32 was not written by that pipeline.
    for (double v : {*low, *high}) {
      if (!std::isfinite(v) ||
          static_cast<double>(static_cast<float>(v)) != v) {
        return module.emitError()
               << "rocket-quantize: '" << path << "' tap " << *index << ": "
               << v << " is not a finite float32";
      }
    }
    seen[*index] = true;
    ranges[*index] = {static_cast<float>(*low), static_cast<float>(*high)};
  }
  return ranges;
}

//===----------------------------------------------------------------------===//
// Rewriting
//===----------------------------------------------------------------------===//

// Quantized weight blobs by name and bytes, shared by the bodies of a shape
// set: each body's conv N quantizes the same float weight with the same
// scales, so they name one resource and the weights are stored once, as the
// float bodies' shared dense_resource block is. Within one body every blob
// name is distinct, so nothing there is merged.
using BlobCache = std::map<std::string, ElementsAttr>;

class Rewriter {
 public:
  Rewriter(Plan &plan, ArrayRef<Range> ranges, BlobCache &blobs)
      : plan(plan),
        context(plan.function.getContext()),
        builder(context),
        blobs(blobs) {
    Block &body = plan.function.getBody().front();
    constantPoint = &body.front();
    for (const Param &param : plan.params) {
      const Range &range = ranges[param.tap];
      ownParams.push_back(
          activationParams(range.min, range.max, param.isSigned));
    }
    for (auto [index, param] : llvm::enumerate(plan.params)) {
      effectiveParams.push_back(param.sharedFrom >= 0
                                    ? ownParams[param.sharedFrom]
                                    : ownParams[index]);
    }
  }

  LogicalResult run() {
    for (auto [value, param] : plan.quantizers) {
      Location loc = quantizerLoc(value, param);
      // The scale and zero point first: they go in front of the function's
      // first op, so a QuantizeLinear of an argument goes there too, after
      // them (at the block's start it would precede them).
      paramConstants(param, loc);
      if (isa<BlockArgument>(value)) {
        builder.setInsertionPoint(constantPoint);
      } else {
        builder.setInsertionPointAfterValue(value);
      }
      qOf[value] = quantize(value, param, loc);
      // --quantize-matmul: one DequantizeLinear right after, and every reader
      // of the tensor reads it, as ORT's `_add_qdq_pair_for_activation`
      // rewires all of a quantized tensor's consumers.
      if (plan.params[param].isSigned) {
        Operation *q = qOf[value].getDefiningOp();
        builder.setInsertionPointAfter(q);
        Value dq = dequantize(qOf[value], param, value.getLoc());
        value.replaceAllUsesExcept(dq, q);
      }
    }
    for (Decision &d : plan.decisions) {
      LogicalResult result = success();
      switch (d.kind) {
        case Decision::Kind::Conv:
          result = rewriteConv(d);
          break;
        case Decision::Kind::Add:
        case Decision::Kind::GlobalAveragePool:
          rewriteFloatBetween(d);
          break;
        case Decision::Kind::Flatten:
          rewriteFlatten(d);
          break;
        case Decision::Kind::Gemm:
          result = rewriteGemm(d);
          break;
        case Decision::Kind::QdqWeighted:
          result = rewriteQdqWeighted(d);
          break;
        case Decision::Kind::QdqActivations:
          // The inputs already read their tensors' DequantizeLinear.
          finishResult(d, d.op->getResult(0));
          break;
      }
      if (failed(result)) {
        return failure();
      }
    }
    for (auto [add, index] : plan.skipOperands) {
      Value skip = add->getOperand(index);
      auto it = qOf.find(skip);
      if (it == qOf.end() || plan.produced.count(skip)) {
        continue;
      }
      Value &dq = skipDequantized[skip];
      if (!dq) {
        builder.setInsertionPointAfterValue(it->second);
        dq =
            dequantize(it->second, plan.quantizers.lookup(skip), skip.getLoc());
      }
      add->setOperand(index, dq);
      ++skipRewrites;
    }
    // Every float reader of a quantized op's result now reads it back
    // through one DequantizeLinear; with sections, one per reading section,
    // on that section's side.
    for (auto [value, param] : plan.produced) {
      Value q = qOf.lookup(value);
      // (section key, its readers), in first-use order.
      std::vector<std::pair<std::string, SmallVector<OpOperand *>>> floatUses;
      std::string own = plan.scope.sectionKey(value.getDefiningOp());
      for (OpOperand &use : value.getUses()) {
        if (use.getOwner() != q.getDefiningOp() &&
            !dead.count(use.getOwner())) {
          std::string key = plan.scope.active()
                                ? plan.scope.sectionKey(use.getOwner())
                                : own;
          auto it = llvm::find_if(
              floatUses, [&](const auto &group) { return group.first == key; });
          if (it == floatUses.end()) {
            floatUses.push_back({key, {}});
            it = std::prev(floatUses.end());
          }
          it->second.push_back(&use);
        }
      }
      for (auto &[key, uses] : floatUses) {
        builder.setInsertionPointAfterValue(q);
        Location loc =
            key == own ? value.getLoc() : uses.front()->getOwner()->getLoc();
        Value dq = dequantize(q, param, loc);
        for (OpOperand *use : uses) {
          use->set(dq);
        }
      }
    }
    for (Operation *op : dead) {
      op->dropAllUses();
    }
    for (Operation *op : dead) {
      op->erase();
    }
    // The float weights the quantized ones replaced.
    for (Operation &op : llvm::make_early_inc_range(
             plan.function.getBody().front().getOperations())) {
      if (isOnnx(&op, "Constant") && op.use_empty()) {
        op.erase();
      }
    }
    return success();
  }

  const ActivationParams &paramValues(int param) const {
    return effectiveParams[param];
  }
  unsigned skipped() const { return skipRewrites; }

 private:
  Type si(unsigned width) {
    return IntegerType::get(context, width, IntegerType::Signed);
  }
  Type ui(unsigned width) {
    return IntegerType::get(context, width, IntegerType::Unsigned);
  }

  Torch::ValueTensorType vtensor(ArrayRef<int64_t> shape, Type dtype) {
    return Torch::ValueTensorType::get(context, shape, dtype);
  }

  // `torch.operator "onnx.Constant"` at the top of the function, so it
  // dominates every use.
  Value constant(Location loc, ElementsAttr value) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(constantPoint);
    auto shaped = cast<ShapedType>(value.getType());
    auto op = Torch::OperatorOp::create(
        builder, loc,
        TypeRange{vtensor(shaped.getShape(), shaped.getElementType())},
        "onnx.Constant", ValueRange{}, 0);
    op->setAttr("torch.onnx.value", value);
    return op->getResult(0);
  }

  template <typename T>
  Value constantData(Location loc, ArrayRef<int64_t> shape, Type dtype,
                     ArrayRef<T> data, StringRef blobName) {
    auto type = RankedTensorType::get(shape, dtype);
    bool splat = !data.empty() &&
                 llvm::all_of(data, [&](T v) { return v == data.front(); });
    if (shape.empty() || splat) {
      Attribute element;
      if constexpr (std::is_floating_point_v<T>) {
        element = FloatAttr::get(dtype, static_cast<double>(data.front()));
      } else {
        element =
            IntegerAttr::get(dtype, APInt(cast<IntegerType>(dtype).getWidth(),
                                          static_cast<int64_t>(data.front()),
                                          /*isSigned=*/std::is_signed_v<T>));
      }
      return constant(loc, DenseElementsAttr::get(type, element));
    }
    ArrayRef<char> bytes(reinterpret_cast<const char *>(data.data()),
                         data.size() * sizeof(T));
    std::string key =
        (blobName + Twine('\0') + typeString(type) + Twine('\0')).str() +
        std::string(bytes.begin(), bytes.end());
    ElementsAttr &attr = blobs[key];
    if (!attr) {
      AsmResourceBlob blob =
          HeapAsmResourceBlob::allocateAndCopyWithAlign(bytes, alignof(T));
      attr = DenseResourceElementsAttr::get(type, blobName, std::move(blob));
    }
    return constant(loc, attr);
  }

  // The scale and zero point constants of activation |param|, made once.
  std::pair<Value, Value> paramConstants(int param, Location loc) {
    auto it = paramValuesCache.find(param);
    if (it != paramValuesCache.end()) {
      return it->second;
    }
    const ActivationParams &p = effectiveParams[param];
    Value scale = constantData<float>(loc, {}, Float32Type::get(context),
                                      ArrayRef<float>(p.scale), "");
    Value zero;
    if (p.isSigned) {
      int8_t z = static_cast<int8_t>(p.zeroPoint);
      zero = constantData<int8_t>(loc, {}, si(8), ArrayRef<int8_t>(z), "");
    } else {
      uint8_t z = static_cast<uint8_t>(p.zeroPoint);
      zero = constantData<uint8_t>(loc, {}, ui(8), ArrayRef<uint8_t>(z), "");
    }
    return paramValuesCache[param] = {scale, zero};
  }

  Value quantize(Value value, int param, Location loc) {
    auto type = cast<Torch::ValueTensorType>(value.getType());
    auto [scale, zero] = paramConstants(param, loc);
    Type codes = effectiveParams[param].isSigned ? si(8) : ui(8);
    return Torch::OperatorOp::create(
               builder, loc, TypeRange{vtensor(type.getSizes(), codes)},
               "onnx.QuantizeLinear", ValueRange{value, scale, zero}, 0)
        ->getResult(0);
  }

  Value dequantize(Value codes, int param, Location loc) {
    auto type = cast<Torch::ValueTensorType>(codes.getType());
    auto [scale, zero] = paramConstants(param, loc);
    return Torch::OperatorOp::create(
               builder, loc,
               TypeRange{vtensor(type.getSizes(), Float32Type::get(context))},
               "onnx.DequantizeLinear", ValueRange{codes, scale, zero}, 0)
        ->getResult(0);
  }

  // A DequantizeLinear of constant |codes| with scalar |scale| and |zero|.
  Value dequantizeWith(Value codes, Value scale, Value zero, Location loc) {
    auto type = cast<Torch::ValueTensorType>(codes.getType());
    return Torch::OperatorOp::create(
               builder, loc,
               TypeRange{vtensor(type.getSizes(), Float32Type::get(context))},
               "onnx.DequantizeLinear", ValueRange{codes, scale, zero}, 0)
        ->getResult(0);
  }

  Value dequantizeAxis0(Value codes, Value scale, Value zero, Location loc) {
    return dequantizeAxis(codes, scale, zero, loc, 0);
  }

  Value dequantizeAxis(Value codes, Value scale, Value zero, Location loc,
                       int64_t axis) {
    Value result = dequantizeWith(codes, scale, zero, loc);
    result.getDefiningOp()->setAttr("torch.onnx.axis",
                                    IntegerAttr::get(si(64), axis));
    return result;
  }

  // The codes of a quantized op's input: the QuantizeLinear planned for a
  // float tensor, or the quantized result of an earlier op.
  Value codesOf(Value v) { return qOf.lookup(v); }

  // Where the QuantizeLinear of float tensor |v| goes: with the tensor, or,
  // across a section boundary, with the first int8 op reading it (the one
  // its tap belongs to), so the conversion runs on the consumer's side.
  Location quantizerLoc(Value v, int param) const {
    if (!plan.scope.active()) {
      return v.getLoc();
    }
    Operation *reader = plan.taps[plan.params[param].tap].owner;
    if (plan.scope.sectionKey(v.getDefiningOp()) ==
        plan.scope.sectionKey(reader)) {
      return v.getLoc();
    }
    return reader->getLoc();
  }

  int paramOfInput(Value v) const {
    auto it = plan.produced.find(v);
    return it != plan.produced.end() ? it->second : plan.quantizers.lookup(v);
  }

  // The scale a bias reading |v| is quantized against: the tensor's own
  // calibrated scale, which differs from the one its Q/DQ use only after a
  // MaxPool share (see the file comment).
  float biasInputScale(Value v) const {
    return ownParams[paramOfInput(v)].scale;
  }

  void finishResult(Decision &d, Value floatResult) {
    builder.setInsertionPointAfter(d.op);
    Value q = quantize(floatResult, d.outParam, d.op->getLoc());
    qOf[floatResult] = q;
    if (d.folded) {
      qOf[d.folded->getResult(0)] = q;
      dead.insert(d.folded);
    }
  }

  LogicalResult rewriteConv(Decision &d) {
    Operation *conv = d.op;
    Location loc = conv->getLoc();
    Value input = d.inputs[0].value;
    Value codes = codesOf(input);
    int ordinal = conversions++;

    auto weightType =
        cast<Torch::ValueTensorType>(conv->getOperand(1).getType());
    ArrayRef<int64_t> shape = weightType.getSizes();
    std::optional<SmallVector<float>> weight = readF32(conv->getOperand(1));
    if (!weight) {
      return conv->emitError("rocket-quantize: cannot read the weight data");
    }
    if (plan.perTensor) {
      return rewriteConvPerTensor(d, *weight, ordinal);
    }
    int64_t channels = shape[0];
    int64_t perChannel = static_cast<int64_t>(weight->size()) / channels;
    SmallVector<float> scales(channels);
    SmallVector<int8_t> codesW(weight->size());
    auto quantizeChannel = [&](int64_t c) {
      for (int64_t i = 0; i < perChannel; ++i) {
        codesW[c * perChannel + i] =
            quantizeWeight((*weight)[c * perChannel + i], scales[c]);
      }
    };
    for (int64_t c = 0; c < channels; ++c) {
      scales[c] = symmetricWeightScale(
          ArrayRef<float>(*weight).slice(c * perChannel, perChannel));
      quantizeChannel(c);
    }

    std::optional<SmallVector<float>> bias;
    if (conv->getNumOperands() > 2 && !isNone(conv->getOperand(2))) {
      bias = readF32(conv->getOperand(2));
      if (!bias || static_cast<int64_t>(bias->size()) != channels) {
        return conv->emitError("rocket-quantize: cannot read the bias data");
      }
    }

    builder.setInsertionPoint(conv);
    std::string base = ("rocket_quantize_conv" + Twine(ordinal)).str();
    SmallVector<Value> operands(conv->getOperands());
    operands[0] = dequantize(codes, paramOfInput(input), loc);

    if (bias) {
      float inputScale = biasInputScale(input);
      for (int64_t c = 0; c < channels; ++c) {
        if (std::optional<float> raised =
                adjustedWeightScale((*bias)[c], inputScale, scales[c])) {
          scales[c] = *raised;
          quantizeChannel(c);
          ++raisedWeightScales;
        }
      }
      SmallVector<int32_t> codesB(channels);
      SmallVector<float> biasScales(channels);
      float dequantScale = paramValues(paramOfInput(input)).scale;
      for (int64_t c = 0; c < channels; ++c) {
        codesB[c] = quantizeBias((*bias)[c], inputScale * scales[c]);
        // The bias DequantizeLinear's scale, as the script's respell
        // writes it: x_scale * w_scale[c] with the x_scale the conv reads.
        biasScales[c] = dequantScale * scales[c];
      }
      Value b = constantData<int32_t>(
          loc, {channels}, si(32), ArrayRef<int32_t>(codesB), base + "_bias");
      Value bs = constantData<float>(loc, {channels}, Float32Type::get(context),
                                     ArrayRef<float>(biasScales),
                                     base + "_bias_scale");
      SmallVector<int32_t> zeros(channels, 0);
      Value bz = constantData<int32_t>(loc, {channels}, si(32),
                                       ArrayRef<int32_t>(zeros), "");
      operands[2] = dequantizeAxis0(b, bs, bz, loc);
    }

    Value w = constantData<int8_t>(loc, shape, si(8), ArrayRef<int8_t>(codesW),
                                   base + "_weight");
    Value ws =
        constantData<float>(loc, {channels}, Float32Type::get(context),
                            ArrayRef<float>(scales), base + "_weight_scale");
    SmallVector<int8_t> zeros(channels, 0);
    Value wz = constantData<int8_t>(loc, {channels}, si(8),
                                    ArrayRef<int8_t>(zeros), "");
    // The weight's DequantizeLinear goes in front of the bias's, the order
    // the script's respell writes them in.
    builder.setInsertionPoint(
        operands.size() > 2 && bias ? operands[2].getDefiningOp() : conv);
    operands[1] = dequantizeAxis0(w, ws, wz, loc);
    conv->setOperands(operands);
    finishResult(d, conv->getResult(0));
    return success();
  }

  // per-tensor=true: the conv becomes the `onnx.QLinearConv` ORT's QOperator
  // quantizer writes (`QLinearConv.quantize`), on codes in and codes out:
  // one symmetric int8 weight scale, an int32 bias at x_scale * w_scale with
  // no scale operand of its own. The x scale and zero point are the ones
  // the input's Q/DQ use (after a MaxPool share); the bias is quantized
  // against the input's own calibrated scale, as for per-channel.
  //
  // A conv with asymmetric pads is written as DQ(x), DQ(w), DQ(b) -> Conv ->
  // Q instead, with the same codes and scales (hasAsymmetricPads): the
  // QLinearConv would crash torch-mlir. ORT computes the two spellings
  // identically, so this is the model `quantize_onnx_int8.py --no-per-channel
  // --quantize-asymmetric-pads` writes, in the form that compiles.
  LogicalResult rewriteConvPerTensor(Decision &d, ArrayRef<float> weight,
                                     int ordinal) {
    Operation *conv = d.op;
    Location loc = conv->getLoc();
    Value input = d.inputs[0].value;
    auto weightType =
        cast<Torch::ValueTensorType>(conv->getOperand(1).getType());
    ArrayRef<int64_t> shape = weightType.getSizes();
    int64_t channels = shape[0];

    std::optional<SmallVector<float>> bias;
    if (conv->getNumOperands() > 2 && !isNone(conv->getOperand(2))) {
      bias = readF32(conv->getOperand(2));
      if (!bias || static_cast<int64_t>(bias->size()) != channels) {
        return conv->emitError("rocket-quantize: cannot read the bias data");
      }
    }
    float scale = symmetricWeightScale(weight);
    float inputScale = biasInputScale(input);
    if (bias) {
      if (std::optional<float> raised =
              adjustedTensorWeightScale(*bias, inputScale, scale)) {
        scale = *raised;
        ++raisedWeightScales;
      }
    }
    SmallVector<int8_t> codesW(weight.size());
    for (auto [i, v] : llvm::enumerate(weight)) {
      codesW[i] = quantizeWeight(v, scale);
    }

    builder.setInsertionPoint(conv);
    std::string base = ("rocket_quantize_conv" + Twine(ordinal)).str();
    auto [xs, xz] = paramConstants(paramOfInput(input), loc);
    Value w = constantData<int8_t>(loc, shape, si(8), ArrayRef<int8_t>(codesW),
                                   base + "_weight");
    Value ws = constantData<float>(loc, {}, Float32Type::get(context),
                                   ArrayRef<float>(scale), "");
    int8_t zero = 0;
    Value wz = constantData<int8_t>(loc, {}, si(8), ArrayRef<int8_t>(zero), "");
    if (hasAsymmetricPads(conv)) {
      SmallVector<Value> operands(conv->getOperands());
      operands[0] = dequantize(codesOf(input), paramOfInput(input), loc);
      operands[1] = dequantizeWith(w, ws, wz, loc);
      if (bias) {
        SmallVector<int32_t> codesB(channels);
        for (int64_t c = 0; c < channels; ++c) {
          codesB[c] = quantizeBias((*bias)[c], inputScale * scale);
        }
        Value b = constantData<int32_t>(
            loc, {channels}, si(32), ArrayRef<int32_t>(codesB), base + "_bias");
        // QLinearConv's meaning: int32 in units of the x_scale it reads.
        float biasScale = paramValues(paramOfInput(input)).scale * scale;
        Value bs = constantData<float>(loc, {}, Float32Type::get(context),
                                       ArrayRef<float>(biasScale), "");
        int32_t zero32 = 0;
        Value bz = constantData<int32_t>(loc, {}, si(32),
                                         ArrayRef<int32_t>(zero32), "");
        operands[2] = dequantizeWith(b, bs, bz, loc);
      }
      conv->setOperands(operands);
      finishResult(d, conv->getResult(0));
      ++asymmetricQdqConvs;
      return success();
    }
    auto [ys, yz] = paramConstants(d.outParam, loc);
    SmallVector<Value> operands{codesOf(input), xs, xz, w, ws, wz, ys, yz};
    if (bias) {
      SmallVector<int32_t> codesB(channels);
      for (int64_t c = 0; c < channels; ++c) {
        codesB[c] = quantizeBias((*bias)[c], inputScale * scale);
      }
      operands.push_back(constantData<int32_t>(
          loc, {channels}, si(32), ArrayRef<int32_t>(codesB), base + "_bias"));
    }
    auto resultType =
        cast<Torch::ValueTensorType>(conv->getResult(0).getType());
    auto qconv = Torch::OperatorOp::create(
        builder, loc, TypeRange{vtensor(resultType.getSizes(), ui(8))},
        "onnx.QLinearConv", operands, 0);
    for (NamedAttribute attr : conv->getDiscardableAttrs()) {
      qconv->setAttr(attr.getName(), attr.getValue());
    }
    Value q = qconv->getResult(0);
    qOf[conv->getResult(0)] = q;
    if (d.folded) {
      qOf[d.folded->getResult(0)] = q;
      dead.insert(d.folded);
    }
    dead.insert(conv);
    return success();
  }

  // --quantize-matmul's MatMul or Gemm with a constant weight, as ORT's
  // QDQMatMul / QDQGemm write it: the weight int8 symmetric per output
  // channel behind a DequantizeLinear on that axis, a Gemm's bias int32 at
  // x_scale * w_scale[n] behind one on axis 0, the input already reading
  // its tensor's DequantizeLinear, the result quantized after.
  LogicalResult rewriteQdqWeighted(Decision &d) {
    Operation *op = d.op;
    Location loc = op->getLoc();
    bool gemm = isOnnx(op, "Gemm");
    Value input = d.inputs[0].value;
    int ordinal = matmuls++;
    auto weightType = cast<Torch::ValueTensorType>(op->getOperand(1).getType());
    ArrayRef<int64_t> shape = weightType.getSizes();
    std::optional<SmallVector<float>> weight = readF32(op->getOperand(1));
    if (!weight) {
      return op->emitError("rocket-quantize: cannot read the weight data");
    }
    int64_t rows = shape[0];
    int64_t cols = shape[1];
    // ORT's default per-channel axis: 0 for a Gemm with transB, else 1.
    int64_t axis =
        gemm && intAttrOr(op, "torch.onnx.transB", 0) != 0 ? 0 : 1;
    int64_t channels = axis == 0 ? rows : cols;
    auto at = [&](int64_t c, int64_t i) {
      return axis == 0 ? c * cols + i : i * cols + c;
    };
    int64_t perChannel = axis == 0 ? cols : rows;
    SmallVector<float> scales(channels);
    SmallVector<int8_t> codesW(weight->size());
    auto quantizeChannel = [&](int64_t c) {
      for (int64_t i = 0; i < perChannel; ++i) {
        codesW[at(c, i)] = quantizeWeight((*weight)[at(c, i)], scales[c]);
      }
    };
    for (int64_t c = 0; c < channels; ++c) {
      SmallVector<float> slice(perChannel);
      for (int64_t i = 0; i < perChannel; ++i) {
        slice[i] = (*weight)[at(c, i)];
      }
      scales[c] = symmetricWeightScale(slice);
      quantizeChannel(c);
    }

    std::optional<SmallVector<float>> bias;
    if (gemm && op->getNumOperands() > 2 && !isNone(op->getOperand(2))) {
      bias = readF32(op->getOperand(2));
      if (!bias || static_cast<int64_t>(bias->size()) != channels) {
        return op->emitError("rocket-quantize: cannot read the bias data");
      }
    }

    builder.setInsertionPoint(op);
    std::string base = ("rocket_quantize_matmul" + Twine(ordinal)).str();
    SmallVector<Value> operands(op->getOperands());
    if (bias) {
      float inputScale = biasInputScale(input);
      for (int64_t c = 0; c < channels; ++c) {
        if (std::optional<float> raised =
                adjustedWeightScale((*bias)[c], inputScale, scales[c])) {
          scales[c] = *raised;
          quantizeChannel(c);
          ++raisedWeightScales;
        }
      }
      SmallVector<int32_t> codesB(channels);
      SmallVector<float> biasScales(channels);
      for (int64_t c = 0; c < channels; ++c) {
        biasScales[c] = inputScale * scales[c];
        codesB[c] = quantizeBias((*bias)[c], biasScales[c]);
      }
      Value b = constantData<int32_t>(loc, {channels}, si(32),
                                      ArrayRef<int32_t>(codesB), base + "_bias");
      Value bs = constantData<float>(loc, {channels}, Float32Type::get(context),
                                     ArrayRef<float>(biasScales),
                                     base + "_bias_scale");
      SmallVector<int32_t> zeros(channels, 0);
      Value bz = constantData<int32_t>(loc, {channels}, si(32),
                                       ArrayRef<int32_t>(zeros), "");
      operands[2] = dequantizeAxis0(b, bs, bz, loc);
    }
    Value w = constantData<int8_t>(loc, shape, si(8), ArrayRef<int8_t>(codesW),
                                   base + "_weight");
    Value ws = constantData<float>(loc, {channels}, Float32Type::get(context),
                                   ArrayRef<float>(scales),
                                   base + "_weight_scale");
    SmallVector<int8_t> zeros(channels, 0);
    Value wz = constantData<int8_t>(loc, {channels}, si(8),
                                    ArrayRef<int8_t>(zeros), "");
    builder.setInsertionPoint(bias ? operands[2].getDefiningOp() : op);
    operands[1] = dequantizeAxis(w, ws, wz, loc, axis);
    op->setOperands(operands);
    finishResult(d, op->getResult(0));
    return success();
  }

  // Add (QLinearAdd) and GlobalAveragePool (QLinearGlobalAveragePool), both
  // in the DQ -> float op -> Q form `qoperator_expand.py` expands them to.
  void rewriteFloatBetween(Decision &d) {
    builder.setInsertionPoint(d.op);
    for (const QuantizedInput &input : d.inputs) {
      d.op->setOperand(input.operand,
                       dequantize(codesOf(input.value),
                                  paramOfInput(input.value), d.op->getLoc()));
    }
    finishResult(d, d.op->getResult(0));
  }

  // Flatten on the codes (ORT's Direct8BitOp).
  void rewriteFlatten(Decision &d) {
    builder.setInsertionPoint(d.op);
    Value codes = codesOf(d.inputs[0].value);
    auto type = cast<Torch::ValueTensorType>(d.op->getResult(0).getType());
    auto flat = Torch::OperatorOp::create(
        builder, d.op->getLoc(), TypeRange{vtensor(type.getSizes(), ui(8))},
        "onnx.Flatten", ValueRange{codes}, 0);
    for (NamedAttribute attr : d.op->getDiscardableAttrs()) {
      flat->setAttr(attr.getName(), attr.getValue());
    }
    qOf[d.op->getResult(0)] = flat->getResult(0);
  }

  // Gemm -> QLinearMatMul(x, transpose(B)) with a per-tensor weight, then
  // DequantizeLinear and the float bias Add (`split_gemms_for_quantization`
  // + `per_tensor_qlinear_matmuls`).
  LogicalResult rewriteGemm(Decision &d) {
    Operation *gemm = d.op;
    Location loc = gemm->getLoc();
    Value input = d.inputs[0].value;
    auto weightType =
        cast<Torch::ValueTensorType>(gemm->getOperand(1).getType());
    std::optional<SmallVector<float>> weight = readF32(gemm->getOperand(1));
    if (!weight) {
      return gemm->emitError("rocket-quantize: cannot read the weight data");
    }
    int64_t rows = weightType.getSizes()[0];
    int64_t cols = weightType.getSizes()[1];
    bool transB = intAttrOr(gemm, "torch.onnx.transB", 0) != 0;
    // The MatMul weight is [K, N].
    int64_t k = transB ? cols : rows;
    int64_t n = transB ? rows : cols;
    float scale = symmetricWeightScale(*weight);
    SmallVector<int8_t> codesW(weight->size());
    for (int64_t r = 0; r < rows; ++r) {
      for (int64_t c = 0; c < cols; ++c) {
        int64_t dst = transB ? c * rows + r : r * cols + c;
        codesW[dst] = quantizeWeight((*weight)[r * cols + c], scale);
      }
    }
    builder.setInsertionPoint(gemm);
    Value w = constantData<int8_t>(loc, {k, n}, si(8), ArrayRef<int8_t>(codesW),
                                   "rocket_quantize_classifier_weight");
    Value ws = constantData<float>(loc, {}, Float32Type::get(context),
                                   ArrayRef<float>(scale), "");
    int8_t zero = 0;
    Value wz = constantData<int8_t>(loc, {}, si(8), ArrayRef<int8_t>(zero), "");
    auto [xs, xz] = paramConstants(paramOfInput(input), loc);
    auto [ys, yz] = paramConstants(d.outParam, loc);
    auto resultType =
        cast<Torch::ValueTensorType>(gemm->getResult(0).getType());
    Value product =
        Torch::OperatorOp::create(
            builder, loc, TypeRange{vtensor(resultType.getSizes(), ui(8))},
            "onnx.QLinearMatMul",
            ValueRange{codesOf(input), xs, xz, w, ws, wz, ys, yz}, 0)
            ->getResult(0);
    Value result = dequantize(product, d.outParam, loc);
    if (gemm->getNumOperands() > 2 && !isNone(gemm->getOperand(2))) {
      result = Torch::OperatorOp::create(
                   builder, loc, TypeRange{resultType}, "onnx.Add",
                   ValueRange{result, gemm->getOperand(2)}, 0)
                   ->getResult(0);
    }
    gemm->getResult(0).replaceAllUsesWith(result);
    dead.insert(gemm);
    // The float Flatten in front of it, now read by nothing.
    if (Operation *flatten = input.getDefiningOp();
        flatten && isOnnx(flatten, "Flatten") && input.hasOneUse()) {
      dead.insert(flatten);
    }
    return success();
  }

  Plan &plan;
  MLIRContext *context;
  OpBuilder builder;
  BlobCache &blobs;
  Operation *constantPoint;
  SmallVector<ActivationParams> ownParams;
  SmallVector<ActivationParams> effectiveParams;
  llvm::DenseMap<int, std::pair<Value, Value>> paramValuesCache;
  llvm::DenseMap<Value, Value> qOf;
  llvm::DenseMap<Value, Value> skipDequantized;
  llvm::SetVector<Operation *> dead;
  int conversions = 0;
  int matmuls = 0;
  unsigned skipRewrites = 0;

 public:
  unsigned raisedWeightScales = 0;
  // per-tensor=true convs with asymmetric pads, written as QDQ.
  unsigned asymmetricQdqConvs = 0;
};

std::string formatScale(float scale) {
  std::string text;
  llvm::raw_string_ostream(text) << llvm::format("%.9g", scale);
  return text;
}

// `rocket.quantize_decisions` on the module: one dictionary per tap or
// candidate, read back by rocket-compiler's placement report.
void writeDecisions(ModuleOp module, const Plan &plan,
                    const Rewriter &rewriter) {
  MLIRContext *context = module.getContext();
  Builder b(context);
  SmallVector<Attribute> entries;
  for (const ReportLine &line : plan.report) {
    SmallVector<NamedAttribute> fields;
    fields.push_back(b.getNamedAttr("key", b.getStringAttr(line.key)));
    if (!line.name.empty()) {
      fields.push_back(b.getNamedAttr("node", b.getStringAttr(line.name)));
    }
    fields.push_back(b.getNamedAttr("verdict", b.getStringAttr(line.verdict)));
    if (line.tap >= 0) {
      fields.push_back(b.getNamedAttr("tap", b.getI64IntegerAttr(line.tap)));
    }
    if (line.param >= 0) {
      const ActivationParams &p = rewriter.paramValues(line.param);
      fields.push_back(
          b.getNamedAttr("scale", b.getStringAttr(formatScale(p.scale))));
      fields.push_back(
          b.getNamedAttr("zero_point", b.getI64IntegerAttr(p.zeroPoint)));
    }
    if (!line.reason.empty()) {
      fields.push_back(b.getNamedAttr("reason", b.getStringAttr(line.reason)));
    }
    entries.push_back(b.getDictionaryAttr(fields));
  }
  module->setAttr("rocket.quantize_decisions", b.getArrayAttr(entries));
}

// Section mode: every ONNX node of |plan|'s body and what the pass does with
// it, "int8" or "float: <why>", read before rewriting erases any of them.
// The audit prints it beside each node's placement.
std::map<std::string, std::string> nodeStatus(const Plan &plan) {
  std::map<std::string, std::string> status;
  if (!plan.scope.active()) {
    return status;
  }
  llvm::DenseMap<Operation *, std::string> known;
  for (const Decision &d : plan.decisions) {
    known[d.op] = "int8";
    if (d.folded) {
      known[d.folded] = "int8: folded into its producer's quantization";
    }
  }
  for (Operation *pool : plan.sharedPools) {
    if (plan.quantizers.count(pool->getResult(0))) {
      known[pool] = "int8: shares its input's scale and zero point";
    }
  }
  for (const ReportLine &line : plan.report) {
    if (line.op && !known.count(line.op)) {
      known[line.op] = "float: " + line.reason;
    }
  }
  for (Operation &op : func::FuncOp(plan.function).getBody().front()) {
    StringRef kind = onnxKind(&op);
    std::string name = nodeName(&op);
    if (kind.empty() || kind == "Constant" || name.empty()) {
      continue;
    }
    std::string text;
    if (auto it = known.find(&op); it != known.end()) {
      text = it->second;
    } else if (!plan.scope.contains(&op)) {
      text = "float: outside the int8 sections (--place)";
    } else if (kind == "Relu" || kind == "Clip") {
      text = "float: its input is float";
    } else {
      text = ("float: rocket-quantize has no int8 form for " + kind).str();
    }
    status.emplace(name, std::move(text));
  }
  return status;
}

void writeNodes(ModuleOp module,
                const std::map<std::string, std::string> &status) {
  if (status.empty()) {
    return;
  }
  Builder b(module.getContext());
  SmallVector<NamedAttribute> entries;
  for (const auto &[node, text] : status) {
    entries.push_back(b.getNamedAttr(node, b.getStringAttr(text)));
  }
  module->setAttr("rocket.quantize_nodes", b.getDictionaryAttr(entries));
}

//===----------------------------------------------------------------------===//
// Passes
//===----------------------------------------------------------------------===//

struct QuantizeOptionFlags {
  template <typename PassT>
  static QuantizeOptions read(const PassT &pass) {
    QuantizeOptions options;
    options.residualSkip = pass.residualSkip;
    options.classifier = pass.classifier;
    options.exclude.assign(pass.exclude.begin(), pass.exclude.end());
    options.perTensor = pass.perTensor;
    options.matmul = pass.matmul;
    return options;
  }
};

struct RocketQuantizeTapsPass
    : public PassWrapper<RocketQuantizeTapsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketQuantizeTapsPass)

  RocketQuantizeTapsPass() = default;
  RocketQuantizeTapsPass(const RocketQuantizeTapsPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "rocket-quantize-taps"; }
  StringRef getDescription() const final {
    return "Writes the tensors rocket-quantize needs a calibrated range for, "
           "as JSON; changes nothing.";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<Torch::TorchDialect>();
  }

  Option<std::string> output{*this, "output",
                             llvm::cl::desc("Where to write the tap list "
                                            "('-' for stdout)"),
                             llvm::cl::init("-")};
  Option<bool> residualSkip{*this, "residual-skip",
                            llvm::cl::desc("--quantize-residual-skip"),
                            llvm::cl::init(false)};
  Option<bool> classifier{*this, "classifier",
                          llvm::cl::desc("--quantize-classifier"),
                          llvm::cl::init(false)};
  ListOption<std::string> exclude{
      *this, "exclude",
      llvm::cl::desc("Nodes to leave float: Op:ordinal or ONNX node name")};
  // Accepted so both passes take one options string; it changes no tap.
  Option<bool> perTensor{*this, "per-tensor",
                         llvm::cl::desc("--quantize-per-tensor (changes no "
                                        "tap)"),
                         llvm::cl::init(false)};
  Option<bool> matmul{*this, "matmul", llvm::cl::desc("--quantize-matmul"),
                      llvm::cl::init(false)};

  void runOnOperation() final {
    ModuleOp module = getOperation();
    QuantizeOptions options = QuantizeOptionFlags::read(*this);
    FailureOr<Plan> plan = buildPlan(module, options);
    if (failed(plan)) {
      return signalPassFailure();
    }
    std::string text;
    llvm::raw_string_ostream os(text);
    os << llvm::formatv("{0:2}", tapsJson(*plan, options)) << "\n";
    if (output == "-") {
      llvm::outs() << text;
      return;
    }
    std::error_code error;
    llvm::raw_fd_ostream file(output, error, llvm::sys::fs::OF_Text);
    if (error) {
      module.emitError() << "rocket-quantize-taps: cannot write '" << output
                         << "': " << error.message();
      return signalPassFailure();
    }
    file << text;
  }
};

struct RocketQuantizePass
    : public PassWrapper<RocketQuantizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketQuantizePass)

  RocketQuantizePass() = default;
  RocketQuantizePass(const RocketQuantizePass &other) : PassWrapper(other) {}
  RocketQuantizePass(const QuantizeOptions &options, StringRef rangesPath) {
    ranges = rangesPath.str();
    residualSkip = options.residualSkip;
    classifier = options.classifier;
    exclude = options.exclude;
    perTensor = options.perTensor;
    matmul = options.matmul;
  }

  StringRef getArgument() const final { return "rocket-quantize"; }
  StringRef getDescription() const final {
    return "Quantizes a float ONNX import to the QDQ int8 form, from "
           "calibrated ranges (agent-docs/quantize-in-compiler-design.md).";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<Torch::TorchDialect>();
  }

  Option<std::string> ranges{
      *this, "ranges", llvm::cl::desc("ranges.json for this module's taps")};
  Option<bool> residualSkip{*this, "residual-skip",
                            llvm::cl::desc("--quantize-residual-skip"),
                            llvm::cl::init(false)};
  Option<bool> classifier{*this, "classifier",
                          llvm::cl::desc("--quantize-classifier"),
                          llvm::cl::init(false)};
  ListOption<std::string> exclude{
      *this, "exclude",
      llvm::cl::desc("Nodes to leave float: Op:ordinal or ONNX node name")};
  Option<bool> perTensor{
      *this, "per-tensor",
      llvm::cl::desc("--quantize-per-tensor: one weight scale per conv, "
                     "written as onnx.QLinearConv"),
      llvm::cl::init(false)};
  Option<bool> matmul{
      *this, "matmul",
      llvm::cl::desc("--quantize-matmul: MatMul and Gemm in ORT's QDQ S8S8 "
                     "transformer form"),
      llvm::cl::init(false)};

  void runOnOperation() final {
    ModuleOp module = getOperation();
    QuantizeOptions options = QuantizeOptionFlags::read(*this);
    FailureOr<SmallVector<Plan, 1>> plans = buildPlans(module, options);
    if (failed(plans)) {
      return signalPassFailure();
    }
    unsigned matched = 0;
    FailureOr<SmallVector<Range>> values =
        readRanges(module, ranges, *plans, matched);
    if (failed(values)) {
      return signalPassFailure();
    }
    BlobCache blobs;
    // Before any rewrite: the per-node record names ops the rewrite erases.
    writeNodes(module, nodeStatus((*plans)[matched]));
    for (auto [i, plan] : llvm::enumerate(*plans)) {
      Rewriter rewriter(plan, *values, blobs);
      if (failed(rewriter.run())) {
        return signalPassFailure();
      }
      // One report: every body has the same taps and the same scales.
      if (i == matched) {
        writeDecisions(module, plan, rewriter);
      }
      unsigned convs = 0;
      unsigned matmulOps = 0;
      for (const Decision &d : plan.decisions) {
        convs += d.kind == Decision::Kind::Conv;
        matmulOps += d.kind == Decision::Kind::QdqWeighted ||
                     d.kind == Decision::Kind::QdqActivations;
      }
      llvm::errs() << "rocket-quantize: ";
      if (plans->size() > 1) {
        llvm::errs() << "@" << plan.function.getSymName() << ": ";
      }
      llvm::errs() << plan.taps.size() << " tap(s), " << convs
                   << " convolution(s) quantized, "
                   << plan.foldedActivations.size() << " activation(s) folded, "
                   << rewriter.skipped()
                   << " residual skip operand(s) read through int8, "
                   << rewriter.raisedWeightScales
                   << (options.perTensor ? " per-tensor weight scale(s)"
                                         : " weight channel scale(s)")
                   << " raised for the int32 bias";
      if (plan.scope.active()) {
        llvm::errs() << ", " << plan.scope.nodes.size()
                     << " node(s) in int8 sections";
      }
      if (options.matmul) {
        llvm::errs() << ", " << matmulOps << " matmul(s) quantized";
      }
      if (options.perTensor) {
        llvm::errs() << ", " << rewriter.asymmetricQdqConvs
                     << " asymmetric-pad convolution(s) written as DQ -> Conv "
                        "-> Q, not QLinearConv";
      }
      llvm::errs() << "\n";
    }
  }
};

static PassRegistration<RocketQuantizeTapsPass> tapsRegistration;
static PassRegistration<RocketQuantizePass> quantizeRegistration;

}  // namespace

FailureOr<SmallVector<QuantTap>> collectQuantTaps(
    ModuleOp module, const QuantizeOptions &options) {
  FailureOr<Plan> plan = buildPlan(module, options);
  if (failed(plan)) {
    return failure();
  }
  return std::move(plan->taps);
}

std::unique_ptr<Pass> createRocketQuantizePass(const QuantizeOptions &options,
                                               StringRef rangesPath) {
  return std::make_unique<RocketQuantizePass>(options, rangesPath);
}

}  // namespace mlir::iree_compiler::IREE::HAL
