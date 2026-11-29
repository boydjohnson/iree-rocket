// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Asks the shared planner (rocket-core, through rocket-plan-ffi's C ABI)
// what it would do with every convolution and matmul in a function, and
// records the answer. COMPILER_ROADMAP.md section 2, first slice: the
// decision is *recorded*, not yet *acted on* -- the transform spec's
// matchers still decide what is offloaded, and this pass exists so the two
// can be compared before the matchers' shape predicates are replaced by
// planner queries.
//
// Section 3 made the record answer "why is this op not on the NPU?"
// reliably, which meant asking rocket-core *both* of its questions here,
// not just the planner's. `transform.rocket.match.admitted` asks the
// admission envelope too, so a candidate the envelope declines stays on the
// CPU however well it plans -- and this pass used to record it as "direct".
// That is exactly the gap section 2 above describes on MobileNetV2 fp16
// before the depthwise ceiling moved: 53 candidates, none refused by the
// planner, 47 dispatch sites. The six the envelope declined read as
// offloaded in a record whose whole job is to say where work went.
//
// The record now also carries the precision rung the decision was reached
// on, a `limit` class saying whether the refusal is the shape, the
// semantics, a hardware bound or an unmeasured configuration, and the
// hardware-job and column counts of an accepted plan.
//
// The decision is also *acted on*, in the one direction that is safe: a
// refused op is tagged `rocket.plan_refused = "<status>"`, and every
// shape-admitting matcher in the spec checks that tag through
// `transform.rocket.match.admitted` (the DAG matchers decline a tagged op
// by attribute-dictionary inequality). Admission is therefore the
// matchers' own predicates AND the planner's acceptance -- a strict
// narrowing, never a broadening -- so a shape the matchers' bounds admit
// but the planner would refuse at dispatch (a dense-layout row too wide
// for one CBUF bank, say) now falls back to the CPU instead of compiling
// to a dispatch the runtime rejects with a bare INVALID_ARGUMENT.
//
// Where it runs, and why the decisions are not (otherwise) op attributes. This has to
// see every candidate, so it runs right after `rocket-verify-conv-shapes`,
// before the first claiming loop (`rocket-fuse-conv-relu6` and the
// requantized/residual `foreach_match` claim most of a model's convolutions
// before `rocket-annotate-original-placement` ever runs -- on ResNet50 that
// pass tags one leftover op). The DAG matchers those loops use compare
// whole attribute dictionaries, so anything left on the ops here would
// make every one of them decline. The decisions therefore go on the
// *function*, as `rocket.plan_decisions`: an array of dictionaries, one per
// candidate, each with its kind and layout, a shape summary, the decision,
// the planner's status name, a detail string and the op's location. That is
// the dedicated report sink section 3 asks for, and it survives the
// candidates being erased. Refusals and deferrals are also emitted as
// remarks on the op, so `rocket-compiler audit` shows them next to the
// placement report.
//
// Decisions:
//   direct    one hardware job.
//   tiled     several standalone jobs; detail carries the tile and column
//             counts and the CBUF split.
//   cpu       the planner refused, the admission envelope has no evidence
//             for this shape class, or the op's form is outside what the
//             lowering expresses (a batch above one, anisotropic strides,
//             dilations, f32 operands the demotion left alone, a matmul
//             with user-defined indexing maps); detail says which.
//   deferred  a dynamic extent; the runtime plans it at dispatch.
//
// Only the first two of those tag the op `rocket.plan_refused`: an
// admission refusal is reported and not tagged, because the envelope is
// indexed by the rung the *matcher* claims for and an `i8 x i8 -> i32`
// operation is on either int8 rung depending on which matcher takes it.
// This pass tries both before calling the class unmeasured, so the record
// is right, but it leaves the decision to the matcher.
//
// What is planned is what the CNA would be programmed with at this point
// in the pipeline: padding is still an explicit `tensor.pad` in front of
// the op, so the descriptor carries zero padding and the padded input. The
// planner's own output extents are compared with the op's result type; a
// disagreement is reported as an invalid shape, the same defect
// `rocket-verify-conv-shapes` looks for through a second route.
//
// The policy passed is "no overrides" (NULL), which is what a runtime with
// a clean environment plans under; the two environment overrides that
// widen the planner are research tools and not the compiler's business.
//
// # Contractions that are not candidates
//
// A candidate is an op `readRocketCandidate` reads: a named 2-D convolution
// or a `linalg.matmul`. Anything else is invisible to the record above, and
// a record that only lists candidates reads as total coverage when it is
// not -- Whisper-tiny's two `Conv1d`s were never candidates, and its report
// said "24 candidates, 24 accepted" (ISSUES.md P12); a ViT's 24 attention
// `batch_matmul`s were the same gap (C15). So every *other*
// contraction-shaped op -- a convolution of any rank (a multiply under the
// convolution interface, which leaves pooling out), a `batch_matmul`, a
// contraction written as a `linalg.generic` -- goes into a second array,
// `rocket.plan_uncovered`, with its operand shapes, a reason and its
// location, and gets a remark. Nothing is tagged and no placement changes:
// these are already on the CPU, and the record only has to say so by name.

#include <array>
#include <cstring>
#include <string>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include "RocketPlanQuery.h"
#include "RocketTransformExtension.h"
#include "rocket_plan.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

constexpr StringLiteral kDecisionsAttrName = "rocket.plan_decisions";
constexpr StringLiteral kUncoveredAttrName = "rocket.plan_uncovered";

/// Why an operation is not on the NPU, in the three classes
/// COMPILER_ROADMAP.md section 3 asks a report to distinguish. A reader has
/// to be able to tell "the hardware cannot do this" from "nobody has
/// measured it" from "it would be slower", because only the first is
/// permanent.
constexpr StringLiteral kLimitNone = "none";
/// The operation is malformed on its own terms.
constexpr StringLiteral kLimitShape = "shape";
/// Well-formed, but the Rocket lowering does not express its meaning.
constexpr StringLiteral kLimitSemantics = "semantics";
/// A fixed hardware bound, or no legal decomposition under one.
constexpr StringLiteral kLimitHardware = "hardware";
/// Register-representable, past the corpus that backs the planner's rules.
constexpr StringLiteral kLimitValidation = "validation";
/// The planner failed internally, or the boundary rejected the call. A bug
/// report, not a property of the shape.
constexpr StringLiteral kLimitInternal = "internal";

/// Which class a planner or admission status falls in. `form` and `dynamic`
/// are this pass's own statuses, not the ABI's.
StringRef limitClassFor(StringRef status) {
  if (status == "ok" || status == "dynamic") {
    return kLimitNone;
  }
  if (status == "invalid_shape") {
    return kLimitShape;
  }
  if (status == "unsupported_semantics" || status == "form") {
    return kLimitSemantics;
  }
  if (status == "hardware_limit" || status == "capacity_exceeded") {
    return kLimitHardware;
  }
  if (status == "unvalidated_configuration") {
    return kLimitValidation;
  }
  return kLimitInternal;
}

struct Decision {
  StringRef decision; // direct | tiled | cpu | deferred
  StringRef status;   // planner status name, or "form" / "dynamic"
  std::string detail;
  /// The rung the decision was reached on, in `rocket_plan_precision_name`
  /// spelling, or empty when the op's types never named one.
  StringRef precision;
  /// Standalone hardware jobs and column tiles, zero when not planned. The
  /// one-to-many mapping section 3 asks to track: an accepted candidate is
  /// one dispatch site running `tiles` jobs.
  int64_t tiles = 0;
  int64_t columns = 0;
  /// Whether to tag the op `rocket.plan_refused`, which makes every matcher
  /// decline it. True for exactly the refusals that set the tag before this
  /// pass reported admission as well: a form problem or a *planner*
  /// refusal. An admission refusal is reported but never tagged -- the
  /// matcher asks the envelope itself, and with the rung it is claiming
  /// for, which this pass can only guess at for an int8 operation.
  bool tagRefused = false;

  StringRef limitClass() const { return limitClassFor(status); }
};

Decision refuse(StringRef status, std::string detail, bool tag,
                StringRef precision = StringRef()) {
  Decision decision;
  decision.decision = "cpu";
  decision.status = status;
  decision.detail = std::move(detail);
  decision.precision = precision;
  decision.tagRefused = tag;
  return decision;
}

/// Fills `plan` with what the planner would program for `c` at `precision`,
/// returning the status and writing any refusal into `message`.
uint32_t planAt(const RocketCandidate &c, uint32_t precision,
                rocket_plan_conv_plan_t &plan, char *message, size_t capacity) {
  plan = {};
  plan.struct_size = sizeof(plan);
  rocket_plan_quantization_t quantization{};
  quantization.input_scale = 1.0f;
  quantization.weights_scale = 1.0f;
  quantization.output_scale = 1.0f;
  if (c.matmul) {
    rocket_plan_matmul_desc_t desc{};
    desc.struct_size = sizeof(desc);
    desc.precision = precision;
    desc.m = static_cast<uint64_t>(c.width);
    desc.k = static_cast<uint64_t>(c.inChannels);
    desc.n = static_cast<uint64_t>(c.outChannels);
    desc.activation = ROCKET_PLAN_ACTIVATION_NONE;
    desc.quantization = quantization;
    return rocket_plan_matmul(&desc, /*policy=*/nullptr, &plan, message,
                              capacity);
  }
  rocket_plan_conv_desc_t desc{};
  desc.struct_size = sizeof(desc);
  desc.precision = precision;
  desc.width = static_cast<uint64_t>(c.width);
  desc.height = static_cast<uint64_t>(c.height);
  desc.in_channels = static_cast<uint64_t>(c.inChannels);
  desc.out_channels = static_cast<uint64_t>(c.outChannels);
  desc.stride = static_cast<uint64_t>(c.strideH);
  desc.kernel_height = static_cast<uint64_t>(c.kernelHeight);
  desc.kernel_width = static_cast<uint64_t>(c.kernelWidth);
  // Padding is still an explicit tensor.pad in front of the op here.
  desc.pad_top = 0;
  desc.pad_left = 0;
  desc.activation = ROCKET_PLAN_ACTIVATION_NONE;
  desc.depthwise = c.depthwise ? 1 : 0;
  desc.quantization = quantization;
  return rocket_plan_conv(&desc, /*policy=*/nullptr, &plan, message, capacity);
}

/// Whether the admission envelope has evidence for `c`'s shape class at
/// `precision`.
uint32_t admitAt(const RocketCandidate &c, uint32_t precision, char *message,
                 size_t capacity) {
  return rocketAdmit(c, precision, message, capacity);
}

/// A candidate with a symbolic extent. The planner cannot run without every
/// extent, so an op that passes is `deferred`: the runtime plans it per
/// dispatch. Everything that does *not* need the extents is still asked
/// first -- the op's form, the batch, the precision and the admission
/// envelope (channels, kernel and stride, never H or W) -- so that a
/// candidate no matcher will claim is recorded as `cpu` with its reason, not
/// as deferred work that never reaches the NPU.
///
/// None of these refusals tags. Tagging is how this pass *changes* placement,
/// and for a symbolic op the matchers already decline every case below on
/// their own (`dims_equal %batch, [1]`, `match.admitted`'s dynamic-channel
/// refusal); the record only has to say so.
Decision decideDynamic(const RocketCandidate &c) {
  if (!c.formProblem.empty()) {
    return refuse("form", c.formProblem, /*tag=*/false);
  }
  if (ShapedType::isDynamic(c.batch)) {
    return refuse("form", "symbolic batch; the Rocket ABI fixes batch at one",
                  /*tag=*/false);
  }
  if (c.batch != 1) {
    return refuse("form",
                  "batch " + std::to_string(c.batch) +
                      "; the Rocket ABI fixes batch at one",
                  /*tag=*/false);
  }
  if (c.strideH != c.strideW) {
    return refuse("form",
                  "anisotropic stride " + std::to_string(c.strideH) + "x" +
                      std::to_string(c.strideW) +
                      "; the CNA programs one stride",
                  /*tag=*/false);
  }
  if (c.dilationH != 1 || c.dilationW != 1) {
    return refuse("form", "dilation; not expressed by the lowering",
                  /*tag=*/false);
  }
  if (c.channelsDynamic) {
    // `transform.rocket.match.admitted` declines these with this wording.
    return refuse("dynamic", kRocketUnboundedAdmissionMessage.str(),
                  /*tag=*/false);
  }
  std::string why;
  std::optional<uint32_t> derived = rocketPrecisionFor(c, why);
  if (!derived) {
    return refuse("form", why, /*tag=*/false);
  }
  uint32_t rung = *derived;
  std::array<char, 512> admitMessage{};
  uint32_t admitStatus =
      admitAt(c, rung, admitMessage.data(), admitMessage.size());
  if (admitStatus != ROCKET_PLAN_OK &&
      *derived == ROCKET_PLAN_PRECISION_INT8_ACCUMULATOR) {
    std::array<char, 512> requantMessage{};
    if (admitAt(c, ROCKET_PLAN_PRECISION_INT8, requantMessage.data(),
                requantMessage.size()) == ROCKET_PLAN_OK) {
      rung = ROCKET_PLAN_PRECISION_INT8;
      admitStatus = ROCKET_PLAN_OK;
    }
  }
  StringRef rungName(rocket_plan_precision_name(rung));
  if (admitStatus != ROCKET_PLAN_OK) {
    return refuse(rocket_plan_status_name(admitStatus),
                  std::string(admitMessage.data()), /*tag=*/false, rungName);
  }
  Decision decision;
  decision.decision = "deferred";
  decision.status = "dynamic";
  decision.precision = rungName;
  decision.detail = "dynamic extents; admitted, the runtime plans this at dispatch";
  return decision;
}

Decision decide(const RocketCandidate &c) {
  if (c.dynamic) {
    return decideDynamic(c);
  }
  if (!c.formProblem.empty()) {
    return refuse("form", c.formProblem, /*tag=*/true);
  }
  if (c.batch != 1) {
    return refuse("form",
                  "batch " + std::to_string(c.batch) +
                      "; the Rocket ABI fixes batch at one",
                  /*tag=*/true);
  }
  if (c.strideH != c.strideW) {
    return refuse("form",
                  "anisotropic stride " + std::to_string(c.strideH) + "x" +
                      std::to_string(c.strideW) +
                      "; the CNA programs one stride",
                  /*tag=*/true);
  }
  if (c.dilationH != 1 || c.dilationW != 1) {
    return refuse("form", "dilation; not expressed by the lowering",
                  /*tag=*/true);
  }
  std::string why;
  std::optional<uint32_t> derived = rocketPrecisionFor(c, why);
  if (!derived) {
    return refuse("form", why, /*tag=*/true);
  }
  StringRef derivedName(rocket_plan_precision_name(*derived));

  std::array<char, 512> message{};
  rocket_plan_conv_plan_t plan{};
  uint32_t status = planAt(c, *derived, plan, message.data(), message.size());
  StringRef statusName(rocket_plan_status_name(status));
  if (status != ROCKET_PLAN_OK) {
    // The only refusal that tags: the extents cannot be programmed on the
    // rung the operand types name, and no matcher can change that.
    return refuse(statusName, std::string(message.data()), /*tag=*/true,
                  derivedName);
  }
  if (plan.output_width != c.outWidth || plan.output_height != c.outHeight) {
    return refuse("invalid_shape",
                  "output extent " + std::to_string(c.outWidth) + "x" +
                      std::to_string(c.outHeight) + " disagrees with the " +
                      std::to_string(plan.output_width) + "x" +
                      std::to_string(plan.output_height) +
                      " the planner derives from the input, kernel and stride",
                  /*tag=*/true, derivedName);
  }

  // The second question, and the one that decides most CPU placements on a
  // model whose shapes are all programmable: has this *class* been measured
  // (rocket-core's `admission`)? `transform.rocket.match.admitted` asks it
  // of every matcher, so a candidate the envelope declines will be left on
  // the CPU however well it plans -- and a report that said "direct" here
  // would be describing a dispatch that never happens.
  //
  // An `i8 x i8 -> i32` operation is on whichever int8 rung the matcher
  // that claims it says, not one the types imply, so both are tried before
  // the class is called unmeasured. The rung that admits is the one
  // recorded, and the plan is retaken on it: the two rungs write different
  // output element widths, so their tile counts need not agree.
  uint32_t rung = *derived;
  std::array<char, 512> admitMessage{};
  uint32_t admitStatus =
      admitAt(c, rung, admitMessage.data(), admitMessage.size());
  if (admitStatus != ROCKET_PLAN_OK &&
      *derived == ROCKET_PLAN_PRECISION_INT8_ACCUMULATOR) {
    std::array<char, 512> requantMessage{};
    uint32_t requantStatus = admitAt(c, ROCKET_PLAN_PRECISION_INT8,
                                     requantMessage.data(), requantMessage.size());
    if (requantStatus == ROCKET_PLAN_OK) {
      rung = ROCKET_PLAN_PRECISION_INT8;
      admitStatus = requantStatus;
      status = planAt(c, rung, plan, message.data(), message.size());
      if (status != ROCKET_PLAN_OK) {
        return refuse(rocket_plan_status_name(status),
                      std::string(message.data()), /*tag=*/false,
                      rocket_plan_precision_name(rung));
      }
    }
  }
  StringRef rungName(rocket_plan_precision_name(rung));
  if (admitStatus != ROCKET_PLAN_OK) {
    // Deliberately untagged; see Decision::tagRefused.
    return refuse(rocket_plan_status_name(admitStatus),
                  std::string(admitMessage.data()), /*tag=*/false, rungName);
  }

  Decision decision;
  decision.status = "ok";
  decision.precision = rungName;
  decision.tiles = plan.tile_count;
  decision.columns = plan.column_count;
  decision.detail = "cbuf " + std::to_string(plan.data_banks) + "/" +
                    std::to_string(plan.weight_banks);
  if (plan.tile_count == 1) {
    decision.decision = "direct";
    return decision;
  }
  decision.decision = "tiled";
  decision.detail += ", tiles " + std::to_string(plan.tile_count) +
                     ", columns " + std::to_string(plan.column_count);
  return decision;
}

/// A contraction-shaped op that is not a candidate: its kind and why no
/// matcher reads it, or nothing when `op` is not contraction-shaped.
struct Uncovered {
  std::string kind;
  std::string detail;
};

std::optional<Uncovered> readUncovered(Operation *op) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  if (!linalgOp || !linalgOp.hasPureTensorSemantics() ||
      linalgOp.getNumDpsInputs() != 2 || linalgOp.getNumDpsInits() != 1) {
    return std::nullopt;
  }
  bool contraction = linalg::isaContractionOpInterface(linalgOp);
  bool convolution = false;
  if (!contraction && linalg::isaConvolutionOpInterface(linalgOp)) {
    // A pooling op has the convolution's indexing too; what makes a
    // convolution a contraction is the multiply.
    linalgOp.getBlock()->walk([&](Operation *inner) {
      if (isa<arith::MulFOp, arith::MulIOp>(inner)) {
        convolution = true;
      }
    });
  }
  if (!contraction && !convolution) {
    return std::nullopt;
  }
  Uncovered u;
  StringRef name = op->getName().stripDialect();
  if (isa<linalg::GenericOp>(op)) {
    u.kind = convolution ? "generic_convolution" : "generic_contraction";
    u.detail = "a contraction written as linalg.generic; the candidates are "
               "the named linalg.matmul and 2-D convolutions";
    return u;
  }
  u.kind = name.str();
  if (isa<linalg::BatchMatmulOp>(op)) {
    u.detail = "no matcher reads linalg.batch_matmul; --batch-matmul splits "
               "a static batch into the matmuls the matmul path claims "
               "(ISSUES.md C15)";
  } else if (convolution) {
    u.detail = "no matcher reads linalg." + name.str() +
               "; the convolution path takes 2-D NHWC and NCHW convolutions "
               "(rocket-expand-conv1d-to-conv2d lowers a static "
               "conv_1d_nwc_wcf when the NPU may take it)";
  } else {
    u.detail = "no matcher reads linalg." + name.str();
  }
  return u;
}

/// `1x3002x80 x 3x80x384 -> 1x3000x384`, `?` for a symbolic extent.
std::string operandShapes(linalg::LinalgOp op) {
  std::string s;
  llvm::raw_string_ostream os(s);
  auto print = [&](Value value) {
    auto type = cast<ShapedType>(value.getType());
    llvm::interleave(
        type.getShape(), os,
        [&](int64_t extent) {
          if (ShapedType::isDynamic(extent)) {
            os << "?";
          } else {
            os << extent;
          }
        },
        "x");
  };
  print(op.getDpsInputs()[0]);
  os << " x ";
  print(op.getDpsInputs()[1]);
  os << " -> ";
  print(op.getDpsInits()[0]);
  return s;
}

struct RocketPlanCandidatesPass
    : public PassWrapper<RocketPlanCandidatesPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketPlanCandidatesPass)

  StringRef getArgument() const final { return "rocket-plan-candidates"; }
  StringRef getDescription() const final {
    return "Records, on the function, the shared planner's decision for "
           "every convolution and matmul candidate.";
  }

  void runOnOperation() final {
    Operation *root = getOperation();
    MLIRContext *context = root->getContext();
    Builder builder(context);

    if (rocket_plan_abi_version() != ROCKET_PLAN_ABI_VERSION) {
      root->emitError() << "rocket-plan-candidates: rocket-plan-ffi reports "
                           "ABI version "
                        << rocket_plan_abi_version()
                        << " but this plugin was built against "
                        << ROCKET_PLAN_ABI_VERSION;
      return signalPassFailure();
    }

    SmallVector<Attribute> decisions;
    unsigned direct = 0, tiled = 0, cpu = 0, deferred = 0;
    // Hardware jobs, not dispatch sites: an accepted candidate is one
    // dispatch that runs `tiles` standalone jobs. Section 3 asks for the
    // two counts kept apart, and this is the only place the second one is
    // known.
    int64_t jobs = 0;
    root->walk([&](Operation *op) {
      std::optional<RocketCandidate> candidate = readRocketCandidate(op);
      if (!candidate) {
        return;
      }
      Decision decision = decide(*candidate);
      if (decision.tagRefused) {
        // The one attribute this pass leaves on an op, and only on refused
        // ones: `transform.rocket.match.admitted` declines it, and the DAG
        // matchers decline it by attribute-dictionary inequality. Accepted
        // and deferred ops stay untouched, and so does one the *admission
        // envelope* declined -- see Decision::tagRefused.
        op->setAttr(kRocketPlanRefusedAttrName,
                    builder.getStringAttr(decision.status));
      }
      if (decision.decision == "direct") {
        ++direct;
      } else if (decision.decision == "tiled") {
        ++tiled;
      } else if (decision.decision == "cpu") {
        ++cpu;
      } else {
        ++deferred;
      }
      jobs += decision.tiles;
      std::string shape = rocketShapeSummary(*candidate);
      if (decision.decision == "cpu" || decision.decision == "deferred") {
        // Location-only, deliberately: `op->emitRemark()` would append a
        // "see current operation" note printing the op, which the
        // match-boundary tests' CHECK-NOTs would then find.
        emitRemark(op->getLoc())
            << "rocket-plan: " << decision.decision << " [" << decision.status
            << "] " << candidate->kind << " " << shape << ": "
            << decision.detail;
      }
      decisions.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr("kind", builder.getStringAttr(candidate->kind)),
          builder.getNamedAttr("layout", builder.getStringAttr(candidate->layout)),
          builder.getNamedAttr("shape", builder.getStringAttr(shape)),
          builder.getNamedAttr("precision",
                               builder.getStringAttr(decision.precision)),
          builder.getNamedAttr("decision", builder.getStringAttr(decision.decision)),
          builder.getNamedAttr("status", builder.getStringAttr(decision.status)),
          builder.getNamedAttr("limit",
                               builder.getStringAttr(decision.limitClass())),
          builder.getNamedAttr("detail", builder.getStringAttr(decision.detail)),
          builder.getNamedAttr("jobs", builder.getI64IntegerAttr(decision.tiles)),
          builder.getNamedAttr("columns",
                               builder.getI64IntegerAttr(decision.columns)),
          builder.getNamedAttr("loc", op->getLoc()),
      }));
    });

    SmallVector<Attribute> uncovered;
    root->walk([&](Operation *op) {
      if (readRocketCandidate(op)) {
        return;
      }
      std::optional<Uncovered> u = readUncovered(op);
      if (!u) {
        return;
      }
      std::string shape = operandShapes(cast<linalg::LinalgOp>(op));
      emitRemark(op->getLoc()) << "rocket-plan: not a candidate [no_matcher] "
                               << u->kind << " " << shape << ": " << u->detail;
      uncovered.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr("kind", builder.getStringAttr(u->kind)),
          builder.getNamedAttr("shape", builder.getStringAttr(shape)),
          builder.getNamedAttr("decision", builder.getStringAttr("cpu")),
          builder.getNamedAttr("status", builder.getStringAttr("no_matcher")),
          builder.getNamedAttr("limit",
                               builder.getStringAttr(kLimitSemantics)),
          builder.getNamedAttr("detail", builder.getStringAttr(u->detail)),
          builder.getNamedAttr("loc", op->getLoc()),
      }));
    });
    if (!uncovered.empty()) {
      root->setAttr(kUncoveredAttrName, builder.getArrayAttr(uncovered));
      emitRemark(root->getLoc())
          << "rocket-plan-candidates: " << uncovered.size()
          << " contraction-shaped op(s) no matcher reads";
    }

    if (decisions.empty()) {
      return;
    }
    root->setAttr(kDecisionsAttrName, builder.getArrayAttr(decisions));
    // Location-only for the same reason: attached to the function, the note
    // would print the whole body.
    emitRemark(root->getLoc())
        << "rocket-plan-candidates: " << decisions.size()
        << " candidate(s): " << direct << " direct, " << tiled << " tiled, "
        << cpu << " cpu, " << deferred << " deferred; " << jobs
        << " hardware job(s) if every accepted candidate is claimed";
  }
};

static PassRegistration<RocketPlanCandidatesPass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
