// Copyright 2026
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// GPU sections beside a CPU fallback (agent-docs/device-placement-design.md,
// Phase 4, "GPU + CPU"): `rocket-compiler --gpu --cpu --place 'gpu ...'`.
//
// When the GPU is the only device off the NPU, a GPU section needs nothing
// of its own: every dispatch the NPU does not claim goes to the one fallback
// device, and that device *is* the GPU. With a CPU in the set as well, the
// GPU is a section device, and three things have to be true that nothing in
// IREE makes true on its own:
//
// 1. **The GPU device has to survive.** IREE creates a global per
//    `--iree-hal-target-device`, and global optimization deletes every one
//    nothing references. Until the pin runs at `flow`, nothing does.
// 2. **Dispatch formation must not fuse across the boundary.** A CPU-section
//    elementwise op folded into a GPU softmax's dispatch would make the
//    placement impossible to keep.
// 3. **Stream has to know the two devices share memory.** Without a topology
//    link, an allocation both devices touch is placed
//    `#hal.device.optimal<[@cpu_device, @gpu_device]>`, and
//    `hal.allocator.resolve_memory_properties` on that fails to legalize.
//
// This pass does all three, right after preprocessing (the driver runs it by
// name, like the pin): it puts a `flow.tensor.transfer` to the GPU on every
// tensor a GPU-section op reads from outside its section, and one to the
// CPU on every result read outside it; and it adds GPU <-> CPU links to the
// module's `stream.topology`, with GPU <-> NPU links too when the spec has
// already linked an NPU. IREE's own transfer is the boundary because it is
// what Stream understands; with the topology saying the memory is shared,
// Stream elides the copies it would otherwise make, so the transfers cost
// nothing at run time.
//
// It also puts the module's inputs and outputs on the GPU: every
// `hal.tensor.import` and `hal.tensor.export` gets the GPU's affinity. A
// caller allocates its buffers from its lead device, and that has to be the
// GPU, because the Vulkan HAL refuses another driver's buffers while
// local-task maps Vulkan's. An output the CPU computed would otherwise be a
// local-task allocation, which the caller then cannot copy with the GPU
// (`iree-run-module` copies results to the host on its lead device).
//
// The pin (`rocket-pin-unclaimed-dispatches{gpu-device=...}`) then puts each
// dispatch whose location names a GPU-section node on the GPU.
//
// Constants, `tensor.empty` and global loads get no transfer: they are
// placed with their consumer, and a transfer in front of a weight would only
// stand between it and constant folding.
//
// Without a GPU section in `rocket.sections` the pass changes nothing.

#include "RocketSections.h"

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::HAL {
namespace {

constexpr StringLiteral kTopologyAttrName = "stream.topology";

/// The device every node `op`'s location names was placed on, when they all
/// agree and that device is the GPU. A location naming nodes on two devices
/// is left alone: the check after the pin reports it, by node.
bool inGpuSection(Operation *op, DictionaryAttr sections) {
  SmallVector<StringRef> names;
  rocketCollectNodeNames(op->getLoc(), names);
  bool gpu = false;
  for (StringRef name : names) {
    auto device = dyn_cast_or_null<StringAttr>(sections.get(name));
    if (!device) {
      continue;
    }
    if (device.getValue() != "gpu") {
      return false;
    }
    gpu = true;
  }
  return gpu;
}

/// Producers that are placed with their consumer and need no transfer.
bool placedWithConsumer(Value value) {
  Operation *def = value.getDefiningOp();
  if (!def) {
    return false;
  }
  return def->hasTrait<OpTrait::ConstantLike>() ||
         isa<tensor::EmptyOp, IREE::Util::GlobalLoadOpInterface>(def);
}

/// `op`'s ancestor directly in `block`, or null.
Operation *ancestorIn(Block *block, Operation *op) {
  while (op && op->getBlock() != block) {
    op = op->getParentOp();
  }
  return op;
}

struct RocketAssignSectionsPass
    : public PassWrapper<RocketAssignSectionsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RocketAssignSectionsPass)

  RocketAssignSectionsPass() = default;
  RocketAssignSectionsPass(const RocketAssignSectionsPass &other)
      : PassWrapper(other) {}

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<IREE::Flow::FlowDialect, IREE::HAL::HALDialect>();
  }

  StringRef getArgument() const final { return "rocket-assign-sections"; }
  StringRef getDescription() const final {
    return "Puts flow.tensor.transfer ops on the boundaries of the GPU "
           "sections rocket.sections names, and links the GPU to the CPU "
           "(and the NPU) in stream.topology.";
  }

  Option<std::string> gpuDevice{*this, "gpu-device",
                                llvm::cl::desc("The GPU's device global."),
                                llvm::cl::init("")};
  Option<std::string> cpuDevice{
      *this, "cpu-device",
      llvm::cl::desc("The fallback device global, which every op outside a "
                     "GPU section runs on (unless the NPU claims it)."),
      llvm::cl::init("")};
  Option<std::string> rocketDevice{
      *this, "rocket-device",
      llvm::cl::desc("The NPU's device global, linked to the GPU when the "
                     "topology already links it to the CPU; empty without "
                     "an NPU."),
      llvm::cl::init("")};

  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (gpuDevice.empty() || cpuDevice.empty()) {
      module.emitError() << "rocket-assign-sections needs gpu-device and "
                            "cpu-device";
      return signalPassFailure();
    }
    auto sections = module->getAttrOfType<DictionaryAttr>(kRocketSectionsAttrName);
    if (!sections) {
      return;
    }
    MLIRContext *context = &getContext();
    auto affinity = [&](StringRef device) {
      return parseAttribute(("#hal.device.affinity<@" + device + ">").str(),
                            context);
    };
    Attribute toGpu = affinity(gpuDevice);
    Attribute toCpu = affinity(cpuDevice);

    unsigned inbound = 0;
    unsigned outbound = 0;
    module.walk([&](IREE::Util::FuncOp func) {
      for (Block &block : func.getBody()) {
        SmallVector<Operation *> sectionOps;
        llvm::SmallPtrSet<Operation *, 16> inSection;
        for (Operation &op : block) {
          if (inGpuSection(&op, sections)) {
            sectionOps.push_back(&op);
            inSection.insert(&op);
          }
        }
        // One transfer per value crossing in, shared by every reader in the
        // section.
        llvm::DenseMap<Value, Value> transferred;
        for (Operation *op : sectionOps) {
          for (OpOperand &operand : op->getOpOperands()) {
            Value value = operand.get();
            if (!isa<RankedTensorType>(value.getType()) ||
                placedWithConsumer(value)) {
              continue;
            }
            Operation *def = value.getDefiningOp();
            if (def && inSection.contains(ancestorIn(&block, def))) {
              continue;
            }
            auto [it, inserted] = transferred.try_emplace(value, Value());
            if (inserted) {
              OpBuilder builder(context);
              if (def) {
                builder.setInsertionPointAfter(def);
              } else {
                builder.setInsertionPointToStart(&block);
              }
              it->second = IREE::Flow::TensorTransferOp::create(
                  builder, op->getLoc(), value, toGpu);
              ++inbound;
            }
            operand.set(it->second);
          }
        }
        for (Operation *op : sectionOps) {
          for (OpResult result : op->getResults()) {
            if (!isa<RankedTensorType>(result.getType())) {
              continue;
            }
            SmallVector<OpOperand *> outside;
            for (OpOperand &use : result.getUses()) {
              if (!inSection.contains(ancestorIn(&block, use.getOwner()))) {
                outside.push_back(&use);
              }
            }
            if (outside.empty()) {
              continue;
            }
            OpBuilder builder(context);
            builder.setInsertionPointAfter(op);
            Value back = IREE::Flow::TensorTransferOp::create(
                builder, op->getLoc(), result, toCpu);
            for (OpOperand *use : outside) {
              use->set(back);
            }
            ++outbound;
          }
        }
      }
    });
    if (inbound == 0 && outbound == 0) {
      return;
    }

    module.walk([&](Operation *op) {
      if (auto import = dyn_cast<IREE::HAL::TensorImportOp>(op)) {
        if (!import.getAffinityAttr()) {
          import.setAffinityAttr(toGpu);
        }
      } else if (auto exported = dyn_cast<IREE::HAL::TensorExportOp>(op)) {
        if (!exported.getAffinityAttr()) {
          exported.setAffinityAttr(toGpu);
        }
      }
    });

    // Links: whatever the spec wrote (NPU <-> CPU when it offloaded
    // something), plus GPU <-> CPU, plus GPU <-> NPU when the NPU is linked.
    SmallVector<DeviceLinkAttr> links;
    bool npuLinked = false;
    if (auto existing = module->getAttrOfType<DeviceTopologyAttr>(kTopologyAttrName)) {
      for (DeviceLinkAttr link : existing.getLinks()) {
        links.push_back(link);
        npuLinked |= !rocketDevice.empty() &&
                     (link.getSourceDevice().getRootReference() == rocketDevice ||
                      link.getTargetDevice().getRootReference() == rocketDevice);
      }
    }
    auto addLink = [&](StringRef from, StringRef to) {
      auto source = FlatSymbolRefAttr::get(context, from);
      auto target = FlatSymbolRefAttr::get(context, to);
      for (DeviceLinkAttr link : links) {
        if (link.getSourceDevice() == source && link.getTargetDevice() == target) {
          return;
        }
      }
      links.push_back(DeviceLinkAttr::get(context, source, target,
                                          /*unified_memory=*/true,
                                          /*transparent_access=*/true,
                                          /*extra_properties=*/DictionaryAttr()));
    };
    addLink(gpuDevice, cpuDevice);
    addLink(cpuDevice, gpuDevice);
    if (npuLinked) {
      addLink(gpuDevice, rocketDevice);
      addLink(rocketDevice, gpuDevice);
    }
    module->setAttr(kTopologyAttrName, DeviceTopologyAttr::get(context, links));
  }
};

static PassRegistration<RocketAssignSectionsPass> reg;

} // namespace
} // namespace mlir::iree_compiler::IREE::HAL
