#!/usr/bin/env bash
# Applies every patch under patches/ to an IREE source tree, in name order,
# and leaves already-applied ones alone, so it is safe to run on every
# configure. A patch that neither applies nor is already applied (an IREE or
# LLVM bump moved the code it touches) is an error: the build stops rather
# than silently going back to an unpatched IREE.
#
# A patch's directory says which repository it is for:
#
#   patches/*.patch                         iree-src itself
#   patches/third_party/<repo>/*.patch      iree-src/third_party/<repo>, a
#                                           nested submodule (llvm-project)
#
# because `git apply` run in iree-src cannot reach into a submodule. A nested
# repository that is absent or empty is skipped with a note: the runtime-only
# builds (CI's runtime-deb, debian/make-orig.sh's runtime tarball) check out
# only the submodules the runtime reads, and a compiler patch has nothing to
# do there. A compiler build cannot configure without LLVM, so it never
# reaches that skip.
#
# These are fixes we carry until they land upstream:
#
#   0001-vulkan-flush-invalidate-noncoherent-mappings.patch
#     IREE's Vulkan HAL never flushes or invalidates mappings of
#     non-coherent HOST_CACHED memory, which panvk on the Mali-G610 hands
#     out, so results come back wrong with no error. A mapping with
#     IREE_HAL_MEMORY_ACCESS_ANY (local-task's dispatch bindings) counts as
#     a read and a write.
#     agent-docs/vulkan-panvk-spike.md section 3.
#
#   0002-tooling-size-output-transfers-by-byte-length.patch
#     iree-run-module copies each result to host memory in a buffer sized by
#     the result's *allocation*, not its length. A module whose results are
#     subspans of one allocation (Qwen3-0.6B's --no-offload arm: 57 results
#     in one 92 MB buffer) asks the first device for 57 x 92 MB = 5.3 GB;
#     the rocket allocator's per-file IOVA window is 4 GB.
#
#   0003-stream-fold-uniform-operands-workload-ordinals.patch
#     --iree-stream-fold-uniform-operands rewrote an ordinal naming a
#     duplicated workload to ordinal 0, and left the count region's slice
#     op with positions the new ordinals no longer index. A dispatch that
#     captures one dynamic extent twice then sizes its workgroup count from
#     a different extent: the symbolic QDQ BERT was wrong on the CPU at
#     L >= 128 and segfaulted on the NPU at 384.
#     agent-docs/runtime-shapes-design.md, "Two bugs in the symbolic QDQ BERT".
#
#   0004-local-task-foreign-buffers.patch
#     Vulkan's queue_alloca returns IREE's local transient wrapper, and marks
#     it dealloca-queued as soon as it accepts the dealloca: before a CPU
#     dispatch in the same GPU + CPU module has used it. local-task's map of
#     the wrapper then fails ("transient buffer has been queued for
#     deallocation"). It maps the staged backing instead, as the Vulkan HAL
#     resolves its own wrappers. And a direct binding to a buffer that
#     cannot be mapped persistently (a Vulkan one) is bound late, mapped
#     only while the queue executes, rather than failing at record time.
#     agent-docs/device-placement-design.md, Phase 4, GPU + CPU.
#
#   0005-dispatch-creation-data-tiling-integer-batch-filters.patch
#     Data tiling annotates every supported contraction or none. Two flags
#     narrow it to integer contractions and to ones with a batch dimension,
#     which rocket-compiler's `--int8-data-tiling attention` (its aarch64
#     default) passes: QDQ BERT's int8 attention matmuls then run on the
#     mmt4d sdot ukernel (77.8 -> 64.6 ms), while the float and weight-bearing
#     matmuls that fail to compile when data-tiled (a dynamic-shape f32
#     batch_matmul; ResNet50 int8's --no-offload 1x1 convolutions, over the
#     stack limit) are left alone. Inert unless the flags are passed.
#     agent-docs/qdq-bert-profile.md, "Lever 1, measured".
#
#   0006-dispatch-creation-data-tiling-kinds.patch
#     A list flag, --iree-dispatch-creation-experimental-data-tiling-kinds,
#     selects contractions by element type and batch dimension
#     (integer-batch, integer-matmul, float-batch, float-matmul) and replaces
#     0005's two filters when given. rocket-compiler's --float-data-tiling
#     (its aarch64 default) passes integer-batch,float-matmul: float
#     projections and matvecs run on the mmt4d ukernel (an fp16 Gemma
#     down_proj matvec 17.0 -> 1.77 ms, bit-identical) while the f32
#     attention batch matmuls, whose packed tiles overflow the stack, are
#     left alone. Inert unless the flag is passed. rocket-compiler/src/cpu_target.rs.
#
#   0007-dispatch-creation-encoding-out-of-convolutions.patch
#     --iree-dispatch-creation-fuse-encoding-into-convolutions=false keeps a
#     data-tiled matmul's set_encoding out of a dispatch holding a
#     convolution. Fused, ResNet's 3x3 convolutions store into the packed
#     layout with a padding loop and split unevenly across workers
#     (--no-offload ResNet50 833 -> 953 ms); unfused, 779 ms. On by default
#     (IREE's behaviour); --float-data-tiling passes it off.
#
#   third_party/llvm-project/0001-linalg-push-unpack-through-pad-dynamic-dims.patch
#     MLIR's PushDownUnPackThroughPadOp builds a static tensor.empty for a
#     pad with a dynamic extent, so every model imported with symbolic
#     height/width fails in the spec's channels-last conversion.
#     agent-docs/runtime-shapes-design.md, W1.
#
# host-aarch64/CMakeLists.txt runs this at every configure, and
# configure-compiler-host.sh (and so CI, the nightly and the .deb) and
# configure-compiler-vulkan.sh run it before configuring. By hand:
#
#   iree-build/apply-iree-patches.sh [IREE_SOURCE_DIR]   (default: iree-src)
#
# Applying edits the submodules' working trees, so `git status` shows them
# modified. That is expected; `git submodule update` reverts it and the next
# configure (or this script) puts it back.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-${ROOT}/iree-src}"

if [[ ! -f "${SRC}/runtime/version.json" ]]; then
  echo "apply-iree-patches: ${SRC} is not an IREE checkout" >&2
  echo "  (initialize it: git submodule update --init iree-build/iree-src)" >&2
  exit 1
fi

# `git apply` where git is installed; otherwise `patch`, which dpkg-dev pulls
# in, so a Debian build (whose Build-Depends has no git) can run this too.
# Both refuse a hunk that needs fuzz, so "applies" means the same thing.
# Each takes the patch and the directory it applies in.
if command -v git >/dev/null 2>&1; then
  is_applied() { git -C "$2" apply --reverse --check "$1" 2>/dev/null; }
  applies() { git -C "$2" apply --check "$1" 2>/dev/null; }
  apply() { git -C "$2" apply "$1"; }
  explain() { git -C "$2" apply --check "$1" >&2 || true; }
else
  is_applied() { patch -d "$2" -p1 -R -F0 -f -s --dry-run <"$1" >/dev/null 2>&1; }
  applies() { patch -d "$2" -p1 -N -F0 -f -s --dry-run <"$1" >/dev/null 2>&1; }
  apply() { patch -d "$2" -p1 -N -F0 -f -s <"$1"; }
  explain() { patch -d "$2" -p1 -N -F0 -f --dry-run <"$1" >&2 || true; }
fi

# apply_one PATCH TARGET_DIR LABEL
apply_one() {
  local patch="$1" target="$2" name="$3"
  if is_applied "${patch}" "${target}"; then
    echo "apply-iree-patches: ${name}: already applied"
  elif applies "${patch}" "${target}"; then
    apply "${patch}" "${target}"
    echo "apply-iree-patches: ${name}: applied"
  else
    echo "apply-iree-patches: ${name} does not apply to ${target}:" >&2
    explain "${patch}" "${target}"
    echo "  Rebase the patch onto this tree, or drop it if upstream has the fix." >&2
    exit 1
  fi
}

shopt -s nullglob
for patch in "${ROOT}"/patches/*.patch; do
  apply_one "${patch}" "${SRC}" "$(basename "${patch}")"
done
for dir in "${ROOT}"/patches/third_party/*/; do
  repo="$(basename "${dir}")"
  target="${SRC}/third_party/${repo}"
  if [[ ! -d "${target}" ]] || [[ -z "$(ls -A "${target}")" ]]; then
    echo "apply-iree-patches: third_party/${repo}: not checked out, skipping its patches"
    continue
  fi
  for patch in "${dir}"*.patch; do
    apply_one "${patch}" "${target}" "third_party/${repo}/$(basename "${patch}")"
  done
done
