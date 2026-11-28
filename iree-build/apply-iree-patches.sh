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
# because `git apply` run in iree-src cannot reach into a submodule.
#
# These are fixes we carry until they land upstream. Today that is two:
#
#   0001-vulkan-flush-invalidate-noncoherent-mappings.patch
#     IREE's Vulkan HAL never flushes or invalidates mappings of
#     non-coherent HOST_CACHED memory, which panvk on the Mali-G610 hands
#     out, so results come back wrong with no error.
#     agent-docs/vulkan-panvk-spike.md section 3.
#
#   third_party/llvm-project/0001-linalg-push-unpack-through-pad-dynamic-dims.patch
#     MLIR's PushDownUnPackThroughPadOp builds a static tensor.empty for a
#     pad with a dynamic extent, so every model imported with symbolic
#     height/width fails in the spec's channels-last conversion.
#     agent-docs/runtime-shapes-design.md, W1.
#
# configure-compiler-host.sh (and so CI, the nightly and the .deb) and
# configure-compiler-vulkan.sh run this before configuring, and
# host-aarch64/CMakeLists.txt runs it at configure time when
# ROCKET_WITH_VULKAN is ON. By hand:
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

# apply_one PATCH TARGET_DIR LABEL
apply_one() {
  local patch="$1" target="$2" name="$3"
  if git -C "${target}" apply --reverse --check "${patch}" 2>/dev/null; then
    echo "apply-iree-patches: ${name}: already applied"
  elif git -C "${target}" apply --check "${patch}" 2>/dev/null; then
    git -C "${target}" apply "${patch}"
    echo "apply-iree-patches: ${name}: applied"
  else
    echo "apply-iree-patches: ${name} does not apply to ${target}:" >&2
    git -C "${target}" apply --check "${patch}" >&2 || true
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
  if [[ ! -d "${target}" ]]; then
    echo "apply-iree-patches: ${target} does not exist (submodule not initialized?)" >&2
    exit 1
  fi
  for patch in "${dir}"*.patch; do
    apply_one "${patch}" "${target}" "third_party/${repo}/$(basename "${patch}")"
  done
done
