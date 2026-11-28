#!/usr/bin/env bash
# Applies every patches/*.patch to an IREE source tree, in name order, and
# leaves already-applied ones alone, so it is safe to run on every configure.
# A patch that neither applies nor is already applied (an IREE bump moved the
# code it touches) is an error: the build stops rather than silently going
# back to an unpatched IREE.
#
# These are fixes we carry until they land upstream. Today that is one:
#
#   0001-vulkan-flush-invalidate-noncoherent-mappings.patch
#     IREE's Vulkan HAL never flushes or invalidates mappings of
#     non-coherent HOST_CACHED memory, which panvk on the Mali-G610 hands
#     out, so results come back wrong with no error.
#     agent-docs/vulkan-panvk-spike.md section 3.
#
# host-aarch64/CMakeLists.txt runs this at configure time when
# ROCKET_WITH_VULKAN is ON, and configure-compiler-vulkan.sh runs it before
# configuring. By hand:
#
#   iree-build/apply-iree-patches.sh [IREE_SOURCE_DIR]   (default: iree-src)
#
# Applying edits the iree-src submodule's working tree, so `git status` shows
# it modified. That is expected; `git submodule update` reverts it and the next
# configure (or this script) puts it back.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-${ROOT}/iree-src}"

if [[ ! -f "${SRC}/runtime/version.json" ]]; then
  echo "apply-iree-patches: ${SRC} is not an IREE checkout" >&2
  echo "  (initialize it: git submodule update --init iree-build/iree-src)" >&2
  exit 1
fi

shopt -s nullglob
for patch in "${ROOT}"/patches/*.patch; do
  name="$(basename "${patch}")"
  if git -C "${SRC}" apply --reverse --check "${patch}" 2>/dev/null; then
    echo "apply-iree-patches: ${name}: already applied"
  elif git -C "${SRC}" apply --check "${patch}" 2>/dev/null; then
    git -C "${SRC}" apply "${patch}"
    echo "apply-iree-patches: ${name}: applied"
  else
    echo "apply-iree-patches: ${name} does not apply to ${SRC}:" >&2
    git -C "${SRC}" apply --check "${patch}" >&2 || true
    echo "  Rebase the patch onto this IREE, or drop it if upstream has the fix." >&2
    exit 1
  fi
done
