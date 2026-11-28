#!/usr/bin/env bash
# Applies every patches/*.patch to an IREE source tree, in name order, and
# leaves already-applied ones alone, so it is safe to run on every configure.
# A patch that neither applies nor is already applied (an IREE bump moved the
# code it touches) is an error: the build stops rather than silently going
# back to an unpatched IREE.
#
# These are fixes we carry until they land upstream:
#
#   0001-vulkan-flush-invalidate-noncoherent-mappings.patch
#     IREE's Vulkan HAL never flushes or invalidates mappings of
#     non-coherent HOST_CACHED memory, which panvk on the Mali-G610 hands
#     out, so results come back wrong with no error.
#     agent-docs/vulkan-panvk-spike.md section 3.
#
#   0002-tooling-size-output-transfers-by-byte-length.patch
#     iree-run-module copies each result to host memory in a buffer sized by
#     the result's *allocation*, not its length. A module whose results are
#     subspans of one allocation (Qwen3-0.6B's --no-offload arm: 57 results
#     in one 92 MB buffer) asks the first device for 57 x 92 MB = 5.3 GB;
#     the rocket allocator's per-file IOVA window is 4 GB.
#
# host-aarch64/CMakeLists.txt runs this at every configure, and
# configure-compiler-vulkan.sh runs it before configuring. By hand:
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

# `git apply` where git is installed; otherwise `patch`, which dpkg-dev pulls
# in, so a Debian build (whose Build-Depends has no git) can run this too.
# Both refuse a hunk that needs fuzz, so "applies" means the same thing.
if command -v git >/dev/null 2>&1; then
  is_applied() { git -C "${SRC}" apply --reverse --check "$1" 2>/dev/null; }
  applies() { git -C "${SRC}" apply --check "$1" 2>/dev/null; }
  apply() { git -C "${SRC}" apply "$1"; }
  explain() { git -C "${SRC}" apply --check "$1" >&2 || true; }
else
  is_applied() { patch -d "${SRC}" -p1 -R -F0 -f -s --dry-run <"$1" >/dev/null 2>&1; }
  applies() { patch -d "${SRC}" -p1 -N -F0 -f -s --dry-run <"$1" >/dev/null 2>&1; }
  apply() { patch -d "${SRC}" -p1 -N -F0 -f -s <"$1"; }
  explain() { patch -d "${SRC}" -p1 -N -F0 -f --dry-run <"$1" >&2 || true; }
fi

shopt -s nullglob
for patch in "${ROOT}"/patches/*.patch; do
  name="$(basename "${patch}")"
  if is_applied "${patch}"; then
    echo "apply-iree-patches: ${name}: already applied"
  elif applies "${patch}"; then
    apply "${patch}"
    echo "apply-iree-patches: ${name}: applied"
  else
    echo "apply-iree-patches: ${name} does not apply to ${SRC}:" >&2
    explain "${patch}"
    echo "  Rebase the patch onto this IREE, or drop it if upstream has the fix." >&2
    exit 1
  fi
done
