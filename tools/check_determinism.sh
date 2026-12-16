#!/usr/bin/env bash
# "Same model, same bytes": compiles one input twice and fails unless the two
# .vmfb files are byte-identical (agent-docs/device-placement-design.md,
# "Determinism contract", Phase 0 gate).
#
# The second compile differs from the first in everything the contract says
# must not matter:
#   - the input is a copy, under another name, in another directory, and is
#     named by a relative path instead of an absolute one;
#   - the transform spec is a copy at another path (when --transform-spec is
#     given; otherwise both use the installed one);
#   - the working directory is another one;
#   - it runs on one CPU (`taskset -c 0`), which caps LLVM's and MLIR's thread
#     pools at one thread, against every CPU for the first.
# Then `strings` must not find either directory, either input file name or the
# spec's directory in the output.
#
# usage: tools/check_determinism.sh [--transform-spec SPEC] ROCKET INPUT.mlir [-- EXTRA_FLAGS...]
#
# ROCKET is a `rocket` command: an installed one, or tools/rocket in a source
# checkout.
#
# EXTRA_FLAGS go to both compiles, e.g. `-- --no-offload`. Exit status 0 means
# identical and clean; 1 means a difference or a leaked path; anything else is
# a compile that failed.
set -euo pipefail

spec=""
if [ "${1:-}" = "--transform-spec" ]; then
  spec=$(realpath "$2")
  shift 2
fi
if [ $# -lt 2 ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 2
fi
compiler=$(realpath "$1")
input=$(realpath "$2")
shift 2
if [ "${1:-}" = "--" ]; then
  shift
fi
extra=("$@")

work=$(mktemp -d "${TMPDIR:-/tmp}/rocket-determinism.XXXXXX")
trap 'rm -rf "$work"' EXIT
first="$work/first-run"
second="$work/second/run/elsewhere"
mkdir -p "$first" "$second/models" "$second/specs"
cp "$input" "$first/model.mlir"
cp "$input" "$second/models/renamed-copy.mlir"

spec_args_first=()
spec_args_second=()
if [ -n "$spec" ]; then
  mkdir -p "$first/spec"
  cp "$spec" "$first/spec/rocket_conv2d_transform_spec.mlir"
  cp "$spec" "$second/specs/rocket_conv2d_transform_spec.mlir"
  spec_args_first=(--transform-spec "$first/spec/rocket_conv2d_transform_spec.mlir")
  spec_args_second=(--transform-spec specs/rocket_conv2d_transform_spec.mlir)
fi

echo "== compile 1: absolute path, $(nproc) CPU(s), cwd $first"
(cd "$first" && "$compiler" compile "$first/model.mlir" --output "$work/first.vmfb" \
  "${spec_args_first[@]}" "${extra[@]}" >"$work/first.log" 2>&1) || {
  tail -n 40 "$work/first.log"; echo "error: compile 1 failed"; exit 3; }

echo "== compile 2: relative path to a renamed copy, 1 CPU, cwd $second"
(cd "$second" && taskset -c 0 "$compiler" compile models/renamed-copy.mlir \
  --output "$work/second.vmfb" "${spec_args_second[@]}" "${extra[@]}" >"$work/second.log" 2>&1) || {
  tail -n 40 "$work/second.log"; echo "error: compile 2 failed"; exit 3; }

a=$(sha256sum "$work/first.vmfb" | cut -d' ' -f1)
b=$(sha256sum "$work/second.vmfb" | cut -d' ' -f1)
echo "first   $a  ($(stat -c %s "$work/first.vmfb") bytes)"
echo "second  $b  ($(stat -c %s "$work/second.vmfb") bytes)"

status=0
if [ "$a" != "$b" ]; then
  echo "error: the two modules differ in $(cmp -l "$work/first.vmfb" "$work/second.vmfb" 2>/dev/null | wc -l) byte(s)"
  status=1
fi

leaks=("$work" "model.mlir" "renamed-copy" "first-run" "elsewhere")
if [ -n "$spec" ]; then
  leaks+=("$(dirname "$spec")")
fi
for vmfb in "$work/first.vmfb" "$work/second.vmfb"; do
  for leak in "${leaks[@]}"; do
    if strings "$vmfb" | grep -qF -- "$leak"; then
      echo "error: $(basename "$vmfb") contains \"$leak\":"
      strings "$vmfb" | grep -F -- "$leak" | head -n 3 | cut -c1-200
      status=1
    fi
  done
done

if [ $status -eq 0 ]; then
  echo "ok: identical, and no path in either module"
fi
exit $status
