#!/usr/bin/env python3
"""Run dense and depthwise convolution regression gates on an RK3588 board.

This runs two independent checks:

1. iree-rocket-hal's raw ConvPlan/NPU dense-coefficient and exact int32
   accumulator oracle matrices.
2. Dense and depthwise convolutions compiled twice from MLIR:
   once for the host CPU and once for Rocket. The Rocket VMFB is executed
   through iree-run-module on the board and compared with the CPU VMFB.

The command exits nonzero if building, board execution, or comparison fails.
Some cases put two Rocket dispatches in one function so they share a command
buffer, which is what a real model does. One of those, `mixed_int8_then_depthwise`,
was a `known_failure` until 2026-09-05 -- it hung the NPU, 8 of 8 runs -- and is
now an ordinary gating case: ISSUES.md C8's fix (BRDMA left fetching on the
int32-accumulator path) was its cause too, and it has been exact 3 of 3 since.
A `known_failure` entry is still run and reported without failing the gate, and
the gate *does* fail if one starts passing, so such an entry cannot go stale.

`--only FUNCTION` (repeatable) runs a subset. The NPU's state is order-dependent
enough that one case can leave the device sick for the next, so a filter is how
a single case gets a clean verdict.

It requires Python numpy, ssh/scp access to the board, the aarch64 Rust target,
and built host/aarch64 IREE tools in their normal repository locations.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import numpy as np

from typing import NamedTuple, Sequence


ROOT = Path(__file__).resolve().parents[1]

# `KEY=VALUE` settings prefixed (via `env`) to every board run of the compiled
# module, from `--board-env`. How a driver knob such as `ROCKET_NPU_CORES=3`
# reaches the board without a shell profile the ssh session would not read.
BOARD_ENV: list[str] = []
RAW_TESTS = (
    "dense_coefficient_vgg_blocks_match_oracle",
    "int8_accumulator_regression_matrix_matches_oracle",
)
REMOTE_PREFIX = "/tmp/iree-rocket-conv-regression."

CONV_MLIR = """\
func.func @main(%input: tensor<1x32x32x512xf16>, %filter: tensor<3x3x512x512xf16>, %init: tensor<1x30x30x512xf32>) -> tensor<1x30x30x512xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x32x32x512xf16>, tensor<3x3x512x512xf16>)
      outs(%init : tensor<1x30x30x512xf32>) -> tensor<1x30x30x512xf32>
  return %0 : tensor<1x30x30x512xf32>
}

// `Cout` at the 2026-09-09 ceiling, 4096, on a real two-dimensional image
// rather than the height-one row the matmul gate's `matmul_k_n_4096` covers.
// Both ride the same `MAX_OUTPUT_CHANNELS`, but they reach it through
// different geometry: the FC lowering programs height one, and a conv at
// 8x8 exercises the row/column partition alongside the widened kernel count.
// The raw oracle measured this shape class (`fp16/cout/7/1/448/4096` and
// `fp16/cout/14/1/4096/4096`, `onehot`-free `Selectors`, 0 mismatches);
// this is the compiled path over the same ground.
func.func @dense_fp16_cout4096(%input: tensor<1x8x8x256xf16>, %filter: tensor<1x1x256x4096xf16>, %init: tensor<1x8x8x4096xf32>) -> tensor<1x8x8x4096xf32> {
  %0 = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x8x8x256xf16>, tensor<1x1x256x4096xf16>)
      outs(%init : tensor<1x8x8x4096xf32>) -> tensor<1x8x8x4096xf32>
  return %0 : tensor<1x8x8x4096xf32>
}

// Cin=3 exercises the dense (Cin<=4) ARGB feature path -- the only one that
// hands an IREE buffer to the NPU directly instead of staging it through
// driver-owned scratch, and so the only one needing its own
// sync-for-device before the dispatch reads it.
//
// Deliberately written as f32 NCHW, unlike the f16 NHWC cases above. The
// spec's channels-last and f16-demotion passes then put a CPU dispatch
// immediately before the Rocket one, so the feature buffer the NPU reads was
// just written by the CPU and is still dirty in cache. That producer edge is
// the trigger: the same convolution taking its input straight from an entry
// point argument passes either way, because IREE's upload path syncs it. It
// is also the real network-stem shape.
func.func @dense_cin3(%input: tensor<1x3x34x34xf32>, %filter: tensor<16x3x3x3xf32>, %init: tensor<1x16x32x32xf32>) -> tensor<1x16x32x32xf32> {
  %0 = linalg.conv_2d_nchw_fchw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x3x34x34xf32>, tensor<16x3x3x3xf32>)
      outs(%init : tensor<1x16x32x32xf32>) -> tensor<1x16x32x32xf32>
  return %0 : tensor<1x16x32x32xf32>
}

func.func @depthwise(%input: tensor<1x8x8x40xf16>, %filter: tensor<3x3x40xf16>, %init: tensor<1x6x6x40xf32>) -> tensor<1x6x6x40xf32> {
  %0 = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x8x8x40xf16>, tensor<3x3x40xf16>)
      outs(%init : tensor<1x6x6x40xf32>) -> tensor<1x6x6x40xf32>
  return %0 : tensor<1x6x6x40xf32>
}

// Wide fp16 depthwise, at the channel counts the admission envelope moved
// for on 2026-09-09 (rocket-core's `admission` module, fp16 depthwise
// 512 -> 1536). These are the measurement that number stands on, so they
// are compiled end to end rather than probed through the HAL: the point is
// that a *model* at these widths is right, not that `ConvPlan` will program
// them.
//
// C=576 and C=960 are MobileNetV2's own two widest depthwise convolutions,
// at their real extents; both were on the CPU under the old 512 for want of
// a number. C=1536 is the new ceiling, at stride 1 and at stride 2, where
// the plan is multi-tile (3 tiles at 14x14 s1, 13 at 28x28 s2), so a
// tile-boundary fault at width cannot hide.
//
// Authored in f16, like the mixed cases below and for the same reason:
// `rocket-demote-conv-inputs-to-f16` deliberately leaves depthwise alone, so
// an f32 spelling would sit on the CPU and the differential would compare
// the CPU with itself.
func.func @depthwise_fp16_c576(%input: tensor<1x16x16x576xf16>, %filter: tensor<3x3x576xf16>, %init: tensor<1x14x14x576xf32>) -> tensor<1x14x14x576xf32> {
  %0 = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x16x16x576xf16>, tensor<3x3x576xf16>)
      outs(%init : tensor<1x14x14x576xf32>) -> tensor<1x14x14x576xf32>
  return %0 : tensor<1x14x14x576xf32>
}

func.func @depthwise_fp16_c960(%input: tensor<1x9x9x960xf16>, %filter: tensor<3x3x960xf16>, %init: tensor<1x7x7x960xf32>) -> tensor<1x7x7x960xf32> {
  %0 = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x9x9x960xf16>, tensor<3x3x960xf16>)
      outs(%init : tensor<1x7x7x960xf32>) -> tensor<1x7x7x960xf32>
  return %0 : tensor<1x7x7x960xf32>
}

func.func @depthwise_fp16_c1536(%input: tensor<1x16x16x1536xf16>, %filter: tensor<3x3x1536xf16>, %init: tensor<1x14x14x1536xf32>) -> tensor<1x14x14x1536xf32> {
  %0 = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x16x16x1536xf16>, tensor<3x3x1536xf16>)
      outs(%init : tensor<1x14x14x1536xf32>) -> tensor<1x14x14x1536xf32>
  return %0 : tensor<1x14x14x1536xf32>
}

// NCHW, unlike the three above, because that is the only layout the fp16
// depthwise stride-2 matcher exists in -- the NHWC depthwise matchers are
// stride 1 only. The `mixed_*_then_depthwise` cases below spell their
// stride-2 depthwise the same way for the same reason.
func.func @depthwise_fp16_c1536_s2(%input: tensor<1x1536x29x29xf16>, %filter: tensor<1536x3x3xf16>, %init: tensor<1x1536x14x14xf32>) -> tensor<1x1536x14x14xf32> {
  %0 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x1536x29x29xf16>, tensor<1536x3x3xf16>)
      outs(%init : tensor<1x1536x14x14xf32>) -> tensor<1x1536x14x14xf32>
  return %0 : tensor<1x1536x14x14xf32>
}

// The int8 cases below are written in the *quantized* form an ONNX
// ConvInteger model arrives in, with a non-zero input zero point and a zero
// weight zero point (what ORT's quantize_dynamic always produces). That is
// deliberate: it is the only way to exercise the whole int8 offload chain --
// rocket-transpose-quantized-conv-to-nhwc, then
// iree-global-opt-quantized-conv-to-conv folding the zero point into a CPU
// correction, then the int8_accumulator dispatch. Handing the harness an
// already-folded plain i8 convolution would skip every part of that.
//
// The zero points are constants rather than function arguments only so these
// keep the (input, filter, init) signature the rest of the harness expects;
// the fold does not care whether they are constant.
//
// Dense arrives NCHW, matching what torch-mlir emits for ConvInteger, so the
// transpose pass is on the path. Depthwise arrives NHWC, for the same reason.

func.func @dense_int8(%input: tensor<1x64x32x32xi8>, %filter: tensor<128x64x1x1xi8>, %init: tensor<1x128x32x32xi32>) -> tensor<1x128x32x32xi32> {
  %izp = arith.constant 7 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x64x32x32xi8>, tensor<128x64x1x1xi8>, i32, i32)
      outs(%init : tensor<1x128x32x32xi32>) -> tensor<1x128x32x32xi32>
  return %0 : tensor<1x128x32x32xi32>
}

// This sits exactly on the dense 3x3 matcher's measured-good Cin ceiling.
// Cin=33 is hardware-proven wrong and covered as a CPU-fallback boundary by
// rocket_int8_match_boundaries.mlir; Cin=32 must remain an exact Rocket
// differential so the accepted side cannot regress independently.
func.func @dense_int8_3x3(%input: tensor<1x32x34x34xi8>, %filter: tensor<64x32x3x3xi8>, %init: tensor<1x64x32x32xi32>) -> tensor<1x64x32x32xi32> {
  %izp = arith.constant 11 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x32x34x34xi8>, tensor<64x32x3x3xi8>, i32, i32)
      outs(%init : tensor<1x64x32x32xi32>) -> tensor<1x64x32x32xi32>
  return %0 : tensor<1x64x32x32xi32>
}

// These two cases isolate the matcher's currently accepted Cout=512 edge.
// Cin stays deliberately small so a failure characterizes the output-channel
// limit rather than either of the independently measured Cin limits above.
// Cout above the old 512 cap. 88->528 is a real MobileNetV2 shape (four of
// them), and 768 is the corpus extent -- both were rejected outright before
// MAX_OUTPUT_CHANNELS was raised, so this is the guard on that range.
func.func @dense_int8_cout768_1x1(%input: tensor<1x88x32x32xi8>, %filter: tensor<768x88x1x1xi8>, %init: tensor<1x768x32x32xi32>) -> tensor<1x768x32x32xi32> {
  %izp = arith.constant 7 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x88x32x32xi8>, tensor<768x88x1x1xi8>, i32, i32)
      outs(%init : tensor<1x768x32x32xi32>) -> tensor<1x768x32x32xi32>
  return %0 : tensor<1x768x32x32xi32>
}

func.func @dense_int8_cout512_1x1(%input: tensor<1x16x32x32xi8>, %filter: tensor<512x16x1x1xi8>, %init: tensor<1x512x32x32xi32>) -> tensor<1x512x32x32xi32> {
  %izp = arith.constant 13 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x16x32x32xi8>, tensor<512x16x1x1xi8>, i32, i32)
      outs(%init : tensor<1x512x32x32xi32>) -> tensor<1x512x32x32xi32>
  return %0 : tensor<1x512x32x32xi32>
}

func.func @dense_int8_cout512_3x3(%input: tensor<1x16x34x34xi8>, %filter: tensor<512x16x3x3xi8>, %init: tensor<1x512x32x32xi32>) -> tensor<1x512x32x32xi32> {
  %izp = arith.constant -9 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x16x34x34xi8>, tensor<512x16x3x3xi8>, i32, i32)
      outs(%init : tensor<1x512x32x32xi32>) -> tensor<1x512x32x32xi32>
  return %0 : tensor<1x512x32x32xi32>
}

func.func @depthwise_int8(%input: tensor<1x34x34x64xi8>, %filter: tensor<3x3x64xi8>, %init: tensor<1x32x32x64xi32>) -> tensor<1x32x32x64xi32> {
  %izp = arith.constant -5 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.depthwise_conv_2d_nhwc_hwc_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x34x34x64xi8>, tensor<3x3x64xi8>, i32, i32)
      outs(%init : tensor<1x32x32x64xi32>) -> tensor<1x32x32x64xi32>
  return %0 : tensor<1x32x32x64xi32>
}

// The three functions below put *two* Rocket dispatches in one function, so
// they share a command buffer -- what a real model does and what no other
// case here covers. Each convolution is independent (no data flows between
// them), so a difference cannot be explained by one feeding the other.
//
// The depthwise ones are authored directly in f16 rather than f32: the
// matchers require f16/f16/f32 typing, and rocket-demote-conv-inputs-to-f16
// deliberately does not demote depthwise (see its scope comment), so writing
// f32 here would leave the depthwise on the CPU and test nothing.
//
// `mixed_int8_then_depthwise` used to hang the NPU here (8/8). Its cause was
// ISSUES.md C8 -- BRDMA left fetching on the int32-accumulator path -- and it
// gates normally since that was fixed on 2026-09-05.
func.func @mixed_int8_then_depthwise(%qi: tensor<1x64x32x32xi8>, %qf: tensor<128x64x1x1xi8>, %qo: tensor<1x128x32x32xi32>, %di: tensor<1x144x113x113xf16>, %df: tensor<144x3x3xf16>, %do: tensor<1x144x56x56xf32>) -> (tensor<1x128x32x32xi32>, tensor<1x144x56x56xf32>) {
  %izp = arith.constant 7 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%qi, %qf, %izp, %kzp : tensor<1x64x32x32xi8>, tensor<128x64x1x1xi8>, i32, i32)
      outs(%qo : tensor<1x128x32x32xi32>) -> tensor<1x128x32x32xi32>
  %1 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%di, %df : tensor<1x144x113x113xf16>, tensor<144x3x3xf16>)
      outs(%do : tensor<1x144x56x56xf32>) -> tensor<1x144x56x56xf32>
  return %0, %1 : tensor<1x128x32x32xi32>, tensor<1x144x56x56xf32>
}

// The same two convolutions with the depthwise submitted first. Passes,
// which is what makes the failure above an ordering property rather than a
// property of either convolution.
func.func @mixed_depthwise_then_int8(%qi: tensor<1x64x32x32xi8>, %qf: tensor<128x64x1x1xi8>, %qo: tensor<1x128x32x32xi32>, %di: tensor<1x144x113x113xf16>, %df: tensor<144x3x3xf16>, %do: tensor<1x144x56x56xf32>) -> (tensor<1x128x32x32xi32>, tensor<1x144x56x56xf32>) {
  %izp = arith.constant 7 : i32
  %kzp = arith.constant 0 : i32
  %1 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%di, %df : tensor<1x144x113x113xf16>, tensor<144x3x3xf16>)
      outs(%do : tensor<1x144x56x56xf32>) -> tensor<1x144x56x56xf32>
  %0 = linalg.conv_2d_nchw_fchw_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%qi, %qf, %izp, %kzp : tensor<1x64x32x32xi8>, tensor<128x64x1x1xi8>, i32, i32)
      outs(%qo : tensor<1x128x32x32xi32>) -> tensor<1x128x32x32xi32>
  return %0, %1 : tensor<1x128x32x32xi32>, tensor<1x144x56x56xf32>
}

// Dense-then-depthwise again, but both fp16, so the *only* difference from
// `mixed_int8_then_depthwise` is the first dispatch's precision. Passes,
// which is what makes the failure a precision-mix property rather than a
// "two dispatches in one command buffer" one.
func.func @mixed_fp16_then_depthwise(%qi: tensor<1x64x32x32xf16>, %qf: tensor<128x64x1x1xf16>, %qo: tensor<1x128x32x32xf32>, %di: tensor<1x144x113x113xf16>, %df: tensor<144x3x3xf16>, %do: tensor<1x144x56x56xf32>) -> (tensor<1x128x32x32xf32>, tensor<1x144x56x56xf32>) {
  %0 = linalg.conv_2d_nchw_fchw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%qi, %qf : tensor<1x64x32x32xf16>, tensor<128x64x1x1xf16>)
      outs(%qo : tensor<1x128x32x32xf32>) -> tensor<1x128x32x32xf32>
  %1 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%di, %df : tensor<1x144x113x113xf16>, tensor<144x3x3xf16>)
      outs(%do : tensor<1x144x56x56xf32>) -> tensor<1x144x56x56xf32>
  return %0, %1 : tensor<1x128x32x32xf32>, tensor<1x144x56x56xf32>
}

// fp16 depthwise followed by fp16 dense -- the transition
// DEPTHWISE_TO_DENSE_QUIESCENCE guards, and the one ordering the earlier
// campaigns never covered. `mixed_depthwise_then_int8` put an *int8* dense
// after the depthwise and `mixed_fp16_then_depthwise` runs the pair the other
// way round, so neither exercises fp16-dense-after-depthwise -- which is
// exactly what a MobileNetV2 fp16 build does seventeen times per inference
// once the depthwise demote is on. 128 output channels, so the reported
// symptom (only the first 16 channels written) is unmissable.
func.func @mixed_depthwise_then_fp16(%qi: tensor<1x64x32x32xf16>, %qf: tensor<128x64x1x1xf16>, %qo: tensor<1x128x32x32xf32>, %di: tensor<1x144x113x113xf16>, %df: tensor<144x3x3xf16>, %do: tensor<1x144x56x56xf32>) -> (tensor<1x128x32x32xf32>, tensor<1x144x56x56xf32>) {
  %1 = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%di, %df : tensor<1x144x113x113xf16>, tensor<144x3x3xf16>)
      outs(%do : tensor<1x144x56x56xf32>) -> tensor<1x144x56x56xf32>
  %0 = linalg.conv_2d_nchw_fchw
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%qi, %qf : tensor<1x64x32x32xf16>, tensor<128x64x1x1xf16>)
      outs(%qo : tensor<1x128x32x32xf32>) -> tensor<1x128x32x32xf32>
  return %0, %1 : tensor<1x128x32x32xf32>, tensor<1x144x56x56xf32>
}

func.func @depthwise_int8_s2(%input: tensor<1x33x33x64xi8>, %filter: tensor<3x3x64xi8>, %init: tensor<1x16x16x64xi32>) -> tensor<1x16x16x64xi32> {
  %izp = arith.constant -5 : i32
  %kzp = arith.constant 0 : i32
  %0 = linalg.depthwise_conv_2d_nhwc_hwc_q
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%input, %filter, %izp, %kzp : tensor<1x33x33x64xi8>, tensor<3x3x64xi8>, i32, i32)
      outs(%init : tensor<1x16x16x64xi32>) -> tensor<1x16x16x64xi32>
  return %0 : tensor<1x16x16x64xi32>
}

// The requantized int8 cases below are written in the *canonical fused form*
// -- a plain i8 x i8 -> i32 convolution over a zero init, then one elementwise
// generic that adds the per-channel bias, scales, rounds, offsets by the
// output zero point, clamps and narrows to i8. That is the contract between
// the (future) ONNX QLinearConv fusion and the transform spec's
// requantized matchers, so these fixtures pin it: if the canonical form
// drifts, the DAG match stops firing and the executable check below fails
// the gate rather than quietly running everything on the CPU.
//
// The scale and zero point are operands of the generic rather than constants
// captured into its body, and so are the int8 clamp bounds. That is forced,
// not stylistic: the DAG matcher compares regions under a value mapping built
// only from the ops it walked, and the canonicalizer hoists an in-body
// constant out before the matcher ever runs.
//
// Cin here is the point of the whole path. The int8_accumulator matchers cap
// dense 1x1 at Cin 352 and dense 3x3 at Cin 32, both of them consequences of
// the DPU's 384-coefficient-bytes-per-output-channel limit in that mode.
// Requantized output has no such limit, so these run at Cin 512 (1x1) and
// Cin 256 (3x3), which the accumulator path cannot compute at all.

func.func @requant_int8_1x1_cin512(%input: tensor<1x32x32x512xi8>, %filter: tensor<1x1x512x64xi8>, %bias: tensor<64xi32>) -> tensor<1x32x32x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.500000e-03 : f32
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x32x32x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x32x32x64xi32>) -> tensor<1x32x32x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x32x32x512xi8>, tensor<1x1x512x64xi8>)
      outs(%acc_init : tensor<1x32x32x64xi32>) -> tensor<1x32x32x64xi32>
  %out_empty = tensor.empty() : tensor<1x32x32x64xi8>
  %channel_scale1 = arith.constant dense<[2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00, 2.500000e-01, 3.571429e-01, 4.642857e-01, 5.714286e-01, 6.785714e-01, 7.857143e-01, 8.928571e-01, 1.000000e+00]> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale1, %scale, %zp, %int8_min, %int8_max
          : tensor<1x32x32x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x32x32x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x32x32x64xi8>
  return %out : tensor<1x32x32x64xi8>
}

// Non-zero output zero point, which is the ordinary case for a real model and
// the one part of this path with no hardware precedent: DPU_OUT_CVT_OFFSET is
// applied after the scale, and that ordering is only pinned by this case.
func.func @requant_int8_3x3_cin256(%input: tensor<1x34x34x256xi8>, %filter: tensor<3x3x256x64xi8>, %bias: tensor<64xi32>) -> tensor<1x32x32x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 5.000000e-04 : f32
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x32x32x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x32x32x64xi32>) -> tensor<1x32x32x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x34x34x256xi8>, tensor<3x3x256x64xi8>)
      outs(%acc_init : tensor<1x32x32x64xi32>) -> tensor<1x32x32x64xi32>
  %out_empty = tensor.empty() : tensor<1x32x32x64xi8>
  %channel_scale2 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale2, %scale, %zp, %int8_min, %int8_max
          : tensor<1x32x32x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x32x32x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x32x32x64xi8>
  return %out : tensor<1x32x32x64xi8>
}

// "Same" padding on the requantized int8 path, done by the CNA. The pad is
// filled with -128 -- the signed encoding of a `ui8` zero point of 0, which
// is every ReLU output's once the quantizer folds the ReLU into the conv --
// and `rocket-fold-conv-pad` hands it to the
// #rocket_dynamic_int8_requant_pad1{,_s2}_target executables, which bake that
// fill as `input_zero_point` (CNA_PAD_CON1.pad_value). A wrong fill or a
// wrong pad amount shows on every border pixel, far outside atol=1. The
// chain case is ResNet's conv1 -> conv2 edge: the 3x3 reads the 1x1's output
// cube in place *and* pads it.
func.func @requant_int8_3x3_pad1(%input: tensor<1x56x56x64xi8>, %filter: tensor<3x3x64x64xi8>, %bias: tensor<64xi32>) -> tensor<1x56x56x64xi8> {
  %padded_fill = arith.constant -128 : i8
  %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %padded_fill : i8
  } : tensor<1x56x56x64xi8> to tensor<1x58x58x64xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x56x56x64xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x56x56x64xi32>) -> tensor<1x56x56x64xi32>
  %c_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%padded, %filter : tensor<1x58x58x64xi8>, tensor<3x3x64x64xi8>)
      outs(%c_acc_init : tensor<1x56x56x64xi32>) -> tensor<1x56x56x64xi32>
  %out_scale = arith.constant 5.000000e-04 : f32
  %out_zp = arith.constant -6 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x56x56x64xi8>
  %channel_scale3 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%c_acc, %bias, %channel_scale3, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x56x56x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x56x56x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x56x56x64xi8>
  return %out : tensor<1x56x56x64xi8>
}

func.func @requant_int8_3x3_pad1_s2(%input: tensor<1x56x56x128xi8>, %filter: tensor<3x3x128x128xi8>, %bias: tensor<128xi32>) -> tensor<1x28x28x128xi8> {
  %padded_fill = arith.constant -128 : i8
  %padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %padded_fill : i8
  } : tensor<1x56x56x128xi8> to tensor<1x58x58x128xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x28x28x128xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x28x28x128xi32>) -> tensor<1x28x28x128xi32>
  %c_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%padded, %filter : tensor<1x58x58x128xi8>, tensor<3x3x128x128xi8>)
      outs(%c_acc_init : tensor<1x28x28x128xi32>) -> tensor<1x28x28x128xi32>
  %out_scale = arith.constant 5.000000e-04 : f32
  %out_zp = arith.constant -6 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x28x28x128xi8>
  %channel_scale4 = arith.constant dense<1.000000e+00> : tensor<128xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%c_acc, %bias, %channel_scale4, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x28x28x128xi32>, tensor<128xi32>, tensor<128xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x28x28x128xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x28x28x128xi8>
  return %out : tensor<1x28x28x128xi8>
}

func.func @requant_int8_1x1_then_pad1(%input: tensor<1x28x28x64xi8>, %f1: tensor<1x1x64x64xi8>, %b1: tensor<64xi32>, %f2: tensor<3x3x64x64xi8>, %b2: tensor<64xi32>) -> tensor<1x28x28x64xi8> {
  %a_zero = arith.constant 0 : i32
  %a_acc_empty = tensor.empty() : tensor<1x28x28x64xi32>
  %a_acc_init = linalg.fill ins(%a_zero : i32) outs(%a_acc_empty : tensor<1x28x28x64xi32>) -> tensor<1x28x28x64xi32>
  %a_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %f1 : tensor<1x28x28x64xi8>, tensor<1x1x64x64xi8>)
      outs(%a_acc_init : tensor<1x28x28x64xi32>) -> tensor<1x28x28x64xi32>
  %a_q_scale = arith.constant 2.000000e-02 : f32
  %a_q_zp = arith.constant 3 : i32
  %a_q_min = arith.constant -1.280000e+02 : f32
  %a_q_max = arith.constant 1.270000e+02 : f32
  %a_q_empty = tensor.empty() : tensor<1x28x28x64xi8>
  %channel_scale5 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %a_q = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%a_acc, %b1, %channel_scale5, %a_q_scale, %a_q_zp, %a_q_min, %a_q_max
          : tensor<1x28x28x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%a_q_empty : tensor<1x28x28x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x28x28x64xi8>
  %padded_fill = arith.constant -128 : i8
  %padded = tensor.pad %a_q low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %padded_fill : i8
  } : tensor<1x28x28x64xi8> to tensor<1x30x30x64xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x28x28x64xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x28x28x64xi32>) -> tensor<1x28x28x64xi32>
  %c_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%padded, %f2 : tensor<1x30x30x64xi8>, tensor<3x3x64x64xi8>)
      outs(%c_acc_init : tensor<1x28x28x64xi32>) -> tensor<1x28x28x64xi32>
  %out_scale = arith.constant 5.000000e-04 : f32
  %out_zp = arith.constant -6 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x28x28x64xi8>
  %channel_scale6 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%c_acc, %b2, %channel_scale6, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x28x28x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x28x28x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x28x28x64xi8>
  return %out : tensor<1x28x28x64xi8>
}


// The depthwise twins of the three cases above:
// #rocket_dynamic_depthwise_int8_requant_pad1{,_s2}_target, which bake the
// same -128 fill. The shapes are MobileNetV2's own (56x56 Cin 144 at stride
// 1, 112x112 Cin 96 at stride 2), and the chain case is its expand ->
// depthwise edge: the depthwise reads the 1x1's output cube in place *and*
// pads it. A wrong fill or pad amount shows on every border pixel, far
// outside atol=1.
func.func @requant_int8_dw3x3_pad1(%input: tensor<1x56x56x144xi8>, %filter: tensor<3x3x144xi8>, %bias: tensor<144xi32>) -> tensor<1x56x56x144xi8> {
  %c_fill = arith.constant -128 : i8
  %c_padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c_fill : i8
  } : tensor<1x56x56x144xi8> to tensor<1x58x58x144xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x56x56x144xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x56x56x144xi32>) -> tensor<1x56x56x144xi32>
  %c_acc = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%c_padded, %filter : tensor<1x58x58x144xi8>, tensor<3x3x144xi8>)
      outs(%c_acc_init : tensor<1x56x56x144xi32>) -> tensor<1x56x56x144xi32>
  %out_scale = arith.constant 8.000000e-04 : f32
  %out_zp = arith.constant -6 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x56x56x144xi8>
  %channel_scale7 = arith.constant dense<1.000000e+00> : tensor<144xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%c_acc, %bias, %channel_scale7, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x56x56x144xi32>, tensor<144xi32>, tensor<144xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x56x56x144xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x56x56x144xi8>
  return %out : tensor<1x56x56x144xi8>
}

func.func @requant_int8_dw3x3_pad1_s2(%input: tensor<1x112x112x96xi8>, %filter: tensor<3x3x96xi8>, %bias: tensor<96xi32>) -> tensor<1x56x56x96xi8> {
  %c_fill = arith.constant -128 : i8
  %c_padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c_fill : i8
  } : tensor<1x112x112x96xi8> to tensor<1x114x114x96xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x56x56x96xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x56x56x96xi32>) -> tensor<1x56x56x96xi32>
  %c_acc = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%c_padded, %filter : tensor<1x114x114x96xi8>, tensor<3x3x96xi8>)
      outs(%c_acc_init : tensor<1x56x56x96xi32>) -> tensor<1x56x56x96xi32>
  %out_scale = arith.constant 8.000000e-04 : f32
  %out_zp = arith.constant -6 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x56x56x96xi8>
  %channel_scale8 = arith.constant dense<1.000000e+00> : tensor<96xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%c_acc, %bias, %channel_scale8, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x56x56x96xi32>, tensor<96xi32>, tensor<96xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x56x56x96xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x56x56x96xi8>
  return %out : tensor<1x56x56x96xi8>
}

func.func @requant_int8_1x1_then_dw_pad1(%input: tensor<1x28x28x32xi8>, %f1: tensor<1x1x32x192xi8>, %b1: tensor<192xi32>, %f2: tensor<3x3x192xi8>, %b2: tensor<192xi32>) -> tensor<1x28x28x192xi8> {
  %a_zero = arith.constant 0 : i32
  %a_acc_empty = tensor.empty() : tensor<1x28x28x192xi32>
  %a_acc_init = linalg.fill ins(%a_zero : i32) outs(%a_acc_empty : tensor<1x28x28x192xi32>) -> tensor<1x28x28x192xi32>
  %a_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %f1 : tensor<1x28x28x32xi8>, tensor<1x1x32x192xi8>)
      outs(%a_acc_init : tensor<1x28x28x192xi32>) -> tensor<1x28x28x192xi32>
  %a_q_scale = arith.constant 2.000000e-02 : f32
  %a_q_zp = arith.constant 3 : i32
  %a_q_min = arith.constant -1.280000e+02 : f32
  %a_q_max = arith.constant 1.270000e+02 : f32
  %a_q_empty = tensor.empty() : tensor<1x28x28x192xi8>
  %channel_scale9 = arith.constant dense<1.000000e+00> : tensor<192xf32>
  %a_q = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%a_acc, %b1, %channel_scale9, %a_q_scale, %a_q_zp, %a_q_min, %a_q_max
          : tensor<1x28x28x192xi32>, tensor<192xi32>, tensor<192xf32>, f32, i32, f32, f32)
      outs(%a_q_empty : tensor<1x28x28x192xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x28x28x192xi8>
  %c_fill = arith.constant -128 : i8
  %c_padded = tensor.pad %a_q low[0, 1, 1, 0] high[0, 1, 1, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c_fill : i8
  } : tensor<1x28x28x192xi8> to tensor<1x30x30x192xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x28x28x192xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x28x28x192xi32>) -> tensor<1x28x28x192xi32>
  %c_acc = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%c_padded, %f2 : tensor<1x30x30x192xi8>, tensor<3x3x192xi8>)
      outs(%c_acc_init : tensor<1x28x28x192xi32>) -> tensor<1x28x28x192xi32>
  %out_scale = arith.constant 8.000000e-04 : f32
  %out_zp = arith.constant -6 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x28x28x192xi8>
  %channel_scale10 = arith.constant dense<1.000000e+00> : tensor<192xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%c_acc, %b2, %channel_scale10, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x28x28x192xi32>, tensor<192xi32>, tensor<192xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x28x28x192xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x28x28x192xi8>
  return %out : tensor<1x28x28x192xi8>
}

// The three cases below exist to raise the requantized matchers' channel
// bounds, and they are MobileNetV2's own widest shapes rather than round
// numbers: `1x1 Cin 1344 -> Cout 224` and `1x1 Cin 448 -> Cout 1792` are the
// widest input and widest output the static-int8 model asks for, and both sat
// outside the old Cin 512 / Cout 768 bounds, which is why 19 of its dense
// convolutions were still taking the accumulator path. The 3x3 case lifts
// that kernel's own Cin bound on the same evidence.
//
// A HAL-level sweep agreed first (`dtype_boundary_probe`, Cin to 1792 and
// Cout to 2048 under two patterns), but a sweep compares against an oracle
// and this compares against the CPU compiling the same MLIR, so this is the
// one that gates the bound.

func.func @requant_int8_1x1_cin816(%input: tensor<1x7x7x816xi8>, %filter: tensor<1x1x816x224xi8>, %bias: tensor<224xi32>) -> tensor<1x7x7x224xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3.000000e-04 : f32
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x7x7x224xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x7x7x224xi32>) -> tensor<1x7x7x224xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x7x7x816xi8>, tensor<1x1x816x224xi8>)
      outs(%acc_init : tensor<1x7x7x224xi32>) -> tensor<1x7x7x224xi32>
  %out_empty = tensor.empty() : tensor<1x7x7x224xi8>
  %channel_scale11 = arith.constant dense<1.000000e+00> : tensor<224xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale11, %scale, %zp, %int8_min, %int8_max
          : tensor<1x7x7x224xi32>, tensor<224xi32>, tensor<224xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x7x7x224xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x7x7x224xi8>
  return %out : tensor<1x7x7x224xi8>
}

// ResNet50-224 int8's layer4 bottleneck input, 7x7 Cin 2048 -> Cout 512: the
// shape that took the requantized 1x1 `Cin` ceiling 1344 -> 2048 (HAL gate
// `int8_requant_cin2048_matches_oracle`).
func.func @requant_int8_1x1_cin2048(%input: tensor<1x7x7x2048xi8>, %filter: tensor<1x1x2048x512xi8>, %bias: tensor<512xi32>) -> tensor<1x7x7x512xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3.000000e-04 : f32
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x7x7x512xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x7x7x512xi32>) -> tensor<1x7x7x512xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x7x7x2048xi8>, tensor<1x1x2048x512xi8>)
      outs(%acc_init : tensor<1x7x7x512xi32>) -> tensor<1x7x7x512xi32>
  %out_empty = tensor.empty() : tensor<1x7x7x512xi8>
  %channel_scale12 = arith.constant dense<1.000000e+00> : tensor<512xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale12, %scale, %zp, %int8_min, %int8_max
          : tensor<1x7x7x512xi32>, tensor<512xi32>, tensor<512xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x7x7x512xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x7x7x512xi8>
  return %out : tensor<1x7x7x512xi8>
}

// A quantized residual tail in the importer's form -- two `ui8` NCHW
// dequantizations (one with zero point 0, spelled `uitofp`), an add, ReLU,
// a `ui8` QuantizeLinear -- which rocket-fuse-int8-residual-add hands to
// the NPU's int8 EW add (#rocket_elementwise_add_int8_relu_target). The
// scales put the second operand above twice the first, which is where the
// capture-inferred encoding overflowed.
func.func @int8_residual_add_relu(%a: tensor<1x256x14x14xi8>, %b: tensor<1x256x14x14xi8>) -> tensor<1x256x14x14xi8> {
  %a_scale = arith.constant 2.000000e-02 : f32
  %b_scale = arith.constant 9.000000e-02 : f32
  %out_scale = arith.constant 6.000000e-02 : f32
  %a_zp = arith.constant 163 : i32
  %out_zp = arith.constant 4.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %max = arith.constant 2.550000e+02 : f32
  %f_empty = tensor.empty() : tensor<1x256x14x14xf32>
  %fa = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%a : tensor<1x256x14x14xi8>) outs(%f_empty : tensor<1x256x14x14xf32>) {
  ^bb0(%in: i8, %out: f32):
    %w = arith.extui %in : i8 to i32
    %c = arith.subi %w, %a_zp : i32
    %f = arith.sitofp %c : i32 to f32
    %s = arith.mulf %f, %a_scale : f32
    linalg.yield %s : f32
  } -> tensor<1x256x14x14xf32>
  %fb = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%b : tensor<1x256x14x14xi8>) outs(%f_empty : tensor<1x256x14x14xf32>) {
  ^bb0(%in: i8, %out: f32):
    %f = arith.uitofp %in : i8 to f32
    %s = arith.mulf %f, %b_scale : f32
    linalg.yield %s : f32
  } -> tensor<1x256x14x14xf32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%fa, %fb : tensor<1x256x14x14xf32>, tensor<1x256x14x14xf32>) outs(%f_empty : tensor<1x256x14x14xf32>) {
  ^bb0(%x: f32, %y: f32, %out: f32):
    %r = arith.addf %x, %y : f32
    linalg.yield %r : f32
  } -> tensor<1x256x14x14xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%sum : tensor<1x256x14x14xf32>) outs(%f_empty : tensor<1x256x14x14xf32>) {
  ^bb0(%in: f32, %out: f32):
    %p = arith.cmpf ugt, %in, %zero : f32
    %r = arith.select %p, %in, %zero : f32
    linalg.yield %r : f32
  } -> tensor<1x256x14x14xf32>
  %q_empty = tensor.empty() : tensor<1x256x14x14xi8>
  %q = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%relu : tensor<1x256x14x14xf32>) outs(%q_empty : tensor<1x256x14x14xi8>) {
  ^bb0(%in: f32, %out: i8):
    %d = arith.divf %in, %out_scale : f32
    %r = math.roundeven %d : f32
    %z = arith.addf %r, %out_zp : f32
    %lo = arith.maximumf %z, %zero : f32
    %hi = arith.minimumf %lo, %max : f32
    %n = arith.fptoui %hi : f32 to i8
    linalg.yield %n : i8
  } -> tensor<1x256x14x14xi8>
  // The signed shift every consumer applies (the next conv reads s8). It is
  // also what keeps the differential honest: compared as `ui8`, a rounding
  // tie at 127.5 reads 127 against 128 -- 127 against -128 once stored as
  // int8, an "error" of 255 that is really one tie.
  %c_shift = arith.constant -128 : i8
  %s = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%q : tensor<1x256x14x14xi8>) outs(%q_empty : tensor<1x256x14x14xi8>) {
  ^bb0(%in: i8, %out: i8):
    %t = arith.addi %in, %c_shift : i8
    linalg.yield %t : i8
  } -> tensor<1x256x14x14xi8>
  return %s : tensor<1x256x14x14xi8>
}

// A quantized ResNet stem's max pool in the importer's form (`ui8`
// dequantization, -inf pad, pool, QuantizeLinear sharing the dequantization's
// parameters): rocket-fuse-int8-max-pool runs it as an int8 max pool on the
// codes, on the NPU's int8 PPU, exactly -- padding included, since
// rocket-fold-conv-pad hands the -128 pad to the PPU (the pad1 executable). A
// wrong pad fill, a wrong signed vs unsigned order, or a lost window shows as
// a whole-code error, not a tie.
func.func @int8_max_pool_stem(%x: tensor<1x64x56x56xi8>) -> tensor<1x64x28x28xi8> {
  %scale = arith.constant 1.370000e-01 : f32
  %zp = arith.constant 7 : i32
  %zp_f = arith.constant 7.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %max = arith.constant 2.550000e+02 : f32
  %neg_inf = arith.constant 0xFF800000 : f32
  %f_empty = tensor.empty() : tensor<1x64x56x56xf32>
  %f = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x : tensor<1x64x56x56xi8>) outs(%f_empty : tensor<1x64x56x56xf32>) {
  ^bb0(%in: i8, %out: f32):
    %w = arith.extui %in : i8 to i32
    %c = arith.subi %w, %zp : i32
    %v = arith.sitofp %c : i32 to f32
    %r = arith.mulf %v, %scale : f32
    linalg.yield %r : f32
  } -> tensor<1x64x56x56xf32>
  %padded = tensor.pad %f low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x64x56x56xf32> to tensor<1x64x58x58xf32>
  %p_empty = tensor.empty() : tensor<1x64x28x28xf32>
  %p_init = linalg.fill ins(%neg_inf : f32) outs(%p_empty : tensor<1x64x28x28xf32>) -> tensor<1x64x28x28xf32>
  %window = tensor.empty() : tensor<3x3xf32>
  %pooled = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x64x58x58xf32>, tensor<3x3xf32>) outs(%p_init : tensor<1x64x28x28xf32>) -> tensor<1x64x28x28xf32>
  %q_empty = tensor.empty() : tensor<1x64x28x28xi8>
  %q = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%pooled : tensor<1x64x28x28xf32>) outs(%q_empty : tensor<1x64x28x28xi8>) {
  ^bb0(%in: f32, %out: i8):
    %d = arith.divf %in, %scale : f32
    %r = math.roundeven %d : f32
    %z = arith.addf %r, %zp_f : f32
    %lo = arith.maximumf %z, %zero : f32
    %hi = arith.minimumf %lo, %max : f32
    %n = arith.fptoui %hi : f32 to i8
    linalg.yield %n : i8
  } -> tensor<1x64x28x28xi8>
  return %q : tensor<1x64x28x28xi8>
}

// ResNet's 7x7 stride-2 stem in the form quantized-conv-to-conv leaves it when
// the input zero point is 0 in the signed encoding: bias as the accumulator
// init, no zero-point correction at all, a layout transpose, then the
// dequantize/quantize pair. rocket-fuse-int8-requant-epilogue now takes that
// form (it used to require the correction and declined, leaving the stem on
// the int8 accumulator with a CPU requantization), so the requantized 7x7
// stride-2 target runs it and returns int8.
func.func @requant_int8_stem_zero_zp(%input: tensor<1x230x230x3xi8>, %filter: tensor<7x7x3x64xi8>, %bias: tensor<64xi32>) -> tensor<1x64x112x112xi8> {
  %acc_scale = arith.constant 1.500000e-03 : f32
  %out_scale = arith.constant 1.370000e-01 : f32
  %out_zp = arith.constant 0.000000e+00 : f32
  %lo = arith.constant 0.000000e+00 : f32
  %hi = arith.constant 2.550000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x112x112x64xi32>
  %bias_bcast = linalg.broadcast ins(%bias : tensor<64xi32>) outs(%acc_empty : tensor<1x112x112x64xi32>) dimensions = [0, 1, 2]
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%input, %filter : tensor<1x230x230x3xi8>, tensor<7x7x3x64xi8>) outs(%bias_bcast : tensor<1x112x112x64xi32>) -> tensor<1x112x112x64xi32>
  %t_empty = tensor.empty() : tensor<1x64x112x112xi32>
  %t = linalg.transpose ins(%acc : tensor<1x112x112x64xi32>) outs(%t_empty : tensor<1x64x112x112xi32>) permutation = [0, 3, 1, 2]
  %real_empty = tensor.empty() : tensor<1x64x112x112xf32>
  %real = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%t : tensor<1x64x112x112xi32>) outs(%real_empty : tensor<1x64x112x112xf32>) {
  ^bb0(%in: i32, %out: f32):
    %f = arith.sitofp %in : i32 to f32
    %r = arith.mulf %f, %acc_scale : f32
    linalg.yield %r : f32
  } -> tensor<1x64x112x112xf32>
  %q_empty = tensor.empty() : tensor<1x64x112x112xi8>
  %q = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%real : tensor<1x64x112x112xf32>) outs(%q_empty : tensor<1x64x112x112xi8>) {
  ^bb0(%in: f32, %out: i8):
    %d = arith.divf %in, %out_scale : f32
    %r = math.roundeven %d : f32
    %z = arith.addf %r, %out_zp : f32
    %l = arith.maximumf %z, %lo : f32
    %h = arith.minimumf %l, %hi : f32
    %n = arith.fptoui %h : f32 to i8
    linalg.yield %n : i8
  } -> tensor<1x64x112x112xi8>
  // The signed shift every consumer applies; compared as `ui8` a tie at
  // 127.5 would read as an error of 255 (see int8_residual_add_relu).
  %c_shift = arith.constant -128 : i8
  %s = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%q : tensor<1x64x112x112xi8>) outs(%q_empty : tensor<1x64x112x112xi8>) {
  ^bb0(%in: i8, %out: i8):
    %v = arith.addi %in, %c_shift : i8
    linalg.yield %v : i8
  } -> tensor<1x64x112x112xi8>
  return %s : tensor<1x64x112x112xi8>
}

func.func @requant_int8_1x1_cin816_cout448(%input: tensor<1x7x7x816xi8>, %filter: tensor<1x1x816x448xi8>, %bias: tensor<448xi32>) -> tensor<1x7x7x448xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3.000000e-04 : f32
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x7x7x448xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x7x7x448xi32>) -> tensor<1x7x7x448xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x7x7x816xi8>, tensor<1x1x816x448xi8>)
      outs(%acc_init : tensor<1x7x7x448xi32>) -> tensor<1x7x7x448xi32>
  %out_empty = tensor.empty() : tensor<1x7x7x448xi8>
  %channel_scale13 = arith.constant dense<1.000000e+00> : tensor<448xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale13, %scale, %zp, %int8_min, %int8_max
          : tensor<1x7x7x448xi32>, tensor<448xi32>, tensor<448xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x7x7x448xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x7x7x448xi8>
  return %out : tensor<1x7x7x448xi8>
}

func.func @requant_int8_1x1_large_bias(%input: tensor<1x7x7x816xi8>, %filter: tensor<1x1x816x448xi8>, %bias: tensor<448xi32>) -> tensor<1x7x7x448xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.000000e-04 : f32
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x7x7x448xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x7x7x448xi32>) -> tensor<1x7x7x448xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x7x7x816xi8>, tensor<1x1x816x448xi8>)
      outs(%acc_init : tensor<1x7x7x448xi32>) -> tensor<1x7x7x448xi32>
  %out_empty = tensor.empty() : tensor<1x7x7x448xi8>
  %channel_scale14 = arith.constant dense<1.000000e+00> : tensor<448xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale14, %scale, %zp, %int8_min, %int8_max
          : tensor<1x7x7x448xi32>, tensor<448xi32>, tensor<448xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x7x7x448xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x7x7x448xi8>
  return %out : tensor<1x7x7x448xi8>
}

func.func @fp16_residual_relu(%input: tensor<1x16x16x64xf16>, %filter: tensor<1x1x64x128xf16>, %bias: tensor<128xf32>, %skip: tensor<1x16x16x128xf16>) -> tensor<1x16x16x128xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %low = arith.constant 0.000000e+00 : f32
  %acc_empty = tensor.empty() : tensor<1x16x16x128xf32>
  %acc_init = linalg.fill ins(%zero : f32) outs(%acc_empty : tensor<1x16x16x128xf32>) -> tensor<1x16x16x128xf32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x16x16x64xf16>, tensor<1x1x64x128xf16>)
      outs(%acc_init : tensor<1x16x16x128xf32>) -> tensor<1x16x16x128xf32>
  %out_empty = tensor.empty() : tensor<1x16x16x128xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %skip, %low : tensor<1x16x16x128xf32>, tensor<128xf32>, tensor<1x16x16x128xf16>, f32)
      outs(%out_empty : tensor<1x16x16x128xf32>) {
  ^bb0(%raw: f32, %channel_bias: f32, %residual: f16, %lo: f32, %unused: f32):
    %biased = arith.addf %raw, %channel_bias : f32
    %wide = arith.extf %residual : f16 to f32
    %summed = arith.addf %biased, %wide : f32
    %clamped = arith.maximumf %summed, %lo : f32
    linalg.yield %clamped : f32
  } -> tensor<1x16x16x128xf32>
  return %out : tensor<1x16x16x128xf32>
}

// Two fp16 convolutions with a stride-2 max pool between them, all three on
// the NPU -- VGG's block boundary. The pool reads conv A's output cube in
// place (16x16 = 256 pixels, a multiple of the PPU's four-pixel surface
// stride, at 64 whole-atom channels) and conv B reads the pool's; A and the
// pool then skip their dense writes, since each is read only by the next
// Rocket dispatch. ISSUES.md P2, the breadth half.
func.func @fp16_conv_pool_conv_chain(%input: tensor<1x16x16x64xf16>, %f1: tensor<1x1x64x64xf16>, %f2: tensor<1x1x64x128xf16>) -> tensor<1x8x8x128xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %lowest = arith.constant 0xFF800000 : f32
  %a_empty = tensor.empty() : tensor<1x16x16x64xf32>
  %a_init = linalg.fill ins(%zero : f32) outs(%a_empty : tensor<1x16x16x64xf32>) -> tensor<1x16x16x64xf32>
  %a = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %f1 : tensor<1x16x16x64xf16>, tensor<1x1x64x64xf16>)
      outs(%a_init : tensor<1x16x16x64xf32>) -> tensor<1x16x16x64xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %p_empty = tensor.empty() : tensor<1x8x8x64xf32>
  %p_init = linalg.fill ins(%lowest : f32) outs(%p_empty : tensor<1x8x8x64xf32>) -> tensor<1x8x8x64xf32>
  %p = linalg.pooling_nhwc_max
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%a, %window : tensor<1x16x16x64xf32>, tensor<2x2xf32>)
      outs(%p_init : tensor<1x8x8x64xf32>) -> tensor<1x8x8x64xf32>
  %p16_empty = tensor.empty() : tensor<1x8x8x64xf16>
  %p16 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%p : tensor<1x8x8x64xf32>) outs(%p16_empty : tensor<1x8x8x64xf16>) {
  ^bb0(%wide: f32, %unused: f16):
    %narrow = arith.truncf %wide : f32 to f16
    linalg.yield %narrow : f16
  } -> tensor<1x8x8x64xf16>
  %b_empty = tensor.empty() : tensor<1x8x8x128xf32>
  %b_init = linalg.fill ins(%zero : f32) outs(%b_empty : tensor<1x8x8x128xf32>) -> tensor<1x8x8x128xf32>
  %b = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%p16, %f2 : tensor<1x8x8x64xf16>, tensor<1x1x64x128xf16>)
      outs(%b_init : tensor<1x8x8x128xf32>) -> tensor<1x8x8x128xf32>
  return %b : tensor<1x8x8x128xf32>
}

// Two matmuls back to back, the transformer's projection chain: the second
// reads the first's width-M cube in place (M = 64 pixels at K = 128 whole-
// atom channels) and the first skips its dense write. The f32 spelling is
// what an f32 import gives the demote pass; its truncf/extf pair folds
// after inlining so nothing sits between the two dispatches.
func.func @fp16_matmul_chain(%lhs: tensor<64x128xf32>, %w1: tensor<128x128xf32>, %w2: tensor<128x64xf32>) -> tensor<64x64xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %a_empty = tensor.empty() : tensor<64x128xf32>
  %a_init = linalg.fill ins(%zero : f32) outs(%a_empty : tensor<64x128xf32>) -> tensor<64x128xf32>
  %a = linalg.matmul
      ins(%lhs, %w1 : tensor<64x128xf32>, tensor<128x128xf32>)
      outs(%a_init : tensor<64x128xf32>) -> tensor<64x128xf32>
  %b_empty = tensor.empty() : tensor<64x64xf32>
  %b_init = linalg.fill ins(%zero : f32) outs(%b_empty : tensor<64x64xf32>) -> tensor<64x64xf32>
  %b = linalg.matmul
      ins(%a, %w2 : tensor<64x128xf32>, tensor<128x64xf32>)
      outs(%b_init : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %b : tensor<64x64xf32>
}

// Two "patchify" convolutions -- stride equal to the kernel -- which the
// planner refuses as convolutions and rocket-patchify-conv-to-matmul turns
// into a space-to-depth transpose and a matmul: a 16x16 stride-16 patch
// embedding, and a 2x2 stride-2 downsample over an odd extent, whose last
// row and column a floor-mode convolution never reads.
func.func @fp16_patchify_conv(%image: tensor<1x64x64x3xf32>, %patch: tensor<16x16x3x128xf32>, %feature: tensor<1x33x33x32xf32>, %down: tensor<2x2x32x64xf32>) -> (tensor<1x4x4x128xf32>, tensor<1x16x16x64xf32>) {
  %zero = arith.constant 0.000000e+00 : f32
  %p_empty = tensor.empty() : tensor<1x4x4x128xf32>
  %p_init = linalg.fill ins(%zero : f32) outs(%p_empty : tensor<1x4x4x128xf32>) -> tensor<1x4x4x128xf32>
  %p = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<16> : tensor<2xi64>}
      ins(%image, %patch : tensor<1x64x64x3xf32>, tensor<16x16x3x128xf32>)
      outs(%p_init : tensor<1x4x4x128xf32>) -> tensor<1x4x4x128xf32>
  %d_empty = tensor.empty() : tensor<1x16x16x64xf32>
  %d_init = linalg.fill ins(%zero : f32) outs(%d_empty : tensor<1x16x16x64xf32>) -> tensor<1x16x16x64xf32>
  %d = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%feature, %down : tensor<1x33x33x32xf32>, tensor<2x2x32x64xf32>)
      outs(%d_init : tensor<1x16x16x64xf32>) -> tensor<1x16x16x64xf32>
  return %p, %d : tensor<1x4x4x128xf32>, tensor<1x16x16x64xf32>
}

// ResNet's fp16 stem and pool in the importer's NCHW form: a 7x7 stride-2
// convolution over a padded 3-channel image, then a -inf-padded 3x3 stride-2
// max pool. rocket-space-to-depth-stem folds the stem into a 4x4 stride-1
// convolution over 12 channels, and rocket-fold-conv-pad hands the pool's pad
// to the PPU (the pad1 executable), so the two chain on the NPU.
func.func @fp16_stem_space_to_depth(%image: tensor<1x3x70x70xf32>, %filter: tensor<64x3x7x7xf32>) -> tensor<1x64x16x16xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %neg_inf = arith.constant 0xFF800000 : f32
  %c_empty = tensor.empty() : tensor<1x64x32x32xf32>
  %c_init = linalg.fill ins(%zero : f32) outs(%c_empty : tensor<1x64x32x32xf32>) -> tensor<1x64x32x32xf32>
  %c = linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%image, %filter : tensor<1x3x70x70xf32>, tensor<64x3x7x7xf32>)
      outs(%c_init : tensor<1x64x32x32xf32>) -> tensor<1x64x32x32xf32>
  %padded = tensor.pad %c low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %h: index, %w: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x64x32x32xf32> to tensor<1x64x34x34xf32>
  %p_empty = tensor.empty() : tensor<1x64x16x16xf32>
  %p_init = linalg.fill ins(%neg_inf : f32) outs(%p_empty : tensor<1x64x16x16xf32>) -> tensor<1x64x16x16xf32>
  %window = tensor.empty() : tensor<3x3xf32>
  %p = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
      ins(%padded, %window : tensor<1x64x34x34xf32>, tensor<3x3xf32>)
      outs(%p_init : tensor<1x64x16x16xf32>) -> tensor<1x64x16x16xf32>
  return %p : tensor<1x64x16x16xf32>
}

// ConvNeXt's 7x7 stride-1 depthwise convolution, f32 as an ONNX import
// leaves it: rocket-demote-conv-inputs-to-f16 demotes a 7x7 depthwise even
// with ROCKET_DEMOTE_DEPTHWISE=0 (which keeps the 3x3 ones f32), and
// @match_dynamic_depthwise_conv2d_nchw_7x7 claims it.
func.func @fp16_depthwise_7x7(%input: tensor<1x96x20x20xf32>, %filter: tensor<96x7x7xf32>) -> tensor<1x96x14x14xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<1x96x14x14xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x96x14x14xf32>) -> tensor<1x96x14x14xf32>
  %out = linalg.depthwise_conv_2d_nchw_chw
      {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
      ins(%input, %filter : tensor<1x96x20x20xf32>, tensor<96x7x7xf32>)
      outs(%init : tensor<1x96x14x14xf32>) -> tensor<1x96x14x14xf32>
  return %out : tensor<1x96x14x14xf32>
}

func.func @requant_int8_chain(%input: tensor<1x8x8x64xi8>, %f1: tensor<1x1x64x64xi8>, %b1: tensor<64xi32>, %f2: tensor<1x1x64x64xi8>, %b2: tensor<64xi32>) -> tensor<1x8x8x64xi8> {
  %a_zero = arith.constant 0 : i32
  %a_scale = arith.constant 2.000000e-02 : f32
  %a_zp = arith.constant 3 : i32
  %a_min = arith.constant -1.280000e+02 : f32
  %a_max = arith.constant 1.270000e+02 : f32
  %a_acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %a_acc_init = linalg.fill ins(%a_zero : i32) outs(%a_acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %a_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %f1 : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%a_acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %a_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale15 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %a = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%a_acc, %b1, %channel_scale15, %a_scale, %a_zp, %a_min, %a_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%a_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  %out_zero = arith.constant 0 : i32
  %out_scale = arith.constant 5.000000e-02 : f32
  %out_zp = arith.constant -5 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %out_acc_init = linalg.fill ins(%out_zero : i32) outs(%out_acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%a, %f2 : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%out_acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale16 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%out_acc, %b2, %channel_scale16, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  return %out : tensor<1x8x8x64xi8>
}

func.func @requant_int8_chain_cpu_between(%input: tensor<1x8x8x64xi8>, %f1: tensor<1x1x64x64xi8>, %b1: tensor<64xi32>, %f2: tensor<1x1x64x64xi8>, %b2: tensor<64xi32>) -> tensor<1x8x8x64xi8> {
  %a_zero = arith.constant 0 : i32
  %a_scale = arith.constant 2.000000e-02 : f32
  %a_zp = arith.constant 3 : i32
  %a_min = arith.constant -1.280000e+02 : f32
  %a_max = arith.constant 1.270000e+02 : f32
  %a_acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %a_acc_init = linalg.fill ins(%a_zero : i32) outs(%a_acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %a_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %f1 : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%a_acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %a_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale17 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %a = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%a_acc, %b1, %channel_scale17, %a_scale, %a_zp, %a_min, %a_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%a_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  %floor = arith.constant -100 : i8
  %m_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %m = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%a : tensor<1x8x8x64xi8>) outs(%m_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%v: i8, %u: i8):
      %c = arith.maxsi %v, %floor : i8
      linalg.yield %c : i8
  } -> tensor<1x8x8x64xi8>
  %out_zero = arith.constant 0 : i32
  %out_scale = arith.constant 5.000000e-02 : f32
  %out_zp = arith.constant -5 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %out_acc_init = linalg.fill ins(%out_zero : i32) outs(%out_acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%m, %f2 : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%out_acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale18 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%out_acc, %b2, %channel_scale18, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  return %out : tensor<1x8x8x64xi8>
}

func.func @requant_int8_1x1_acc_pos(%input: tensor<1x8x8x64xi8>, %filter: tensor<1x1x64x64xi8>, %bias: tensor<64xi32>) -> tensor<1x8x8x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.000000e-04 : f32
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale19 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale19, %scale, %zp, %int8_min, %int8_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  return %out : tensor<1x8x8x64xi8>
}

func.func @requant_int8_1x1_acc_neg(%input: tensor<1x8x8x64xi8>, %filter: tensor<1x1x64x64xi8>, %bias: tensor<64xi32>) -> tensor<1x8x8x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.000000e-04 : f32
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale20 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale20, %scale, %zp, %int8_min, %int8_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  return %out : tensor<1x8x8x64xi8>
}

func.func @requant_int8_1x1_acc_below(%input: tensor<1x8x8x64xi8>, %filter: tensor<1x1x64x64xi8>, %bias: tensor<64xi32>) -> tensor<1x8x8x64xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 1.000000e-04 : f32
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %out_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %channel_scale21 = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale21, %scale, %zp, %int8_min, %int8_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x8x8x64xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x64xi8>
  return %out : tensor<1x8x8x64xi8>
}

func.func @requant_int8_1x1_cout1792(%input: tensor<1x7x7x448xi8>, %filter: tensor<1x1x448x1792xi8>, %bias: tensor<1792xi32>) -> tensor<1x7x7x1792xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 6.000000e-04 : f32
  %zp = arith.constant 3 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x7x7x1792xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x7x7x1792xi32>) -> tensor<1x7x7x1792xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x7x7x448xi8>, tensor<1x1x448x1792xi8>)
      outs(%acc_init : tensor<1x7x7x1792xi32>) -> tensor<1x7x7x1792xi32>
  %out_empty = tensor.empty() : tensor<1x7x7x1792xi8>
  %channel_scale22 = arith.constant dense<1.000000e+00> : tensor<1792xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale22, %scale, %zp, %int8_min, %int8_max
          : tensor<1x7x7x1792xi32>, tensor<1792xi32>, tensor<1792xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x7x7x1792xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x7x7x1792xi8>
  return %out : tensor<1x7x7x1792xi8>
}

func.func @requant_int8_3x3_cin768(%input: tensor<1x10x10x768xi8>, %filter: tensor<3x3x768x128xi8>, %bias: tensor<128xi32>) -> tensor<1x8x8x128xi8> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 2.000000e-04 : f32
  %zp = arith.constant 0 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<1x8x8x128xi32>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<1x8x8x128xi32>) -> tensor<1x8x8x128xi32>
  %acc = linalg.conv_2d_nhwc_hwcf
      {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x10x10x768xi8>, tensor<3x3x768x128xi8>)
      outs(%acc_init : tensor<1x8x8x128xi32>) -> tensor<1x8x8x128xi32>
  %out_empty = tensor.empty() : tensor<1x8x8x128xi8>
  %channel_scale23 = arith.constant dense<1.000000e+00> : tensor<128xf32>
  %out = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%acc, %bias, %channel_scale23, %scale, %zp, %int8_min, %int8_max
          : tensor<1x8x8x128xi32>, tensor<128xi32>, tensor<128xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x8x8x128xi8>) {
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  } -> tensor<1x8x8x128xi8>
  return %out : tensor<1x8x8x128xi8>
}
"""


def command_text(command: list[str]) -> str:
    return shlex.join(str(part) for part in command)


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"+ {command_text(command)}", flush=True)
    subprocess.run(command, check=True, env=env)


def run_allowing_failure(command: list[str]) -> bool:
    """Runs `command`, returning whether it succeeded instead of raising."""
    print(f"+ {command_text(command)}", flush=True)
    return subprocess.run(command, check=False).returncode == 0


def capture(command: list[str]) -> str:
    print(f"+ {command_text(command)}", flush=True)
    return subprocess.check_output(command, text=True).strip()


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise SystemExit(f"{description} not found: {path}")


def build_raw_test(linker: str) -> Path:
    command = [
        "cargo",
        "test",
        "-p",
        "iree-rocket-hal",
        "--release",
        "--target",
        "aarch64-unknown-linux-gnu",
        "--test",
        "conv2d_oracle_hw",
        "--no-run",
        "--message-format=json",
    ]
    env = os.environ.copy()
    env["CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER"] = linker
    print(f"+ {command_text(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    executable: Path | None = None
    assert process.stdout is not None
    for line in process.stdout:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        target = message.get("target", {})
        candidate = message.get("executable")
        if target.get("name") == "conv2d_oracle_hw" and candidate:
            executable = Path(candidate)
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    if executable is None:
        raise SystemExit("cargo did not report the conv2d_oracle_hw executable")
    return executable


def run_raw_gate(host: str, remote_dir: str, linker: str) -> None:
    executable = build_raw_test(linker)
    remote_executable = f"{remote_dir}/conv2d_oracle_hw"
    run(["scp", str(executable), f"{host}:{remote_executable}"])
    test_commands = [
        command_text(
            [
                remote_executable,
                "--exact",
                test,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ]
        )
        for test in RAW_TESTS
    ]
    remote_command = " && ".join(
        [f"chmod +x {shlex.quote(remote_executable)}", *test_commands]
    )
    run(["ssh", host, remote_command])


def write_compiled_fixture(work_dir: Path) -> None:
    (work_dir / "conv.mlir").write_text(
        CONV_MLIR
        + packed_weight_fixtures()
        + grouped_conv_fixture()
        + shift_lane_fixtures()
        + fc_fixture()
        + bert_ffn_fixtures()
        + conv1d_fixtures()
    )
    write_conv1d_fixtures(work_dir)
    rng = np.random.default_rng(20260830)
    weights = rng.uniform(-0.5, 0.5, size=(3, 3, 512, 512)).astype(np.float16)
    np.save(work_dir / "kernel.npy", weights)

    input_tensor = np.zeros((1, 32, 32, 512), dtype=np.float16)
    input_tensor[:, 1:31, 1:31, :] = rng.uniform(
        -0.25, 0.25, size=(1, 30, 30, 512)
    ).astype(np.float16)
    np.save(work_dir / "input.npy", input_tensor)
    np.save(work_dir / "init.npy", np.zeros((1, 30, 30, 512), dtype=np.float32))

    # Same ranges as `main`: |input| <= 0.25 against |weight| <= 0.5 over a
    # 256-deep 1x1 contraction stays where an f32 accumulator and an f16
    # operand agree far inside the tolerance, so a difference here is a
    # kernel-count or output-surface fault, not rounding.
    np.save(
        work_dir / "cout4096_kernel.npy",
        rng.uniform(-0.5, 0.5, size=(1, 1, 256, 4096)).astype(np.float16),
    )
    np.save(
        work_dir / "cout4096_input.npy",
        rng.uniform(-0.25, 0.25, size=(1, 8, 8, 256)).astype(np.float16),
    )
    np.save(
        work_dir / "cout4096_init.npy",
        np.zeros((1, 8, 8, 4096), dtype=np.float32),
    )

    # Non-uniform across x, y *and* channel: a dense-path addressing or
    # staleness fault displaces values rather than changing their count, so
    # uniform data cannot see it.
    np.save(
        work_dir / "dense_cin3_kernel.npy",
        rng.uniform(-0.5, 0.5, size=(16, 3, 3, 3)).astype(np.float32),
    )
    np.save(
        work_dir / "dense_cin3_input.npy",
        rng.uniform(-0.25, 0.25, size=(1, 3, 34, 34)).astype(np.float32),
    )
    np.save(
        work_dir / "dense_cin3_init.npy", np.zeros((1, 16, 32, 32), dtype=np.float32)
    )

    # Shared operands for the three mixed-precision two-dispatch cases. The
    # int8 and fp16 dense halves are separate arrays because the two
    # functions take different element types for the same argument slot.
    np.save(work_dir / "mixed_qi_i8.npy", rng.integers(-128, 128, (1, 64, 32, 32), dtype=np.int8))
    np.save(work_dir / "mixed_qf_i8.npy", rng.integers(-128, 128, (128, 64, 1, 1), dtype=np.int8))
    np.save(work_dir / "mixed_qo_i32.npy", np.zeros((1, 128, 32, 32), dtype=np.int32))
    np.save(
        work_dir / "mixed_qi_f16.npy",
        rng.uniform(-0.5, 0.5, size=(1, 64, 32, 32)).astype(np.float16),
    )
    np.save(
        work_dir / "mixed_qf_f16.npy",
        rng.uniform(-0.5, 0.5, size=(128, 64, 1, 1)).astype(np.float16),
    )
    np.save(work_dir / "mixed_qo_f32.npy", np.zeros((1, 128, 32, 32), dtype=np.float32))
    np.save(
        work_dir / "mixed_di.npy",
        rng.uniform(-0.5, 0.5, size=(1, 144, 113, 113)).astype(np.float16),
    )
    np.save(
        work_dir / "mixed_df.npy",
        rng.uniform(-0.5, 0.5, size=(144, 3, 3)).astype(np.float16),
    )
    np.save(work_dir / "mixed_do.npy", np.zeros((1, 144, 56, 56), dtype=np.float32))

    depthwise_weights = rng.uniform(-0.5, 0.5, size=(3, 3, 40)).astype(np.float16)
    depthwise_input = rng.uniform(-0.25, 0.25, size=(1, 8, 8, 40)).astype(np.float16)
    np.save(work_dir / "depthwise_kernel.npy", depthwise_weights)
    np.save(work_dir / "depthwise_input.npy", depthwise_input)
    np.save(work_dir / "depthwise_init.npy", np.zeros((1, 6, 6, 40), dtype=np.float32))

    # The wide fp16 depthwise ladder. Ranges are the same as the 40-channel
    # case above: nine taps of |input| <= 0.25 times |weight| <= 0.5 cannot
    # leave the range where an f32 accumulator and an f16 operand agree to
    # far better than the 1e-2 the comparison allows, so a difference here
    # is a layout or an addressing fault rather than rounding.
    for name, channels, in_extent, out_extent, nchw in (
        ("depthwise_fp16_c576", 576, 16, 14, False),
        ("depthwise_fp16_c960", 960, 9, 7, False),
        ("depthwise_fp16_c1536", 1536, 16, 14, False),
        ("depthwise_fp16_c1536_s2", 1536, 29, 14, True),
    ):
        in_shape = (
            (1, channels, in_extent, in_extent)
            if nchw
            else (1, in_extent, in_extent, channels)
        )
        out_shape = (
            (1, channels, out_extent, out_extent)
            if nchw
            else (1, out_extent, out_extent, channels)
        )
        kernel_shape = (channels, 3, 3) if nchw else (3, 3, channels)
        np.save(
            work_dir / f"{name}_input.npy",
            rng.uniform(-0.25, 0.25, size=in_shape).astype(np.float16),
        )
        np.save(
            work_dir / f"{name}_kernel.npy",
            rng.uniform(-0.5, 0.5, size=kernel_shape).astype(np.float16),
        )
        np.save(
            work_dir / f"{name}_init.npy", np.zeros(out_shape, dtype=np.float32)
        )

    # int8 fixtures. The values span the full signed range so a wrong
    # zero-point fold or a mis-permuted transpose cannot cancel out, and the
    # accumulators stay far inside i32.
    def i8(*shape: int) -> np.ndarray:
        return rng.integers(-128, 128, size=shape, dtype=np.int8)

    np.save(work_dir / "dense_int8_input.npy", i8(1, 64, 32, 32))
    np.save(work_dir / "dense_int8_kernel.npy", i8(128, 64, 1, 1))
    np.save(
        work_dir / "dense_int8_init.npy", np.zeros((1, 128, 32, 32), dtype=np.int32)
    )

    np.save(work_dir / "dense_int8_3x3_input.npy", i8(1, 32, 34, 34))
    np.save(work_dir / "dense_int8_3x3_kernel.npy", i8(64, 32, 3, 3))
    np.save(
        work_dir / "dense_int8_3x3_init.npy",
        np.zeros((1, 64, 32, 32), dtype=np.int32),
    )

    np.save(work_dir / "dense_int8_cout768_1x1_input.npy", i8(1, 88, 32, 32))
    np.save(work_dir / "dense_int8_cout768_1x1_kernel.npy", i8(768, 88, 1, 1))
    np.save(
        work_dir / "dense_int8_cout768_1x1_init.npy",
        np.zeros((1, 768, 32, 32), dtype=np.int32),
    )
    np.save(work_dir / "dense_int8_cout512_1x1_input.npy", i8(1, 16, 32, 32))
    np.save(work_dir / "dense_int8_cout512_1x1_kernel.npy", i8(512, 16, 1, 1))
    np.save(
        work_dir / "dense_int8_cout512_1x1_init.npy",
        np.zeros((1, 512, 32, 32), dtype=np.int32),
    )

    np.save(work_dir / "dense_int8_cout512_3x3_input.npy", i8(1, 16, 34, 34))
    np.save(work_dir / "dense_int8_cout512_3x3_kernel.npy", i8(512, 16, 3, 3))
    np.save(
        work_dir / "dense_int8_cout512_3x3_init.npy",
        np.zeros((1, 512, 32, 32), dtype=np.int32),
    )

    np.save(work_dir / "depthwise_int8_input.npy", i8(1, 34, 34, 64))
    np.save(work_dir / "depthwise_int8_kernel.npy", i8(3, 3, 64))
    np.save(
        work_dir / "depthwise_int8_init.npy",
        np.zeros((1, 32, 32, 64), dtype=np.int32),
    )

    # Requantized int8. The filter range is deliberately narrower than the
    # input's: at Cin 512 a full-range filter drives every accumulator past
    # the int8 output range and the whole tensor saturates, which would pass
    # the differential while testing nothing but the clamp.
    def i8_small(*shape: int) -> np.ndarray:
        return rng.integers(-8, 8, size=shape, dtype=np.int8)

    def bias_i32(channels: int) -> np.ndarray:
        return rng.integers(-1000, 1000, size=(channels,), dtype=np.int32)

    np.save(work_dir / "requant_int8_1x1_cin512_input.npy", i8(1, 32, 32, 512))
    np.save(work_dir / "requant_int8_1x1_cin512_kernel.npy", i8_small(1, 1, 512, 64))
    np.save(work_dir / "requant_int8_1x1_cin512_bias.npy", bias_i32(64))

    np.save(work_dir / "requant_int8_3x3_cin256_input.npy", i8(1, 34, 34, 256))
    np.save(work_dir / "requant_int8_3x3_cin256_kernel.npy", i8_small(3, 3, 256, 64))
    np.save(work_dir / "requant_int8_3x3_cin256_bias.npy", bias_i32(64))

    np.save(work_dir / "requant_int8_3x3_pad1_input.npy", i8(1, 56, 56, 64))
    np.save(work_dir / "requant_int8_3x3_pad1_kernel.npy", i8_small(3, 3, 64, 64))
    np.save(work_dir / "requant_int8_3x3_pad1_bias.npy", bias_i32(64))

    np.save(work_dir / "requant_int8_3x3_pad1_s2_input.npy", i8(1, 56, 56, 128))
    np.save(work_dir / "requant_int8_3x3_pad1_s2_kernel.npy", i8_small(3, 3, 128, 128))
    np.save(work_dir / "requant_int8_3x3_pad1_s2_bias.npy", bias_i32(128))

    np.save(work_dir / "requant_int8_1x1_then_pad1_input.npy", i8(1, 28, 28, 64))
    np.save(work_dir / "requant_int8_1x1_then_pad1_f1.npy", i8_small(1, 1, 64, 64))
    np.save(work_dir / "requant_int8_1x1_then_pad1_b1.npy", bias_i32(64))
    np.save(work_dir / "requant_int8_1x1_then_pad1_f2.npy", i8_small(3, 3, 64, 64))
    np.save(work_dir / "requant_int8_1x1_then_pad1_b2.npy", bias_i32(64))

    # Depthwise: nine taps per output instead of 9*Cin, so the filter spans the
    # full range (the dense cases' narrow filter would leave every output
    # within a few steps of the zero point).
    # Full-range input and filter: the accumulators are large too, |acc| up
    # to 64 * 128 * 128 (dense) and 9 * 128 * 128 (depthwise).
    np.save(work_dir / "requant_int8_fc_2048x1000_input.npy", i8(1, 1, 1, 2048))
    np.save(work_dir / "requant_int8_fc_2048x1000_kernel.npy", i8_small(1, 1, 2048, 1000))
    np.save(work_dir / "requant_int8_fc_2048x1000_bias.npy", bias_i32(1000))
    np.save(work_dir / "requant_int8_1x1_shift_lanes_input.npy", i8(1, 16, 16, 64))
    np.save(work_dir / "requant_int8_1x1_shift_lanes_kernel.npy", i8(1, 1, 64, 64))
    np.save(work_dir / "requant_int8_1x1_shift_lanes_bias.npy", shift_lane_bias(64 * 128 * 128))
    np.save(work_dir / "requant_int8_dw3x3_shift_lanes_input.npy", i8(1, 16, 16, 64))
    np.save(work_dir / "requant_int8_dw3x3_shift_lanes_kernel.npy", i8(3, 3, 64))
    np.save(work_dir / "requant_int8_dw3x3_shift_lanes_bias.npy", shift_lane_bias(9 * 128 * 128))

    np.save(work_dir / "requant_int8_dw3x3_pad1_input.npy", i8(1, 56, 56, 144))
    np.save(work_dir / "requant_int8_dw3x3_pad1_kernel.npy", i8(3, 3, 144))
    np.save(work_dir / "requant_int8_dw3x3_pad1_bias.npy", bias_i32(144))

    np.save(work_dir / "requant_int8_dw3x3_pad1_s2_input.npy", i8(1, 112, 112, 96))
    np.save(work_dir / "requant_int8_dw3x3_pad1_s2_kernel.npy", i8(3, 3, 96))
    np.save(work_dir / "requant_int8_dw3x3_pad1_s2_bias.npy", bias_i32(96))

    np.save(work_dir / "requant_int8_1x1_then_dw_pad1_input.npy", i8(1, 28, 28, 32))
    np.save(work_dir / "requant_int8_1x1_then_dw_pad1_f1.npy", i8_small(1, 1, 32, 192))
    np.save(work_dir / "requant_int8_1x1_then_dw_pad1_b1.npy", bias_i32(192))
    np.save(work_dir / "requant_int8_1x1_then_dw_pad1_f2.npy", i8(3, 3, 192))
    np.save(work_dir / "requant_int8_1x1_then_dw_pad1_b2.npy", bias_i32(192))

    stem_rng = np.random.default_rng(20261127)
    np.save(work_dir / "requant_int8_stem_zero_zp_input.npy", stem_rng.integers(-128, 128, size=(1, 230, 230, 3), dtype=np.int8))
    np.save(work_dir / "requant_int8_stem_zero_zp_kernel.npy", stem_rng.integers(-8, 8, size=(7, 7, 3, 64), dtype=np.int8))
    np.save(work_dir / "requant_int8_stem_zero_zp_bias.npy", stem_rng.integers(-1000, 1000, size=(64,), dtype=np.int32))

    max_pool_rng = np.random.default_rng(20261126)
    np.save(work_dir / "int8_max_pool_stem_x.npy", max_pool_rng.integers(-128, 128, size=(1, 64, 56, 56), dtype=np.int8))

    residual_rng = np.random.default_rng(20261125)
    np.save(work_dir / "int8_residual_add_relu_a.npy", residual_rng.integers(-128, 128, size=(1, 256, 14, 14), dtype=np.int8))
    np.save(work_dir / "int8_residual_add_relu_b.npy", residual_rng.integers(-128, 128, size=(1, 256, 14, 14), dtype=np.int8))

    # Its own rng, so the shared stream every later fixture draws from does
    # not move.
    cin2048_rng = np.random.default_rng(20261124)
    np.save(work_dir / "requant_int8_1x1_cin2048_input.npy", cin2048_rng.integers(-128, 128, size=(1, 7, 7, 2048), dtype=np.int8))
    np.save(work_dir / "requant_int8_1x1_cin2048_kernel.npy", cin2048_rng.integers(-8, 8, size=(1, 1, 2048, 512), dtype=np.int8))
    np.save(work_dir / "requant_int8_1x1_cin2048_bias.npy", cin2048_rng.integers(-1000, 1000, size=(512,), dtype=np.int32))

    # QDQ BERT's FFN projections as `FuseQdqMatmul` hands them over, an
    # `[1, 1, M, K]` image at M 128; its own rng for the same reason.
    bert_ffn_rng = np.random.default_rng(20261128)
    for name, cin, cout in BERT_FFN_CASES:
        np.save(work_dir / f"{name}_input.npy", bert_ffn_rng.integers(-128, 128, size=(1, 1, BERT_FFN_M, cin), dtype=np.int8))
        np.save(work_dir / f"{name}_kernel.npy", bert_ffn_rng.integers(-8, 8, size=(1, 1, cin, cout), dtype=np.int8))
        np.save(work_dir / f"{name}_bias.npy", bert_ffn_rng.integers(-1000, 1000, size=(cout,), dtype=np.int32))

    np.save(work_dir / "requant_int8_1x1_cin816_input.npy", i8(1, 7, 7, 816))
    np.save(work_dir / "requant_int8_1x1_cin816_kernel.npy", i8_small(1, 1, 816, 224))
    np.save(work_dir / "requant_int8_1x1_cin816_bias.npy", bias_i32(224))

    np.save(work_dir / "requant_int8_1x1_cin816_cout448_input.npy", i8(1, 7, 7, 816))
    np.save(work_dir / "requant_int8_1x1_cin816_cout448_kernel.npy", i8_small(1, 1, 816, 448))
    np.save(work_dir / "requant_int8_1x1_cin816_cout448_bias.npy", bias_i32(448))

    # The folded bias a real QLinearConv produces is `bias - x_zp * sum_k(w)`,
    # which grows with Cin: at these widths with a -128 input zero point it is
    # six or seven digits, not the three the fixtures above use. This case
    # exists to put that magnitude through the BS plane.
    np.save(work_dir / "requant_int8_1x1_large_bias_input.npy", i8(1, 7, 7, 816))
    np.save(work_dir / "requant_int8_1x1_large_bias_kernel.npy", i8_small(1, 1, 816, 448))
    np.save(
        work_dir / "requant_int8_1x1_large_bias_bias.npy",
        rng.integers(-1_000_000, 1_000_000, size=(448,), dtype=np.int32),
    )

    # Accumulator magnitude, not shape. ISSUES.md P8's Cin 1344 anomaly: the
    # one MobileNetV2 convolution that is wrong on this path is the one whose
    # raw accumulators pass 2^19 (885,709 against 482,045 for the widest one
    # that is right), and every fixture above keeps them in the tens of
    # thousands because `i8_small` bounds the filter. These three drive the
    # accumulator alone -- the bias is zero -- at a shape (8x8, Cin 64,
    # Cout 64) far inside everything else measured: input in [100, 127] and
    # filter in [64, 127] put every element's accumulator in
    # [409600, 1032256], straddling 2^19 = 524288 element by element; the
    # negative twin mirrors the input; the control's input in [50, 64] keeps
    # every accumulator in [204800, 520192], just under the line.
    def i8_range(low: int, high: int, *shape: int) -> np.ndarray:
        return rng.integers(low, high + 1, size=shape, dtype=np.int8)

    acc_filter = i8_range(64, 127, 1, 1, 64, 64)
    np.save(work_dir / "requant_int8_1x1_acc_pos_input.npy", i8_range(100, 127, 1, 8, 8, 64))
    np.save(work_dir / "requant_int8_1x1_acc_pos_kernel.npy", acc_filter)
    np.save(work_dir / "requant_int8_1x1_acc_pos_bias.npy", np.zeros((64,), dtype=np.int32))
    np.save(work_dir / "requant_int8_1x1_acc_neg_input.npy", i8_range(-127, -100, 1, 8, 8, 64))
    np.save(work_dir / "requant_int8_1x1_acc_neg_kernel.npy", acc_filter)
    np.save(work_dir / "requant_int8_1x1_acc_neg_bias.npy", np.zeros((64,), dtype=np.int32))
    np.save(work_dir / "requant_int8_1x1_acc_below_input.npy", i8_range(50, 64, 1, 8, 8, 64))
    np.save(work_dir / "requant_int8_1x1_acc_below_kernel.npy", acc_filter)
    np.save(work_dir / "requant_int8_1x1_acc_below_bias.npy", np.zeros((64,), dtype=np.int32))

    # Two requantized convolutions with nothing between them: the first's
    # i8 output is the second's input, so the tensor goes NPU -> NPU with no
    # CPU dispatch in the way. No other fixture chains dispatches, and the
    # two model-only failures on this path (Cout 24 and Cin 1344 -> 448) are
    # the only two edges in MobileNetV2 shaped this way. The control keeps
    # one CPU clamp between the two.
    np.save(work_dir / "requant_int8_chain_input.npy", i8(1, 8, 8, 64))
    np.save(work_dir / "requant_int8_chain_f1.npy", i8_small(1, 1, 64, 64))
    np.save(work_dir / "requant_int8_chain_b1.npy", bias_i32(64))
    np.save(work_dir / "requant_int8_chain_f2.npy", i8_small(1, 1, 64, 64))
    np.save(work_dir / "requant_int8_chain_b2.npy", bias_i32(64))

    # The residual block's tail on the fp16 path: conv, per-channel bias,
    # a skip tensor of the output geometry added in the DPU's EW core, and
    # the EW core's ReLU on the sum (Conv2DDef.epilogue_add). Small values
    # so the f16 intermediate is exact.
    np.save(work_dir / "fp16_residual_relu_input.npy", rng.uniform(-1.0, 1.0, size=(1, 16, 16, 64)).astype(np.float16))
    np.save(work_dir / "fp16_residual_relu_kernel.npy", rng.uniform(-0.25, 0.25, size=(1, 1, 64, 128)).astype(np.float16))
    np.save(work_dir / "fp16_residual_relu_bias.npy", rng.uniform(-1.0, 1.0, size=(128,)).astype(np.float32))
    np.save(work_dir / "fp16_residual_relu_skip.npy", rng.uniform(-2.0, 2.0, size=(1, 16, 16, 128)).astype(np.float16))
    np.save(work_dir / "fp16_conv_pool_conv_chain_input.npy", rng.uniform(-1.0, 1.0, size=(1, 16, 16, 64)).astype(np.float16))
    np.save(work_dir / "fp16_conv_pool_conv_chain_f1.npy", rng.uniform(-0.25, 0.25, size=(1, 1, 64, 64)).astype(np.float16))
    np.save(work_dir / "fp16_conv_pool_conv_chain_f2.npy", rng.uniform(-0.25, 0.25, size=(1, 1, 64, 128)).astype(np.float16))
    np.save(work_dir / "fp16_matmul_chain_lhs.npy", rng.uniform(-1.0, 1.0, size=(64, 128)).astype(np.float32))
    np.save(work_dir / "fp16_matmul_chain_w1.npy", rng.uniform(-0.25, 0.25, size=(128, 128)).astype(np.float32))
    np.save(work_dir / "fp16_matmul_chain_w2.npy", rng.uniform(-0.25, 0.25, size=(128, 64)).astype(np.float32))
    stem_rng = np.random.default_rng(20261127)
    np.save(work_dir / "fp16_stem_space_to_depth_image.npy", stem_rng.uniform(-1.0, 1.0, size=(1, 3, 70, 70)).astype(np.float32))
    np.save(work_dir / "fp16_stem_space_to_depth_filter.npy", stem_rng.uniform(-0.2, 0.2, size=(64, 3, 7, 7)).astype(np.float32))
    patchify_rng = np.random.default_rng(20261126)
    np.save(work_dir / "fp16_patchify_conv_image.npy", patchify_rng.uniform(-1.0, 1.0, size=(1, 64, 64, 3)).astype(np.float32))
    np.save(work_dir / "fp16_patchify_conv_patch.npy", patchify_rng.uniform(-0.1, 0.1, size=(16, 16, 3, 128)).astype(np.float32))
    np.save(work_dir / "fp16_patchify_conv_feature.npy", patchify_rng.uniform(-1.0, 1.0, size=(1, 33, 33, 32)).astype(np.float32))
    np.save(work_dir / "fp16_patchify_conv_down.npy", patchify_rng.uniform(-0.25, 0.25, size=(2, 2, 32, 64)).astype(np.float32))

    depthwise7_rng = np.random.default_rng(20261130)
    np.save(work_dir / "fp16_depthwise_7x7_input.npy", depthwise7_rng.uniform(-1.0, 1.0, size=(1, 96, 20, 20)).astype(np.float32))
    np.save(work_dir / "fp16_depthwise_7x7_filter.npy", depthwise7_rng.uniform(-0.25, 0.25, size=(96, 7, 7)).astype(np.float32))
    grouped_rng = np.random.default_rng(20261129)
    np.save(work_dir / "fp16_grouped_conv_input.npy", grouped_rng.uniform(-1.0, 1.0, size=(1, 64, 18, 18)).astype(np.float32))

    # PACKED_WEIGHT_CASES: their filters are constants in the MLIR
    # (`packed_weight_fixtures`), so only the activations are inputs. Their
    # own rng, so the streams above and below do not move.
    packed_rng = np.random.default_rng(20260911)
    np.save(work_dir / "fp16_conv_packed_weights_input.npy", packed_rng.uniform(-1.0, 1.0, size=(1, 8, 8, 24)).astype(np.float16))
    np.save(work_dir / "fp16_conv3x3_packed_weights_input.npy", packed_rng.uniform(-1.0, 1.0, size=(1, 16, 16, 64)).astype(np.float16))
    np.save(work_dir / "requant_int8_packed_weights_input.npy", packed_rng.integers(-128, 128, size=(1, 8, 8, 64), dtype=np.int64).astype(np.int8))
    np.save(work_dir / "requant_int8_packed_weights_b1.npy", packed_rng.integers(-1000, 1000, size=(64,), dtype=np.int64).astype(np.int32))
    np.save(work_dir / "depthwise_fp16_packed_weights_input.npy", packed_rng.uniform(-0.25, 0.25, size=(1, 16, 16, 576)).astype(np.float16))
    np.save(work_dir / "depthwise_fp16_packed_weights_init.npy", np.zeros((1, 14, 14, 576), dtype=np.float32))

    np.save(work_dir / "requant_int8_1x1_cout1792_input.npy", i8(1, 7, 7, 448))
    np.save(work_dir / "requant_int8_1x1_cout1792_kernel.npy", i8_small(1, 1, 448, 1792))
    np.save(work_dir / "requant_int8_1x1_cout1792_bias.npy", bias_i32(1792))

    np.save(work_dir / "requant_int8_3x3_cin768_input.npy", i8(1, 10, 10, 768))
    np.save(work_dir / "requant_int8_3x3_cin768_kernel.npy", i8_small(3, 3, 768, 128))
    np.save(work_dir / "requant_int8_3x3_cin768_bias.npy", bias_i32(128))

    np.save(work_dir / "depthwise_int8_s2_input.npy", i8(1, 33, 33, 64))
    np.save(work_dir / "depthwise_int8_s2_kernel.npy", i8(3, 3, 64))
    np.save(
        work_dir / "depthwise_int8_s2_init.npy",
        np.zeros((1, 16, 16, 64), dtype=np.int32),
    )


# The device flags the transform spec hardcodes, shared by every Rocket
# compile below. Kept in one place so the three-stage build and the
# preprocessing dump cannot drift apart.
ROCKET_DEVICE_FLAGS = [
    "--iree-hal-target-device=rocket_device=rocket",
    "--iree-hal-target-device=cpu_device=local",
    "--iree-hal-local-target-device-backends=llvm-cpu",
    "--iree-hal-default-device=cpu_device",
    "--iree-hal-indirect-command-buffers=false",
    "--iree-llvmcpu-target-cpu=generic",
]


def compile_modules(
    work_dir: Path, compiler: Path, opt: Path, transform_spec: Path
) -> None:
    source = work_dir / "conv.mlir"
    run(
        [
            str(compiler),
            str(source),
            "-o",
            str(work_dir / "cpu.vmfb"),
            "--iree-hal-target-backends=llvm-cpu",
            "--iree-llvmcpu-target-cpu=generic",
        ]
    )

    # Three stages, not one, because `rocket-pin-unclaimed-dispatches` has to
    # run between the flow and stream phases and no plugin hook exists that
    # late -- exactly what `rocket-compiler` does for a model (see
    # agent-docs/developer-tools.md, "Placement pinning"). A single `iree-compile` skips it, and since the
    # transform spec's int8 epilogue became a fusible `linalg.generic` that is
    # no longer safe even for one convolution: the epilogue dispatch's only
    # producer is the Rocket dispatch, so Stream's affinity analysis places it
    # on @rocket_device and serialization dies on an op that is not a
    # convolution. Compiling here the way the product compiles also means this
    # gate stops testing a pipeline nothing ships.
    flow = work_dir / "rocket_flow.mlir"
    pinned = work_dir / "rocket_flow_pinned.mlir"
    run(
        [
            str(compiler),
            str(source),
            "-o",
            str(flow),
            f"--iree-preprocessing-transform-spec-filename={transform_spec}",
            "--iree-llvmcpu-target-triple=aarch64-linux-gnu",
            *ROCKET_DEVICE_FLAGS,
            "--compile-to=flow",
        ]
    )
    run(
        [
            str(opt),
            str(flow),
            "-o",
            str(pinned),
            "--pass-pipeline=builtin.module(rocket-pin-unclaimed-dispatches,rocket-assign-layout,rocket-pack-weights)",
        ]
    )
    # The packed-weight cases exist to run the driver's direct-bind path. If
    # rocket-pack-weights stopped packing one it would still pass, through
    # the runtime packer, so each must dispatch at its `_packed` clone here.
    # A clone records the one filter it was packed for (`packed_filter`), so
    # each further filter shape of an executable gets a uniqued `_packed_<n>`.
    pinned_text = pinned.read_text()
    for function, executable in PACKED_WEIGHT_CASES:
        match = re.search(
            rf"util\.func public @{re.escape(function)}\b(?P<body>.*?)"
            r"(?=\n\s*util\.func (?:public|private) @|\Z)",
            pinned_text,
            re.DOTALL,
        )
        if match is None or not re.search(
            r"flow\.dispatch @" + re.escape(executable) + r"_packed(?:_\d+)?::",
            match.group("body"),
        ):
            raise SystemExit(
                f"{function} was not packed by rocket-pack-weights; the differential "
                "would run the runtime packer and prove nothing about weights_packed"
            )
    # The grouped convolution must reach the per-slice lowering, not just the
    # block-diagonal dense one: rocket-pack-weights retargets it at the
    # `_packed_g<groups>` clone (Conv2DDef.groups), uniqued like the dense
    # clones when the executable has more than one grouped filter shape.
    for function, executable in GROUPED_CASES:
        match = re.search(
            rf"util\.func public @{re.escape(function)}\b(?P<body>.*?)"
            r"(?=\n\s*util\.func (?:public|private) @|\Z)",
            pinned_text,
            re.DOTALL,
        )
        if match is None or not re.search(
            r"flow\.dispatch @" + re.escape(executable) + r"(?:_\d+)?::", match.group("body")
        ):
            raise SystemExit(
                f"{function} was not packed as a grouped convolution; the differential "
                "would run the block-diagonal dense convolution and prove nothing about "
                "Conv2DDef.groups"
            )
    run(
        [
            str(compiler),
            str(pinned),
            "-o",
            str(work_dir / "rocket.vmfb"),
            f"--iree-preprocessing-transform-spec-filename={transform_spec}",
            "--iree-llvmcpu-target-triple=aarch64-linux-gnu",
            *ROCKET_DEVICE_FLAGS,
            "--compile-from=flow",
        ]
    )
    preprocessing = work_dir / "rocket_preprocessing.mlir"
    run(
        [
            str(compiler),
            str(source),
            "-o",
            str(preprocessing),
            f"--iree-preprocessing-transform-spec-filename={transform_spec}",
            *ROCKET_DEVICE_FLAGS,
            "--compile-to=preprocessing",
            "--mlir-print-op-generic=false",
        ]
    )
    preprocessing_text = preprocessing.read_text()
    # The marker is the dispatch, not the call: @__transform_main inlines the
    # @call_rocket_* wrappers, so `util.call` no longer survives to
    # preprocessing. The dispatch is the better check anyway -- it is the thing
    # that actually reaches the NPU -- and naming the *executable* per case is
    # what keeps a requantized dispatch from satisfying an accumulator case's
    # check, which is the discrimination the retired call-name form provided.
    for function, executable in (
        ("dense_int8_3x3", "rocket_dynamic_int8_executable"),
        ("dense_int8_cout512_1x1", "rocket_dynamic_int8_executable"),
        ("dense_int8_cout512_3x3", "rocket_dynamic_int8_executable"),
        # Its per-channel factors are 1/4 to 1, so it keeps the factors
        # binding, on the `_per_channel` clone rocket-drop-unit-channel-scales
        # makes when unit-factor dispatches share the executable.
        ("requant_int8_1x1_cin512", "rocket_dynamic_int8_requant_executable_per_channel"),
        ("requant_int8_1x1_cin816", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_1x1_cin2048", "rocket_dynamic_int8_requant_executable"),
        *((name, "rocket_dynamic_int8_requant_executable") for name, _, _ in BERT_FFN_CASES),
        ("int8_residual_add_relu", "rocket_elementwise_add_int8_relu_executable"),
        ("int8_max_pool_stem", "rocket_pooling_max_int8_pad1_executable_s2"),
        ("requant_int8_stem_zero_zp", "rocket_dynamic_int8_requant_s2_executable"),
        ("requant_int8_1x1_cin816_cout448", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_1x1_large_bias", "rocket_dynamic_int8_requant_executable"),
        ("fp16_residual_relu", "rocket_dynamic_residual_relu_executable"),
        ("fp16_conv_pool_conv_chain", "rocket_pooling_max_executable_s2"),
        ("fp16_matmul_chain", "rocket_matmul_executable"),
        ("fp16_patchify_conv", "rocket_matmul_executable"),
        # Both stem convolutions on the pad-1 executables, so the CNA pads.
        ("conv1d_whisper_stem", "rocket_dynamic_pad1_executable"),
        ("conv1d_whisper_stem_s2", "rocket_dynamic_pad1_executable_s2"),
        ("conv1d_whisper_stem_s2_normal", "rocket_dynamic_pad1_executable_s2"),
        ("fp16_stem_space_to_depth", "rocket_pooling_max_pad1_executable_s2"),
        ("fp16_grouped_conv", "rocket_dynamic_executable"),
        ("fp16_depthwise_7x7", "rocket_dynamic_depthwise_executable"),
        *PACKED_WEIGHT_CASES,
        ("requant_int8_chain", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_chain_cpu_between", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_1x1_acc_pos", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_1x1_acc_neg", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_1x1_acc_below", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_1x1_cout1792", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_3x3_cin768", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_3x3_cin256", "rocket_dynamic_int8_requant_executable"),
        ("requant_int8_3x3_pad1", "rocket_dynamic_int8_requant_pad1_executable"),
        ("requant_int8_3x3_pad1_s2", "rocket_dynamic_int8_requant_pad1_s2_executable"),
        ("requant_int8_1x1_then_pad1", "rocket_dynamic_int8_requant_pad1_executable"),
        ("requant_int8_dw3x3_pad1", "rocket_dynamic_depthwise_int8_requant_pad1_executable"),
        # The BS shift lanes: factors down to 2^-48, both on a `_per_channel`
        # clone since the unit-factor cases share their executables.
        ("requant_int8_1x1_shift_lanes", "rocket_dynamic_int8_requant_executable_per_channel"),
        ("requant_int8_fc_2048x1000", "rocket_dynamic_int8_requant_executable_per_channel"),
        (
            "requant_int8_dw3x3_shift_lanes",
            "rocket_dynamic_depthwise_int8_requant_pad1_executable_per_channel",
        ),
        ("requant_int8_dw3x3_pad1_s2", "rocket_dynamic_depthwise_int8_requant_pad1_s2_executable"),
        ("requant_int8_1x1_then_dw_pad1", "rocket_dynamic_depthwise_int8_requant_pad1_executable"),
        # The fp16 depthwise widths the 2026-09-09 admission raise added. If
        # one stops reaching its matcher the differential would compare the
        # CPU with itself and pass, which is the whole reason this check
        # exists.
        ("depthwise_fp16_c576", "rocket_dynamic_depthwise_executable"),
        ("depthwise_fp16_c960", "rocket_dynamic_depthwise_executable"),
        ("depthwise_fp16_c1536", "rocket_dynamic_depthwise_executable"),
        ("depthwise_fp16_c1536_s2", "rocket_dynamic_depthwise_executable_s2"),
        # The dense Cout the 2026-09-09 channel raise added, for the same
        # reason: if it stopped reaching a matcher the differential would
        # compare the CPU with itself and pass.
        ("dense_fp16_cout4096", "rocket_dynamic_executable"),
    ):
        match = re.search(
            rf"util\.func public @{re.escape(function)}\b(?P<body>.*?)"
            r"(?=\n\s*util\.func (?:public|private) @|\Z)",
            preprocessing_text,
            re.DOTALL,
        )
        if match is None or not re.search(
            r"flow\.dispatch @" + re.escape(executable) + r"\b", match.group("body")
        ):
            raise SystemExit(
                f"{function} no longer reaches its Rocket matcher; refusing to run "
                "a CPU-versus-CPU differential"
            )
    rocket_bytes = (work_dir / "rocket.vmfb").read_bytes()
    if b"rocket-flatbuffer-v1" not in rocket_bytes or b"RKT1" not in rocket_bytes:
        raise SystemExit("compiled module contains no serialized Rocket executable")
    # Without this, a case whose shape quietly stops matching its matcher
    # would still "pass": it would just run entirely on the CPU on both
    # sides of the differential and agree with itself.
    # Matched with a negative lookahead rather than `in`: the stride-1
    # depthwise name is a prefix of the stride-2 one, so a plain substring
    # test for it can never fail -- the stride-2 executable alone satisfies
    # it. That silently defeated this check, whose whole job is to notice a
    # case that stopped reaching its matcher.
    for executable in (
        b"rocket_dynamic_int8_requant_executable",
        b"rocket_dynamic_int8_executable",
        b"rocket_dynamic_depthwise_int8_executable",
        b"rocket_dynamic_depthwise_int8_executable_s2",
        # The fp16 pair the mixed two-dispatch cases need.
        b"rocket_dynamic_executable",
        b"rocket_dynamic_depthwise_executable_s2",
    ):
        if not re.search(re.escape(executable) + rb"(?!_s2)", rocket_bytes):
            raise SystemExit(
                f"compiled module has no {executable.decode()}: the int8 case for it "
                "no longer reaches a Rocket matcher, so the gate would test nothing"
            )


def run_cpu_reference(
    work_dir: Path,
    host_runtime: Path,
    function: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
) -> None:
    run(
        [
            str(host_runtime),
            f"--module={work_dir / 'cpu.vmfb'}",
            f"--function={function}",
            "--device=local-task",
            *(f"--input=@{work_dir / name}" for name in input_names),
            *(f"--output=@{work_dir / name}" for name in output_names),
        ]
    )


def run_rocket_module(
    host: str,
    remote_dir: str,
    work_dir: Path,
    board_runtime: Path,
    function: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    tolerate_failure: bool = False,
) -> bool:
    """Runs one function on the board, returning whether it executed.

    `tolerate_failure` is for a `known_failure` case, which may fail by not
    running at all rather than by computing the wrong numbers. Since the
    driver grew a hung-job deadline, `mixed_int8_then_depthwise` does
    exactly that: it hangs the NPU, the watchdog kills the job at ~500 ms,
    and `iree-run-module` now correctly refuses the result instead of
    handing back a half-written buffer. Raising there would abort the whole
    gate over a failure it is meant to tolerate.
    """
    staged = [board_runtime, work_dir / "rocket.vmfb"]
    staged += [work_dir / name for name in input_names]
    run(["scp", *(str(path) for path in staged), f"{host}:{remote_dir}/"])
    runtime_name = board_runtime.name
    remote_command = " && ".join(
        [
            f"cd {shlex.quote(remote_dir)}",
            f"chmod +x {shlex.quote(runtime_name)}",
            command_text(
                [
                    *(["env", *BOARD_ENV] if BOARD_ENV else []),
                    f"./{runtime_name}",
                    "--module=rocket.vmfb",
                    f"--function={function}",
                    "--device=rocket",
                    "--device=local-task",
                    *(f"--input=@{name}" for name in input_names),
                    *(f"--output=@{name}" for name in output_names),
                ]
            ),
        ]
    )
    if tolerate_failure:
        if not run_allowing_failure(["ssh", host, remote_command]):
            return False
    else:
        run(["ssh", host, remote_command])
    # Only reached when the module actually ran, so there are outputs to
    # fetch. A case that did not execute wrote none, and the caller must not
    # go on to compare them.
    for name in output_names:
        run(["scp", f"{host}:{remote_dir}/{name}", str(work_dir / name)])
    return True


def compare_outputs(
    work_dir: Path, cpu_name: str, rocket_name: str, atol: float, rtol: float
) -> bool:
    """Prints the differential and returns whether it matched.

    Returns rather than exiting so a known failure can be reported without
    taking the gate down with it; the caller decides what a mismatch means.
    """
    cpu = np.load(work_dir / cpu_name).astype(np.float64)
    rocket = np.load(work_dir / rocket_name).astype(np.float64)
    if cpu.shape != rocket.shape:
        raise SystemExit(f"output shape mismatch: CPU {cpu.shape}, Rocket {rocket.shape}")
    absolute_error = np.abs(cpu - rocket)
    allowed_error = atol + rtol * np.abs(cpu)
    mismatches = int(np.count_nonzero(absolute_error > allowed_error))
    max_error = float(absolute_error.max(initial=0.0))
    print(
        f"compiled VMFB differential ({rocket_name}): "
        f"max|error|={max_error:.8g}, mismatches={mismatches}/{cpu.size}, "
        f"atol={atol}, rtol={rtol}"
    )
    return mismatches == 0


# The cases whose filters are constants, so `rocket-pack-weights` packs them
# at compile time and the driver binds the packed stream directly
# (Conv2DDef.weights_packed / MatmulDef.weights_packed, COMPILER_ROADMAP.md
# 6.3). Each names the executable its dispatch reaches before packing; the
# pinned program must dispatch it at that executable's `_packed` clone, or
# the differential would pass through the runtime packer and prove nothing.
PACKED_WEIGHT_CASES = (
    ("fp16_conv_packed_weights", "rocket_dynamic_executable"),
    ("fp16_conv3x3_packed_weights", "rocket_dynamic_executable"),
    ("requant_int8_packed_weights", "rocket_dynamic_int8_requant_executable"),
    ("depthwise_fp16_packed_weights", "rocket_dynamic_depthwise_executable"),
)


def hex_constant(values: np.ndarray) -> str:
    """An MLIR `dense<"0x...">` literal: the array's bytes, element order."""
    return '"0x' + np.ascontiguousarray(values).tobytes().hex() + '"'


# The per-channel factors of the two shift-lane cases: 64 channels from 1
# down to ~2^-48, an irregular mantissa on each so no factor is a bare power
# of two. Each is written to the BS plane as a 15-bit mantissa and a
# per-channel shift (`bs_channel_multiplier_and_shift`); the shifts run 14
# to 62.
SHIFT_LANE_FACTORS = np.array(
    [2.0 ** (-0.75 * c) * (1.0 - 0.4 * ((c * 5) % 7) / 6.0) for c in range(64)],
    dtype=np.float32,
)
SHIFT_LANE_SCALE = 2.0e-3
SHIFT_LANE_ZP = 3


def shift_lane_bias(acc_bound: int) -> np.ndarray:
    """Biases that put each shift-lane channel mid-range despite its factor.

    The bias is added before the factor, so `b = t / (scale * m)` makes a
    channel's output about `t` codes however small `m` is -- which is what
    tests the mantissa and the shift exactly rather than watching every
    small-factor channel round to 0. It also puts a near-full-scale `i32`
    through the BS multiply, as a stock per-channel model's near-dead
    channels do. Past where an `i32` can reach, the bias saturates and the
    channel's output does go to ~0; the gate then checks that a deep shift
    is a 0 and not garbage.
    """
    targets = np.array([((c * 37) % 161) - 80 for c in range(64)], dtype=np.float64)
    raw = targets / (SHIFT_LANE_SCALE * SHIFT_LANE_FACTORS.astype(np.float64))
    limit = float(2**31 - 1 - acc_bound)
    return np.clip(np.round(raw), -limit, limit).astype(np.int32)


def fc_fixture() -> str:
    """ResNet50's classifier as `rocket-fuse-qdq-conv` lowers a QDQ Gemm: a
    1x1 image of 2048 channels into 1000, per-channel factors 1/4 to 1.

    A 1x1 image is geometry no other requantized fixture has; every other
    one is at least 7x7.
    """
    factors = ", ".join(f"{0.25 + 0.75 * ((c * 7) % 16) / 15:.8e}" for c in range(1000))
    return f"""
// ---- a QDQ classifier on the requantized path ----
func.func @requant_int8_fc_2048x1000(%input: tensor<1x1x1x2048xi8>, %filter: tensor<1x1x2048x1000xi8>, %bias: tensor<1000xi32>) -> tensor<1x1x1x1000xi8> {{
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x1x1x1000xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x1x1x1000xi32>) -> tensor<1x1x1x1000xi32>
  %c_acc = linalg.conv_2d_nhwc_hwcf
      {{dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}}
      ins(%input, %filter : tensor<1x1x1x2048xi8>, tensor<1x1x2048x1000xi8>)
      outs(%c_acc_init : tensor<1x1x1x1000xi32>) -> tensor<1x1x1x1000xi32>
  %out_scale = arith.constant 4.000000e-03 : f32
  %out_zp = arith.constant -70 : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x1x1x1000xi8>
  %factors = arith.constant dense<[{factors}]> : tensor<1000xf32>
  %out = linalg.generic {{
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
      ins(%c_acc, %bias, %factors, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x1x1x1000xi32>, tensor<1000xi32>, tensor<1000xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x1x1x1000xi8>) {{
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  }} -> tensor<1x1x1x1000xi8>
  return %out : tensor<1x1x1x1000xi8>
}}
"""


# QDQ BERT-base's FFN projections, 768 -> 3072 and 3072 -> 768, on the
# `[1, 1, M, K]` image `FuseQdqMatmul` builds: the shapes that took the
# requantized 1x1 ceiling 2048 -> 3072 (HAL gate
# `int8_requant_bert_ffn_matches_oracle`).
BERT_FFN_M = 128
BERT_FFN_CASES = (
    ("requant_int8_1x1_bert_ffn_up", 768, 3072),
    ("requant_int8_1x1_bert_ffn_down", 3072, 768),
)


def bert_ffn_fixtures() -> str:
    """The BERT FFN projections in the canonical requantized form."""
    functions = []
    for name, cin, cout in BERT_FFN_CASES:
        image = f"1x1x{BERT_FFN_M}x{cin}xi8"
        acc = f"1x1x{BERT_FFN_M}x{cout}xi32"
        out = f"1x1x{BERT_FFN_M}x{cout}xi8"
        functions.append(f"""
func.func @{name}(%input: tensor<{image}>, %filter: tensor<1x1x{cin}x{cout}xi8>, %bias: tensor<{cout}xi32>) -> tensor<{out}> {{
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3.000000e-04 : f32
  %zp = arith.constant -6 : i32
  %int8_min = arith.constant -1.280000e+02 : f32
  %int8_max = arith.constant 1.270000e+02 : f32
  %acc_empty = tensor.empty() : tensor<{acc}>
  %acc_init = linalg.fill ins(%zero : i32) outs(%acc_empty : tensor<{acc}>) -> tensor<{acc}>
  %acc = linalg.conv_2d_nhwc_hwcf
      {{dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}}
      ins(%input, %filter : tensor<{image}>, tensor<1x1x{cin}x{cout}xi8>)
      outs(%acc_init : tensor<{acc}>) -> tensor<{acc}>
  %out_empty = tensor.empty() : tensor<{out}>
  %unit_scale = arith.constant dense<1.000000e+00> : tensor<{cout}xf32>
  %out = linalg.generic {{
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
      ins(%acc, %bias, %unit_scale, %scale, %zp, %int8_min, %int8_max
          : tensor<{acc}>, tensor<{cout}xi32>, tensor<{cout}xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<{out}>) {{
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %s: f32, %z: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %s : f32
      %rounded = math.roundeven %scaled : f32
      %zf = arith.sitofp %z : i32 to f32
      %offset = arith.addf %rounded, %zf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  }} -> tensor<{out}>
  return %out : tensor<{out}>
}}
""")
    return "".join(functions)


def shift_lane_fixtures() -> str:
    """A dense and a depthwise requantized case on the BS shift lanes."""
    factors = ", ".join(f"{float(m):.8e}" for m in SHIFT_LANE_FACTORS)
    body = f"""
  %out_scale = arith.constant {SHIFT_LANE_SCALE:.6e} : f32
  %out_zp = arith.constant {SHIFT_LANE_ZP} : i32
  %out_min = arith.constant -1.280000e+02 : f32
  %out_max = arith.constant 1.270000e+02 : f32
  %out_empty = tensor.empty() : tensor<1x16x16x64xi8>
  %factors = arith.constant dense<[{factors}]> : tensor<64xf32>
  %out = linalg.generic {{
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
      ins(%c_acc, %bias, %factors, %out_scale, %out_zp, %out_min, %out_max
          : tensor<1x16x16x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%out_empty : tensor<1x16x16x64xi8>) {{
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  }} -> tensor<1x16x16x64xi8>
  return %out : tensor<1x16x16x64xi8>
}}
"""
    return f"""
// ---- per-channel factors on the BS shift lanes ----
// Factors from 1 down to ~2^-48 (SHIFT_LANE_FACTORS), with biases that keep
// each channel's output mid-range (shift_lane_bias). A lone 16-bit BS
// multiplier lane resolves a factor to 2^-14; these need its per-channel
// shift. The dense case is a 1x1, the depthwise one a 3x3 with the -128
// pad fill of #rocket_dynamic_depthwise_int8_requant_pad1_target.

func.func @requant_int8_1x1_shift_lanes(%input: tensor<1x16x16x64xi8>, %filter: tensor<1x1x64x64xi8>, %bias: tensor<64xi32>) -> tensor<1x16x16x64xi8> {{
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x16x16x64xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x16x16x64xi32>) -> tensor<1x16x16x64xi32>
  %c_acc = linalg.conv_2d_nhwc_hwcf
      {{dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}}
      ins(%input, %filter : tensor<1x16x16x64xi8>, tensor<1x1x64x64xi8>)
      outs(%c_acc_init : tensor<1x16x16x64xi32>) -> tensor<1x16x16x64xi32>{body}
func.func @requant_int8_dw3x3_shift_lanes(%input: tensor<1x16x16x64xi8>, %filter: tensor<3x3x64xi8>, %bias: tensor<64xi32>) -> tensor<1x16x16x64xi8> {{
  %c_fill = arith.constant -128 : i8
  %c_padded = tensor.pad %input low[0, 1, 1, 0] high[0, 1, 1, 0] {{
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c_fill : i8
  }} : tensor<1x16x16x64xi8> to tensor<1x18x18x64xi8>
  %c_zero = arith.constant 0 : i32
  %c_acc_empty = tensor.empty() : tensor<1x16x16x64xi32>
  %c_acc_init = linalg.fill ins(%c_zero : i32) outs(%c_acc_empty : tensor<1x16x16x64xi32>) -> tensor<1x16x16x64xi32>
  %c_acc = linalg.depthwise_conv_2d_nhwc_hwc
      {{dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}}
      ins(%c_padded, %filter : tensor<1x18x18x64xi8>, tensor<3x3x64xi8>)
      outs(%c_acc_init : tensor<1x16x16x64xi32>) -> tensor<1x16x16x64xi32>{body}"""


def packed_weight_fixtures() -> str:
    """The PACKED_WEIGHT_CASES functions, with their filters as constants.

    Rendered rather than written into CONV_MLIR because a filter worth
    testing is not a splat -- a uniform filter makes every output channel
    the same and cannot see a mis-permuted coefficient -- and a few thousand
    literal f16 values are better generated than pasted. Their own rng, so
    the existing fixtures' input streams do not move.
    """
    rng = np.random.default_rng(20260910)
    f1 = rng.uniform(-0.25, 0.25, size=(1, 1, 24, 40)).astype(np.float16)
    f3 = rng.uniform(-0.125, 0.125, size=(3, 3, 64, 64)).astype(np.float16)
    fq = rng.integers(-8, 8, size=(1, 1, 64, 64), dtype=np.int8)
    fd = rng.uniform(-0.5, 0.5, size=(3, 3, 576)).astype(np.float16)
    return f"""
// ---- constant filters, packed at compile time by rocket-pack-weights ----
// fp16 1x1 at Cin 24 -> Cout 40: neither channel count fills its padding
// unit, so the packed stream is wider than the filter (32 x 40 lanes).
func.func @fp16_conv_packed_weights(%input: tensor<1x8x8x24xf16>) -> tensor<1x8x8x40xf32> {{
  %filter = arith.constant dense<{hex_constant(f1)}> : tensor<1x1x24x40xf16>
  %zero = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<1x8x8x40xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x8x8x40xf32>) -> tensor<1x8x8x40xf32>
  %out = linalg.conv_2d_nhwc_hwcf
      {{dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}}
      ins(%input, %filter : tensor<1x8x8x24xf16>, tensor<1x1x24x40xf16>)
      outs(%init : tensor<1x8x8x40xf32>) -> tensor<1x8x8x40xf32>
  return %out : tensor<1x8x8x40xf32>
}}

// fp16 3x3, valid, at whole padding units: the tap order of the blocked
// layout, on the shape class every ResNet block has.
func.func @fp16_conv3x3_packed_weights(%input: tensor<1x16x16x64xf16>) -> tensor<1x14x14x64xf32> {{
  %filter = arith.constant dense<{hex_constant(f3)}> : tensor<3x3x64x64xf16>
  %zero = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<1x14x14x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x14x14x64xf32>) -> tensor<1x14x14x64xf32>
  %out = linalg.conv_2d_nhwc_hwcf
      {{dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}}
      ins(%input, %filter : tensor<1x16x16x64xf16>, tensor<3x3x64x64xf16>)
      outs(%init : tensor<1x14x14x64xf32>) -> tensor<1x14x14x64xf32>
  return %out : tensor<1x14x14x64xf32>
}}

// The requantized int8 lowering: the affine packer, with the weight zero
// point in the padding lanes. Same epilogue as requant_int8_chain's first
// convolution.
func.func @requant_int8_packed_weights(%input: tensor<1x8x8x64xi8>, %b1: tensor<64xi32>) -> tensor<1x8x8x64xi8> {{
  %f1 = arith.constant dense<{hex_constant(fq)}> : tensor<1x1x64x64xi8>
  %a_zero = arith.constant 0 : i32
  %a_scale = arith.constant 2.000000e-02 : f32
  %a_zp = arith.constant 3 : i32
  %a_min = arith.constant -1.280000e+02 : f32
  %a_max = arith.constant 1.270000e+02 : f32
  %a_acc_empty = tensor.empty() : tensor<1x8x8x64xi32>
  %a_acc_init = linalg.fill ins(%a_zero : i32) outs(%a_acc_empty : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %a_acc = linalg.conv_2d_nhwc_hwcf
      {{dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}}
      ins(%input, %f1 : tensor<1x8x8x64xi8>, tensor<1x1x64x64xi8>)
      outs(%a_acc_init : tensor<1x8x8x64xi32>) -> tensor<1x8x8x64xi32>
  %a_empty = tensor.empty() : tensor<1x8x8x64xi8>
  %a_channel_scale = arith.constant dense<1.000000e+00> : tensor<64xf32>
  %a = linalg.generic {{
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d3)>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> ()>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}}
      ins(%a_acc, %b1, %a_channel_scale, %a_scale, %a_zp, %a_min, %a_max
          : tensor<1x8x8x64xi32>, tensor<64xi32>, tensor<64xf32>, f32, i32, f32, f32)
      outs(%a_empty : tensor<1x8x8x64xi8>) {{
    ^bb0(%raw: i32, %channel_bias: i32, %channel_mul: f32, %sc: f32, %zpv: i32, %low: f32, %high: f32, %unused: i8):
      %biased = arith.addi %raw, %channel_bias : i32
      %real = arith.sitofp %biased : i32 to f32
      %channel_scaled = arith.mulf %real, %channel_mul : f32
      %scaled = arith.mulf %channel_scaled, %sc : f32
      %rounded = math.roundeven %scaled : f32
      %zpf = arith.sitofp %zpv : i32 to f32
      %offset = arith.addf %rounded, %zpf : f32
      %low_clamped = arith.maximumf %offset, %low : f32
      %clamped = arith.minimumf %low_clamped, %high : f32
      %narrowed = arith.fptosi %clamped : f32 to i8
      linalg.yield %narrowed : i8
  }} -> tensor<1x8x8x64xi8>
  return %a : tensor<1x8x8x64xi8>
}}

// Depthwise fp16: the tap-major packer with its padded-channel stride.
func.func @depthwise_fp16_packed_weights(%input: tensor<1x16x16x576xf16>, %init: tensor<1x14x14x576xf32>) -> tensor<1x14x14x576xf32> {{
  %filter = arith.constant dense<{hex_constant(fd)}> : tensor<3x3x576xf16>
  %0 = linalg.depthwise_conv_2d_nhwc_hwc
      {{dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>}}
      ins(%input, %filter : tensor<1x16x16x576xf16>, tensor<3x3x576xf16>)
      outs(%init : tensor<1x14x14x576xf32>) -> tensor<1x14x14x576xf32>
  return %0 : tensor<1x14x14x576xf32>
}}
"""


# Grouped convolutions and the clone rocket-pack-weights must retarget them
# at -- 8 groups of 8 channels.
GROUPED_CASES = (("fp16_grouped_conv", "rocket_dynamic_executable_packed_g8"),)

# Whisper-tiny's two stem convolutions (ISSUES.md P12), at their real
# extents and in the form the ONNX import writes them: NCW f16 data widened
# to f32, a "same" pad of 1 on the width, the bias broadcast into the init.
# `rocket-expand-conv1d-to-conv2d` makes each a 3x3 convolution of unit
# height whose top and bottom filter rows are zero, and the pad-1 path
# claims it with the CNA padding both axes. (name, Cin, W, stride, data).
CONV1D_CASES = (
    ("conv1d_whisper_stem", 80, 3000, 1, "ternary"),
    ("conv1d_whisper_stem_s2", 384, 3000, 2, "ternary"),
    ("conv1d_whisper_stem_s2_normal", 384, 3000, 2, "normal"),
)
CONV1D_COUT = 384


def conv1d_fixtures() -> str:
    out = []
    for name, cin, width, stride, _ in CONV1D_CASES:
        cout = CONV1D_COUT
        out_width = (width + 2 - 3) // stride + 1
        out.append(
            f"""
func.func @{name}(%x: tensor<1x{cin}x{width}xf16>, %w: tensor<{cout}x{cin}x3xf16>, %b: tensor<{cout}xf16>) -> tensor<1x{cout}x{out_width}xf32> {{
  %zero = arith.constant 0.000000e+00 : f32
  %xe = arith.extf %x : tensor<1x{cin}x{width}xf16> to tensor<1x{cin}x{width}xf32>
  %we = arith.extf %w : tensor<{cout}x{cin}x3xf16> to tensor<{cout}x{cin}x3xf32>
  %be = arith.extf %b : tensor<{cout}xf16> to tensor<{cout}xf32>
  %padded = tensor.pad %xe low[0, 0, 1] high[0, 0, 1] {{
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %zero : f32
  }} : tensor<1x{cin}x{width}xf32> to tensor<1x{cin}x{width + 2}xf32>
  %empty = tensor.empty() : tensor<1x{cout}x{out_width}xf32>
  %bias = linalg.broadcast ins(%be : tensor<{cout}xf32>) outs(%empty : tensor<1x{cout}x{out_width}xf32>) dimensions = [0, 2]
  %0 = linalg.conv_1d_ncw_fcw {{dilations = dense<1> : vector<1xi64>, strides = dense<{stride}> : vector<1xi64>}}
      ins(%padded, %we : tensor<1x{cin}x{width + 2}xf32>, tensor<{cout}x{cin}x3xf32>)
      outs(%bias : tensor<1x{cout}x{out_width}xf32>) -> tensor<1x{cout}x{out_width}xf32>
  return %0 : tensor<1x{cout}x{out_width}xf32>
}}
"""
        )
    return "".join(out)


def write_conv1d_fixtures(work_dir: Path) -> None:
    """Ternary data for the exact cases (every product and sum, at most
    3 x 384 + 4, is exact in f16 inputs and either accumulator), and one
    realistic-magnitude case for the tolerance check ternary data cannot
    make: it never rounds."""
    rng = np.random.default_rng(20261129)
    for name, cin, width, _, data in CONV1D_CASES:
        cout = CONV1D_COUT
        if data == "ternary":
            x = rng.integers(-1, 2, size=(1, cin, width)).astype(np.float16)
            w = rng.integers(-1, 2, size=(cout, cin, 3)).astype(np.float16)
            b = rng.integers(-4, 5, size=(cout,)).astype(np.float16)
        else:
            x = rng.normal(0.0, 1.0, size=(1, cin, width)).astype(np.float16)
            w = rng.uniform(-0.05, 0.05, size=(cout, cin, 3)).astype(np.float16)
            b = rng.uniform(-0.5, 0.5, size=(cout,)).astype(np.float16)
        np.save(work_dir / f"{name}_input.npy", x)
        np.save(work_dir / f"{name}_kernel.npy", w)
        np.save(work_dir / f"{name}_bias.npy", b)


def grouped_conv_fixture() -> str:
    """A ResNeXt-style grouped 3x3 convolution with a constant filter.

    rocket-block-diagonal-grouped-conv only rewrites a constant filter (a
    runtime one would be expanded on the CPU every call), so the filter is
    rendered into the MLIR rather than passed in. 8 groups of 8 channels: a
    mis-placed block or a group read against the wrong input slice shows as
    whole channels wrong. Its own rng.
    """
    rng = np.random.default_rng(20261128)
    filt = rng.uniform(-0.25, 0.25, size=(8, 8, 8, 3, 3)).astype(np.float32)
    return f"""
// ---- grouped convolution, as the ONNX importer spells it ----
// rocket-block-diagonal-grouped-conv turns it into a dense 3x3 with a
// block-diagonal filter, which the dense Rocket path claims.
func.func @fp16_grouped_conv(%input: tensor<1x64x18x18xf32>) -> tensor<1x64x16x16xf32> {{
  %filter = arith.constant dense<{hex_constant(filt)}> : tensor<8x8x8x3x3xf32>
  %zero = arith.constant 0.000000e+00 : f32
  %grouped = tensor.expand_shape %input [[0], [1, 2], [3], [4]] output_shape [1, 8, 8, 18, 18]
      : tensor<1x64x18x18xf32> into tensor<1x8x8x18x18xf32>
  %empty = tensor.empty() : tensor<1x8x8x16x16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x8x8x16x16xf32>) -> tensor<1x8x8x16x16xf32>
  %conv = linalg.conv_2d_ngchw_gfchw
      {{dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>}}
      ins(%grouped, %filter : tensor<1x8x8x18x18xf32>, tensor<8x8x8x3x3xf32>)
      outs(%init : tensor<1x8x8x16x16xf32>) -> tensor<1x8x8x16x16xf32>
  %out = tensor.collapse_shape %conv [[0], [1, 2], [3], [4]]
      : tensor<1x8x8x16x16xf32> into tensor<1x64x16x16xf32>
  return %out : tensor<1x64x16x16xf32>
}}
"""


class Case(NamedTuple):
    """One compiled differential case.

    `known_failure`, when set, is the reason this case is expected to differ
    from the CPU reference. Such a case is run and reported but does not fail
    the gate -- and fails it if it ever *passes*, so the list cannot rot.
    """

    function: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    # Scalar, or one entry per output. A two-dispatch case needs the latter:
    # its int8 half is exact integer arithmetic while its fp16 half is not,
    # and a tolerance loose enough for the fp16 output would hide a real
    # error of tens of thousands in an i32 accumulator.
    atol: float | tuple[float, ...]
    rtol: float | tuple[float, ...]
    known_failure: str | None = None

    def tolerances(self, index: int) -> tuple[float, float]:
        atol = self.atol[index] if isinstance(self.atol, tuple) else self.atol
        rtol = self.rtol[index] if isinstance(self.rtol, tuple) else self.rtol
        return atol, rtol


MIXED_INT8_INPUTS = (
    "mixed_qi_i8.npy",
    "mixed_qf_i8.npy",
    "mixed_qo_i32.npy",
    "mixed_di.npy",
    "mixed_df.npy",
    "mixed_do.npy",
)

MIXED_FP16_INPUTS = (
    "mixed_qi_f16.npy",
    "mixed_qf_f16.npy",
    "mixed_qo_f32.npy",
    "mixed_di.npy",
    "mixed_df.npy",
    "mixed_do.npy",
)


def wait_for_quiet_npu(host: str, budget_seconds: float = 20.0) -> None:
    """Blocks until every NPU core's runtime-PM state reads `suspended`.

    A hung job leaves the device sick for seconds, and the state crosses
    processes -- so a gate started right after one (a deliberate repro, an
    aborted run, another session) can have its *first* case fail for reasons
    that have nothing to do with it. That happened on 2026-09-05: the compiled
    gate aborted on case 0, a pure fp16 512-channel 3x3, which then passed 3 of
    3 in isolation and passes in the full gate from a quiet device. Waiting
    here turns "the first case hangs" into either a clean start or an explicit
    complaint about the board.

    Cores read `suspended` once the driver's autosuspend has cycled the power
    domain, which is also what clears the wide-output poisoning ISSUES.md C8
    describes. A board that never settles is reported and not waited on
    forever: the gate still runs, because a missing sysfs path should not stop
    a developer's run, but the warning says what to suspect.
    """
    probe = (
        "for i in $(seq 1 %d); do "
        "s=$(cat /sys/devices/platform/*.npu/power/runtime_status 2>/dev/null); "
        '[ -n "$s" ] || { echo missing; exit 0; }; '
        'case "$s" in *active*) sleep 1;; *) echo quiet; exit 0;; esac; '
        "done; echo busy"
    ) % int(budget_seconds)
    state = capture(["ssh", host, probe]).splitlines()[-1].strip()
    if state == "quiet":
        return
    if state == "missing":
        print(
            "  note: no NPU runtime_status on the board; skipping the quiet-device "
            "check",
            flush=True,
        )
        return
    print(
        f"  WARNING: the NPU was still active after {budget_seconds:.0f}s. A job "
        "hung recently and the device may still be sick, which shows up as the "
        "FIRST case failing for no reason of its own. Re-run from a quiet board "
        "before believing a failure below.",
        flush=True,
    )


def run_compiled_gate(
    host: str,
    remote_dir: str,
    work_dir: Path,
    compiler: Path,
    opt: Path,
    host_runtime: Path,
    board_runtime: Path,
    transform_spec: Path,
    atol: float,
    rtol: float,
    only: list[str] | None = None,
) -> None:
    write_compiled_fixture(work_dir)
    compile_modules(work_dir, compiler, opt, transform_spec)
    wait_for_quiet_npu(host)
    # int8 cases are compared exactly (atol=rtol=0), not with the fp16
    # tolerances: the whole path is integer arithmetic, so any difference at
    # all is a bug. That matters more than it sounds -- the failure mode the
    # CBUF sweeps found is an all-zero output that completes successfully,
    # and a tolerance wide enough for fp16 rounding would still catch that,
    # but an exact check also catches a single wrong accumulator lane.
    cases = [
        Case(
            "main",
            ("input.npy", "kernel.npy", "init.npy"),
            ("out_rocket.npy",),
            atol,
            rtol,
        ),
        Case(
            "dense_fp16_cout4096",
            ("cout4096_input.npy", "cout4096_kernel.npy", "cout4096_init.npy"),
            ("dense_fp16_cout4096_out_rocket.npy",),
            atol,
            rtol,
        ),
        Case(
            "depthwise",
            ("depthwise_input.npy", "depthwise_kernel.npy", "depthwise_init.npy"),
            ("depthwise_out_rocket.npy",),
            atol,
            rtol,
        ),
        Case(
            "dense_int8",
            ("dense_int8_input.npy", "dense_int8_kernel.npy", "dense_int8_init.npy"),
            ("dense_int8_out_rocket.npy",),
            0.0,
            0.0,
        ),
        # Tighter than the shared default (0.05/0.02), because these
        # fixtures were built so it can be: nine taps of |input| <= 0.25
        # times |weight| <= 0.5 keeps every accumulator small, and the
        # measured spread on `planck` 2026-09-09 is 1.6e-4 to 2.4e-4 across
        # all four. 1e-3 is four times the worst of those -- enough headroom
        # for f16 rounding on another input draw, and far too little for a
        # channel-group permutation, a tile-boundary fault or a zeroed
        # surface to slip through.
        *(
            Case(
                name,
                (f"{name}_input.npy", f"{name}_kernel.npy", f"{name}_init.npy"),
                (f"{name}_out_rocket.npy",),
                1e-3,
                0.0,
            )
            for name in (
                "depthwise_fp16_c576",
                "depthwise_fp16_c960",
                "depthwise_fp16_c1536",
                "depthwise_fp16_c1536_s2",
            )
        ),
        Case(
            "dense_cin3",
            ("dense_cin3_input.npy", "dense_cin3_kernel.npy", "dense_cin3_init.npy"),
            ("dense_cin3_out_rocket.npy",),
            1e-2,
            1e-2,
        ),
        # Requantized int8 is compared with atol=1, not exactly, and that is
        # a property of the arithmetic rather than a hedge. The hardware
        # applies `clamp((accumulator * scale + 2^(shift-1)) >> shift)` with
        # the multiplier encoded as a 15-bit mantissa and a shift, while the
        # CPU form multiplies in f32 and rounds half to even. The two agree
        # everywhere except where the real product lands exactly on .5, where
        # the encoded multiplier falls on one side or the other. Measured on
        # `planck` 2026-09-03: 0.02-0.32% of elements differ, every one of
        # them by exactly 1, and every one of them an exact tie -- fitting
        # `half_up` on the encoded multiplier reproduces the device's output
        # on all 131072 elements of the 1x1 case. An error that is not a tie
        # is a bug, and atol=1 with rtol=0 still catches every failure mode
        # this path has shown: a saturated tensor, an all-zero output, or the
        # 128x scale error a wrong BS-plane gain produces.
        Case(
            "requant_int8_1x1_cin512",
            (
                "requant_int8_1x1_cin512_input.npy",
                "requant_int8_1x1_cin512_kernel.npy",
                "requant_int8_1x1_cin512_bias.npy",
            ),
            ("requant_int8_1x1_cin512_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_3x3_cin256",
            (
                "requant_int8_3x3_cin256_input.npy",
                "requant_int8_3x3_cin256_kernel.npy",
                "requant_int8_3x3_cin256_bias.npy",
            ),
            ("requant_int8_3x3_cin256_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_3x3_pad1",
            (
                "requant_int8_3x3_pad1_input.npy",
                "requant_int8_3x3_pad1_kernel.npy",
                "requant_int8_3x3_pad1_bias.npy",
            ),
            ("requant_int8_3x3_pad1_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_3x3_pad1_s2",
            (
                "requant_int8_3x3_pad1_s2_input.npy",
                "requant_int8_3x3_pad1_s2_kernel.npy",
                "requant_int8_3x3_pad1_s2_bias.npy",
            ),
            ("requant_int8_3x3_pad1_s2_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_then_pad1",
            (
                "requant_int8_1x1_then_pad1_input.npy",
                "requant_int8_1x1_then_pad1_f1.npy",
                "requant_int8_1x1_then_pad1_b1.npy",
                "requant_int8_1x1_then_pad1_f2.npy",
                "requant_int8_1x1_then_pad1_b2.npy",
            ),
            ("requant_int8_1x1_then_pad1_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_fc_2048x1000",
            (
                "requant_int8_fc_2048x1000_input.npy",
                "requant_int8_fc_2048x1000_kernel.npy",
                "requant_int8_fc_2048x1000_bias.npy",
            ),
            ("requant_int8_fc_2048x1000_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_shift_lanes",
            (
                "requant_int8_1x1_shift_lanes_input.npy",
                "requant_int8_1x1_shift_lanes_kernel.npy",
                "requant_int8_1x1_shift_lanes_bias.npy",
            ),
            ("requant_int8_1x1_shift_lanes_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_dw3x3_shift_lanes",
            (
                "requant_int8_dw3x3_shift_lanes_input.npy",
                "requant_int8_dw3x3_shift_lanes_kernel.npy",
                "requant_int8_dw3x3_shift_lanes_bias.npy",
            ),
            ("requant_int8_dw3x3_shift_lanes_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_dw3x3_pad1",
            (
                "requant_int8_dw3x3_pad1_input.npy",
                "requant_int8_dw3x3_pad1_kernel.npy",
                "requant_int8_dw3x3_pad1_bias.npy",
            ),
            ("requant_int8_dw3x3_pad1_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_dw3x3_pad1_s2",
            (
                "requant_int8_dw3x3_pad1_s2_input.npy",
                "requant_int8_dw3x3_pad1_s2_kernel.npy",
                "requant_int8_dw3x3_pad1_s2_bias.npy",
            ),
            ("requant_int8_dw3x3_pad1_s2_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_then_dw_pad1",
            (
                "requant_int8_1x1_then_dw_pad1_input.npy",
                "requant_int8_1x1_then_dw_pad1_f1.npy",
                "requant_int8_1x1_then_dw_pad1_b1.npy",
                "requant_int8_1x1_then_dw_pad1_f2.npy",
                "requant_int8_1x1_then_dw_pad1_b2.npy",
            ),
            ("requant_int8_1x1_then_dw_pad1_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_cin816",
            (
                "requant_int8_1x1_cin816_input.npy",
                "requant_int8_1x1_cin816_kernel.npy",
                "requant_int8_1x1_cin816_bias.npy",
            ),
            ("requant_int8_1x1_cin816_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_cin2048",
            (
                "requant_int8_1x1_cin2048_input.npy",
                "requant_int8_1x1_cin2048_kernel.npy",
                "requant_int8_1x1_cin2048_bias.npy",
            ),
            ("requant_int8_1x1_cin2048_out_rocket.npy",),
            1.0,
            0.0,
        ),
        *(
            Case(
                name,
                (f"{name}_input.npy", f"{name}_kernel.npy", f"{name}_bias.npy"),
                (f"{name}_out_rocket.npy",),
                1.0,
                0.0,
            )
            for name, _, _ in BERT_FFN_CASES
        ),
        Case(
            "int8_residual_add_relu",
            ("int8_residual_add_relu_a.npy", "int8_residual_add_relu_b.npy"),
            ("int8_residual_add_relu_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "int8_max_pool_stem",
            ("int8_max_pool_stem_x.npy",),
            ("int8_max_pool_stem_out_rocket.npy",),
            0.0,
            0.0,
        ),
        Case(
            "requant_int8_stem_zero_zp",
            (
                "requant_int8_stem_zero_zp_input.npy",
                "requant_int8_stem_zero_zp_kernel.npy",
                "requant_int8_stem_zero_zp_bias.npy",
            ),
            ("requant_int8_stem_zero_zp_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_cin816_cout448",
            (
                "requant_int8_1x1_cin816_cout448_input.npy",
                "requant_int8_1x1_cin816_cout448_kernel.npy",
                "requant_int8_1x1_cin816_cout448_bias.npy",
            ),
            ("requant_int8_1x1_cin816_cout448_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_large_bias",
            (
                "requant_int8_1x1_large_bias_input.npy",
                "requant_int8_1x1_large_bias_kernel.npy",
                "requant_int8_1x1_large_bias_bias.npy",
            ),
            ("requant_int8_1x1_large_bias_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "fp16_residual_relu",
            (
                "fp16_residual_relu_input.npy",
                "fp16_residual_relu_kernel.npy",
                "fp16_residual_relu_bias.npy",
                "fp16_residual_relu_skip.npy",
            ),
            ("fp16_residual_relu_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_conv_pool_conv_chain",
            (
                "fp16_conv_pool_conv_chain_input.npy",
                "fp16_conv_pool_conv_chain_f1.npy",
                "fp16_conv_pool_conv_chain_f2.npy",
            ),
            ("fp16_conv_pool_conv_chain_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_matmul_chain",
            (
                "fp16_matmul_chain_lhs.npy",
                "fp16_matmul_chain_w1.npy",
                "fp16_matmul_chain_w2.npy",
            ),
            ("fp16_matmul_chain_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_patchify_conv",
            (
                "fp16_patchify_conv_image.npy",
                "fp16_patchify_conv_patch.npy",
                "fp16_patchify_conv_feature.npy",
                "fp16_patchify_conv_down.npy",
            ),
            ("fp16_patchify_conv_patch_out.npy", "fp16_patchify_conv_down_out.npy"),
            0.05,
            0.02,
        ),
        Case(
            "fp16_stem_space_to_depth",
            (
                "fp16_stem_space_to_depth_image.npy",
                "fp16_stem_space_to_depth_filter.npy",
            ),
            ("fp16_stem_space_to_depth_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_depthwise_7x7",
            ("fp16_depthwise_7x7_input.npy", "fp16_depthwise_7x7_filter.npy"),
            ("fp16_depthwise_7x7_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_grouped_conv",
            ("fp16_grouped_conv_input.npy",),
            ("fp16_grouped_conv_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_conv_packed_weights",
            ("fp16_conv_packed_weights_input.npy",),
            ("fp16_conv_packed_weights_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "fp16_conv3x3_packed_weights",
            ("fp16_conv3x3_packed_weights_input.npy",),
            ("fp16_conv3x3_packed_weights_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "requant_int8_packed_weights",
            (
                "requant_int8_packed_weights_input.npy",
                "requant_int8_packed_weights_b1.npy",
            ),
            ("requant_int8_packed_weights_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "depthwise_fp16_packed_weights",
            (
                "depthwise_fp16_packed_weights_input.npy",
                "depthwise_fp16_packed_weights_init.npy",
            ),
            ("depthwise_fp16_packed_weights_out_rocket.npy",),
            0.05,
            0.02,
        ),
        Case(
            "requant_int8_chain",
            (
                "requant_int8_chain_input.npy",
                "requant_int8_chain_f1.npy",
                "requant_int8_chain_b1.npy",
                "requant_int8_chain_f2.npy",
                "requant_int8_chain_b2.npy",
            ),
            ("requant_int8_chain_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_chain_cpu_between",
            (
                "requant_int8_chain_input.npy",
                "requant_int8_chain_f1.npy",
                "requant_int8_chain_b1.npy",
                "requant_int8_chain_f2.npy",
                "requant_int8_chain_b2.npy",
            ),
            ("requant_int8_chain_cpu_between_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_acc_pos",
            (
                "requant_int8_1x1_acc_pos_input.npy",
                "requant_int8_1x1_acc_pos_kernel.npy",
                "requant_int8_1x1_acc_pos_bias.npy",
            ),
            ("requant_int8_1x1_acc_pos_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_acc_neg",
            (
                "requant_int8_1x1_acc_neg_input.npy",
                "requant_int8_1x1_acc_neg_kernel.npy",
                "requant_int8_1x1_acc_neg_bias.npy",
            ),
            ("requant_int8_1x1_acc_neg_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_acc_below",
            (
                "requant_int8_1x1_acc_below_input.npy",
                "requant_int8_1x1_acc_below_kernel.npy",
                "requant_int8_1x1_acc_below_bias.npy",
            ),
            ("requant_int8_1x1_acc_below_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_1x1_cout1792",
            (
                "requant_int8_1x1_cout1792_input.npy",
                "requant_int8_1x1_cout1792_kernel.npy",
                "requant_int8_1x1_cout1792_bias.npy",
            ),
            ("requant_int8_1x1_cout1792_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "requant_int8_3x3_cin768",
            (
                "requant_int8_3x3_cin768_input.npy",
                "requant_int8_3x3_cin768_kernel.npy",
                "requant_int8_3x3_cin768_bias.npy",
            ),
            ("requant_int8_3x3_cin768_out_rocket.npy",),
            1.0,
            0.0,
        ),
        Case(
            "dense_int8_3x3",
            ("dense_int8_3x3_input.npy", "dense_int8_3x3_kernel.npy", "dense_int8_3x3_init.npy"),
            ("dense_int8_3x3_out_rocket.npy",),
            0.0,
            0.0,
        ),
        Case(
            "dense_int8_cout768_1x1",
            (
                "dense_int8_cout768_1x1_input.npy",
                "dense_int8_cout768_1x1_kernel.npy",
                "dense_int8_cout768_1x1_init.npy",
            ),
            ("dense_int8_cout768_1x1_out_rocket.npy",),
            0.0,
            0.0,
        ),
        Case(
            "dense_int8_cout512_1x1",
            ("dense_int8_cout512_1x1_input.npy", "dense_int8_cout512_1x1_kernel.npy", "dense_int8_cout512_1x1_init.npy"),
            ("dense_int8_cout512_1x1_out_rocket.npy",),
            0.0,
            0.0,
        ),
        Case(
            "dense_int8_cout512_3x3",
            ("dense_int8_cout512_3x3_input.npy", "dense_int8_cout512_3x3_kernel.npy", "dense_int8_cout512_3x3_init.npy"),
            ("dense_int8_cout512_3x3_out_rocket.npy",),
            0.0,
            0.0,
        ),
        Case(
            "depthwise_int8",
            ("depthwise_int8_input.npy", "depthwise_int8_kernel.npy", "depthwise_int8_init.npy"),
            ("depthwise_int8_out_rocket.npy",),
            0.0,
            0.0,
        ),
        Case(
            "depthwise_int8_s2",
            ("depthwise_int8_s2_input.npy", "depthwise_int8_s2_kernel.npy", "depthwise_int8_s2_init.npy"),
            ("depthwise_int8_s2_out_rocket.npy",),
            0.0,
            0.0,
        ),
        # Two Rocket dispatches sharing a command buffer. Tolerances are
        # per output: the int8 half is exact, the fp16 depthwise half is not.
        Case(
            "mixed_fp16_then_depthwise",
            MIXED_FP16_INPUTS,
            ("mixed_fp16_then_depthwise_dense.npy", "mixed_fp16_then_depthwise_dw.npy"),
            1e-2,
            1e-2,
        ),
        Case(
            "mixed_depthwise_then_fp16",
            MIXED_FP16_INPUTS,
            ("mixed_depthwise_then_fp16_dense.npy", "mixed_depthwise_then_fp16_dw.npy"),
            1e-2,
            1e-2,
        ),
        Case(
            "mixed_depthwise_then_int8",
            MIXED_INT8_INPUTS,
            ("mixed_depthwise_then_int8_dense.npy", "mixed_depthwise_then_int8_dw.npy"),
            (0.0, 1e-2),
            (0.0, 1e-2),
        ),
        Case(
            "mixed_int8_then_depthwise",
            MIXED_INT8_INPUTS,
            ("mixed_int8_then_depthwise_dense.npy", "mixed_int8_then_depthwise_dw.npy"),
            (0.0, 1e-2),
            (0.0, 1e-2),
        ),
        # ISSUES.md P12: ternary data compares exactly, the realistic case
        # under the fp16 tolerance.
        *(
            Case(
                name,
                (f"{name}_input.npy", f"{name}_kernel.npy", f"{name}_bias.npy"),
                (f"{name}_out_rocket.npy",),
                0.0 if data == "ternary" else atol,
                0.0 if data == "ternary" else rtol,
            )
            for name, _, _, _, data in CONV1D_CASES
        ),
    ]
    if only:
        wanted = set(only)
        unknown = wanted - {case.function for case in cases}
        if unknown:
            raise SystemExit(f"--only matched no case: {sorted(unknown)}")
        cases = [case for case in cases if case.function in wanted]
    unexpected_passes = []
    for case in cases:
        cpu_names = tuple(
            f"{case.function}_cpu_{index}.npy" for index in range(len(case.outputs))
        )
        run_cpu_reference(work_dir, host_runtime, case.function, case.inputs, cpu_names)
        executed = run_rocket_module(
            host,
            remote_dir,
            work_dir,
            board_runtime,
            case.function,
            case.inputs,
            case.outputs,
            tolerate_failure=case.known_failure is not None,
        )
        if not executed:
            # Only reachable for a known failure -- every other case still
            # raises inside `run`. Not executing is a way of not matching,
            # and which way it failed is worth printing: if this case ever
            # goes back to returning numbers, the entry needs re-reading.
            matched = False
            print(f"  {case.function}: did not execute (see the error above)")
        else:
            # `all()` over a generator would stop at the first mismatch; a
            # list keeps every output's numbers on screen, which is the whole
            # point of a two-dispatch case.
            results = [
                compare_outputs(work_dir, cpu_name, rocket_name, *case.tolerances(index))
                for index, (cpu_name, rocket_name) in enumerate(
                    zip(cpu_names, case.outputs)
                )
            ]
            matched = all(results)
        if case.known_failure:
            if matched:
                unexpected_passes.append(case.function)
                print(f"  {case.function}: UNEXPECTEDLY PASSED -- see below")
            else:
                print(f"  {case.function}: known failure, not gating. {case.known_failure}")
        elif not matched:
            raise SystemExit("compiled Rocket convolution differs from the CPU reference")

    # A known failure that starts passing is itself a gate failure: the entry
    # is now a lie, and the bug it documents deserves a real assertion rather
    # than a comment nobody re-checks.
    if unexpected_passes:
        raise SystemExit(
            "known-failure case(s) now pass and must be promoted to real gate "
            f"cases: {', '.join(unexpected_passes)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--board-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="environment setting for every board run of the compiled module (repeatable), "
        "e.g. ROCKET_NPU_CORES=3",
    )
    parser.add_argument(
        "--board",
        required=True,
        help="SSH host name or config alias identifying the RK3588 board",
    )
    parser.add_argument(
        "--compiler",
        type=Path,
        default=ROOT / "iree-build/build/tools/iree-compile",
    )
    parser.add_argument(
        "--opt",
        type=Path,
        default=ROOT / "iree-build/build/tools/iree-opt",
        help="iree-opt with the Rocket plugin registered; runs "
        "rocket-pin-unclaimed-dispatches, rocket-assign-layout and rocket-pack-weights between the flow and stream phases, "
        "which a single iree-compile invocation cannot do",
    )
    parser.add_argument(
        "--host-runtime",
        type=Path,
        default=ROOT / "iree-build/build/tools/iree-run-module",
    )
    parser.add_argument(
        "--board-runtime",
        type=Path,
        default=ROOT / "iree-build/host-aarch64/build/iree/tools/iree-run-module",
    )
    parser.add_argument(
        "--transform-spec",
        type=Path,
        default=ROOT / "rocket-compiler-plugin/target/Rocket/rocket_conv2d_transform_spec.mlir",
    )
    parser.add_argument("--cross-linker", default="aarch64-linux-gnu-gcc")
    parser.add_argument("--atol", type=float, default=0.05)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument(
        "--only",
        action="append",
        metavar="FUNCTION",
        help="run only these compiled cases, by function name; repeatable. "
        "The NPU's state is order-dependent enough that one case can leave "
        "the device sick for the next, so a filter is how a single case gets "
        "a clean verdict (see ISSUES.md and npu-wedges-after-failed-job).",
    )
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--skip-compiled", action="store_true")
    parser.add_argument(
        "--keep-remote",
        action="store_true",
        help="leave staged artifacts in the printed remote temporary directory",
    )
    args = parser.parse_args()
    for setting in args.board_env:
        if "=" not in setting:
            parser.error(f"--board-env expects KEY=VALUE, got {setting!r}")
    BOARD_ENV.extend(args.board_env)

    if args.skip_raw and args.skip_compiled:
        raise SystemExit("both gates were skipped")
    if not args.skip_compiled:
        require_file(args.compiler, "iree-compile")
        require_file(args.opt, "iree-opt")
        require_file(args.host_runtime, "host iree-run-module")
        require_file(args.board_runtime, "aarch64 iree-run-module")
        require_file(args.transform_spec, "Rocket transform spec")

    remote_dir = capture(
        ["ssh", args.board, f"mktemp -d {REMOTE_PREFIX}XXXXXX"]
    )
    if not remote_dir.startswith(REMOTE_PREFIX):
        raise SystemExit(f"board returned an unexpected temporary path: {remote_dir!r}")
    print(f"board staging directory: {remote_dir}")

    try:
        if not args.skip_raw:
            print("\n== raw ConvPlan/NPU oracle matrices ==")
            run_raw_gate(args.board, remote_dir, args.cross_linker)
        if not args.skip_compiled:
            print("\n== compiled VMFB CPU differential ==")
            with tempfile.TemporaryDirectory(
                prefix="iree-rocket-conv-regression-"
            ) as temporary:
                run_compiled_gate(
                    args.board,
                    remote_dir,
                    Path(temporary),
                    args.compiler,
                    args.opt,
                    args.host_runtime,
                    args.board_runtime,
                    args.transform_spec,
                    args.atol,
                    args.rtol,
                    args.only,
                )
    finally:
        if args.keep_remote:
            print(f"keeping board artifacts at {remote_dir}")
        else:
            run(["ssh", args.board, f"rm -rf -- {shlex.quote(remote_dir)}"])

    completed = []
    if not args.skip_raw:
        completed.append("raw oracle")
    if not args.skip_compiled:
        completed.append("compiled VMFB differential")
    print(f"\nPASS: ConvPlan/NPU {' and '.join(completed)} regression gate(s)")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"command failed with exit code {error.returncode}", file=sys.stderr)
        sys.exit(error.returncode or 1)
