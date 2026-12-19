# Kernel patches

Every measured result in this repository runs mainline `accel/rocket` plus
out-of-tree patches: unconditional PPU completion, NPU clock control, and
reset before IOMMU detach. Only one of them, stable core numbering, is
upstream (7.3.8). On a stock module,
every pooling job is killed by the watchdog, so most models fail outright.

The patches live in one directory per kernel series. This project tracks
one series at a time, and each holds one approved patch set:

| Directory | Series | Kernel the board runs | Approved set | Status |
|---|---|---|---|---|
| [`7.3/`](7.3/README.md) | 7.3 | Armbian `7.3.8-edge-rockchip64` (since 2026-12-18; 7.3.6 before) | Igor Paunovic's NPU DVFS series (v2) plus this project's PPU, reset and large-buffer fixes: eight patches, a devicetree overlay, a udev rule. NPU at 1 GHz. Armbian 7.3.8 carries the DVFS series itself, so there only `0006`-`0008` are applied | **Tracked; approved for v0.1.0** |

Until 2026-12-01, `7.3/` held an earlier three-patch set (PPU completion,
the clock as a module parameter up to 600 MHz, reset before detach). Results
dated before the 0.1.0 release survey were measured on it. Its files are at
tag [`v0.1.0-rc2`](https://github.com/boydjohnson/iree-rocket/tree/v0.1.0-rc2/kernel-patches/7.3);
[`7.3/README.md`](7.3/README.md) says what carried over.

A stable bump within the tracked series (7.3.6 to 7.3.7) updates that
directory's files in place, following its README's recipe. Moving to a new
series (7.4) adds a new directory and makes it the tracked one; the old
directory stays as it was, for anyone still on that kernel, and is not
updated again.

Read [`agent-docs/board-setup.md`](../agent-docs/board-setup.md) alongside
this when bringing up a board.

## Licence

The patches are **GPL-2.0**, as derivative works of Linux. This repository's
own Apache-2.0-with-LLVM-exception licence does not cover this directory.
Files with their own SPDX header (the devicetree overlay is
`GPL-2.0+ OR MIT`) are under that. Each series' README records authorship
file by file: in `7.3/`, Igor Paunovic's DVFS series, Greg Tomko's reset fix
from [`gregordinary/patches`](https://github.com/gregordinary/patches), and
this project's PPU change.
