# Kernel patches

Every measured result in this repository runs mainline `accel/rocket` plus
three out-of-tree patches: unconditional PPU completion, NPU clock control,
and reset before IOMMU detach. None of them is upstream. On a stock module,
every pooling job is killed by the watchdog, so most models fail outright.

The patches live in one directory per kernel series. This project tracks
one series at a time:

| Directory | Series | Kernel the board runs | Status |
|---|---|---|---|
| [`7.3/`](7.3/README.md) | 7.3 | Armbian `7.3.6-edge-rockchip64` | **Tracked.** The patches, what each fixes, how to apply and build them, and the recipe for a stable bump |

A stable bump within the tracked series (7.3.6 to 7.3.7) updates that
directory's files in place, following its README's recipe. Moving to a new
series (7.4) adds a new directory and makes it the tracked one; the old
directory stays as it was, for anyone still on that kernel, and is not
updated again.

Read [`agent-docs/board-setup.md`](../agent-docs/board-setup.md) alongside
this when bringing up a board.

## Licence

Every file under this directory is **GPL-2.0**, as a derivative work of
Linux. This repository's own Apache-2.0-with-LLVM-exception licence does not
cover it. Two of the three patches are Greg Tomko's, from
[`gregordinary/patches`](https://github.com/gregordinary/patches); each
series' README records authorship file by file.
