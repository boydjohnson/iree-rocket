# Kernel patches, 7.3 series — Armbian `7.3.8-edge-rockchip64`

This directory is the 7.3 series this project tracks; see
[`../README.md`](../README.md) for the layout. It holds the **patch set
approved for v0.1.0**: Igor Paunovic's RK3588 NPU DVFS series (v2), rebased
onto Armbian 7.3.6, plus this project's three fixes. The release was measured
on it, with the NPU at 1 GHz. `0008` was added afterwards, on 2026-12-02. It
changes nothing for a buffer under 2 GiB, which is every buffer the release
allocated.

> ### Since 2026-12-18 the board runs Armbian 7.3.8
>
> Armbian's 7.3.8 kernel already carries the DVFS series: `0001` is in
> upstream stable 7.3.8, Armbian applies `0002`-`0005` itself
> (`rk3588-npu-dvfs-v2.patch`), and Armbian's base devicetree has the same
> OPP table and NPU cooling map as the overlay. **On 7.3.8, apply only
> `0006`-`0008`.** Armbian still lacks those three, so its stock module
> watchdog-kills every pooling job. `0006` and `0007` apply unchanged.
> `0008` is rebased, because upstream 7.3.8 moved the per-file IOMMU
> domain into `struct rocket_vm`. The 7.3.6 version of `0008` is at tag
> [`v0.1.0-rc5`](https://github.com/boydjohnson/iree-rocket/tree/v0.1.0-rc5/kernel-patches/7.3).
> `0001`-`0005` stay here unchanged for Armbian 7.3.6, which does not
> carry them. See *When Armbian bumps the kernel* for what changed.

The board needs all of it: eight patches to the `rocket` module (on 7.3.8,
the three the kernel lacks), a devicetree overlay with the NPU's operating
points (on 7.3.8, Armbian's devicetree has them already), and a udev rule
that sets the devfreq governor. Only `0001` has reached upstream, in
7.3.8 stable. On a stock
module the stack does not merely run slower: every pooling job is killed by
the watchdog, so most models fail outright. If you are bringing up a board,
read [`agent-docs/board-setup.md`](../../agent-docs/board-setup.md)
alongside this.

> ### Until 2026-12-01 this directory held a three-patch set
>
> `0001` (PPU completion), `081` (the NPU clock as a module parameter, up to
> 600 MHz) and `088` (reset before IOMMU detach). Every result in this
> repository dated before the 0.1.0 release survey was measured on it. Two of
> the three are here unchanged: `0006` is the old `0001` and `0007` is the
> old `088`, hand-merged with one devfreq call. `081` is replaced by devfreq
> (`0003`-`0005` and the overlay); **do not stack the two**, because both
> drive `clk_npu`, and devfreq requires that nothing sets the rate behind
> the OPP core's back. The old files are at tag
> [`v0.1.0-rc2`](https://github.com/boydjohnson/iree-rocket/tree/v0.1.0-rc2/kernel-patches/7.3).

## What is here

| File | What it is | Without it |
|---|---|---|
| `0001`-`0005` | Igor Paunovic's DVFS series: stable core numbering, clock-rate restore, devfreq, and a devfreq cooling device. **Already in Armbian 7.3.8**; apply them only on 7.3.6 | The NPU stays at its 200 MHz boot rate. Outputs are bit-identical at every clock; ResNet50 fp16 runs about 2x slower |
| `0006-…PPU-status-checks…` | Unconditional PPU completion (this project) | Armbian's module arms only the DPU interrupts, so **every pooling job is watchdog-killed at ~500 ms**. A single-tile pool still returns the right answer; a tiled one does not, because only its first task runs before the kill |
| `0007-…reset-the-NPU-before-detaching…` | Reset before IOMMU detach (Greg Tomko) | A job timeout detaches the IOMMU group while the core is still mid-DMA, the `rk_iommu` stall handshake times out, and in-flight DMA can land in pages the kernel has already reused -- observed as page-table corruption in the submitting process after a burst of timeouts |
| `0008-…Fix-BO-creation-failing-for-buffers-of-2-GiB…` | Buffers of 2 GiB and over (this project) | **Every buffer of 2 GiB or more fails with `ENOMEM`**, and the next buffer on that file descriptor fails with `EADDRINUSE`, whatever its size. A model whose NPU weights pack into one buffer that large, such as Gemma 4 E2B fp16 at 3.28 GiB, cannot load |
| [`rocket-npu-dvfs.dts`](rocket-npu-dvfs.dts) | The OPP table (200 MHz to 1 GHz, nine OPPs, voltage coupled) and NPU passive cooling, as an Armbian user overlay. Armbian 7.3.8's own devicetree carries the same values, so there the overlay restates them; the board still loads it | The driver registers no devfreq and the NPU stays at 200 MHz |
| [`70-rocket-npu-devfreq.rules`](70-rocket-npu-devfreq.rules) | udev rule: the `performance` governor at boot | The driver's default `simple_ondemand` samples every 50 ms, too slowly for 10-50 ms inferences |
| [`npu-freq`](npu-freq) | Root helper: pin or release the OPP, set the governor, read the CRU witness, `bench-setup` | The udev rule calls it; nothing else needs it |
| [`opp-sweep.sh`](opp-sweep.sh), [`thermal-soak.sh`](thermal-soak.sh) | The measurement scripts behind the tables below | -- |

### Where each patch comes from

Source: `[PATCH v2 00/11] accel/rocket: DVFS for the RK3588 NPU`,
Igor Paunovic, 2026-09-22, Message-ID
`<20260922080114.44662-1-royalnet026@gmail.com>`
([LWN](https://lwn.net/Articles/1096057/)). It is the latest version on
linux-rockchip as of 2026-11-30. It is written against drm-misc-next `8ef59ee79407`
and applies there cleanly. lore.kernel.org and patchwork.freedesktop.org
sit behind an anti-bot wall. The messages came from the list's monthly mbox,
`lists.infradead.org/pipermail/linux-rockchip/2026-September.txt.gz`, and
the base files came from `raw.githubusercontent.com/torvalds/linux/8ef59ee7…`.

| File | Upstream patch | Notes |
|---|---|---|
| — | v2 01/11 search every core slot when a core is removed | already in Armbian 7.3.6 |
| `0001-…number-the-cores…` | v2 02/11 | conflict with RK3576 `soc` match data: kept both |
| `0002-…keep-core-slots-stable…` | v2 04/11 | 3-way merge, clean |
| — | v2 03/11 search every core slot when looking up a scheduler | already in Armbian 7.3.6 |
| — | v2 05/11 request the core clocks by name | equivalent already in Armbian (RK3576 series 01, with CBUF clocks) |
| — | v2 06/11 dt-bindings | not needed for a module build |
| `rocket-npu-dvfs.dts` | v2 07/11 + 11/11 | the OPP table and NPU passive cooling, as an Armbian user overlay |
| `0003-…restore-the-NPU-clock-boot-rate…` | v2 08/11 | clean |
| `0004-…add-devfreq-support` | v2 09/11 | `record_idle` moved under `job_lock` inside Armbian's `rocket_job_next_locked` IRQ path |
| `0005-…register-a-devfreq-cooling-device` | v2 10/11 | clean |
| `0006-…PPU-status-checks…` | this project's PPU change (the old `0001`) | unchanged |
| `0007-…reset-the-NPU-before-detaching…` | Greg Tomko's `088` | hand-merged: the reset path now also calls `rocket_devfreq_record_idle` |
| `0008-…Fix-BO-creation-failing…` | this project, written against drm-misc-next `28f286b0df` | applied unchanged to 7.3.6; rebased for 7.3.8, where the mapping call names `vm->domain` |

**`0006`, PPU completion.** Two hunks, five lines: `rocket_job_hw_submit`
unmasks and clears `PPU_0`/`PPU_1` alongside `DPU_0`/`DPU_1`, and
`rocket_job_irq_handler` accepts those bits in its raw-status check instead
of returning `IRQ_NONE`. It is unconditional -- every job arms both blocks --
which is what this stack needs, because a standalone PPU-flying pooling job
(`PPU_RDMA -> PPU`, bypassing CNA/CORE/DPU entirely; see `iree-rocket-hal`'s
`build_pooling_regcmd`) raises only the PPU's own completion interrupt. It
was written against `drm-misc-next` and rebased onto Armbian, whose RK3576
series puts a `task_con_16bit` branch right after the submit hunk.

**Do not substitute `093`.** [`gregordinary/patches`](https://github.com/gregordinary/patches)
also carries `093-rocket-drv-ppu-completion.patch`. That is the
**flag-gated** variant: it retires a job on the PPU only when userspace sets
`DRM_ROCKET_JOB_PPU_DONE`, and this stack never sets that flag. Taking `093`
in place of `0006` leaves pooling exactly as broken as stock.

**`0007`, reset before detach.** Moves `iommu_detach_group` to *after*
`rocket_core_reset` and under `job_lock`, so a wedged core is reset before its
IOMMU is touched, and the detach that follows forces a clean re-attach of the
page-table base the reset wiped. The userspace half of the same defect -- a
dense feature DMA reading past the end of its input -- is already fixed in
`rocket-core` (`ConvPlan::dense_input_read_bytes`); this is the kernel half
that keeps a timeout from corrupting memory.

**`0008`, buffers of 2 GiB and over.** `rocket_ioctl_create_bo` stores
`iommu_map_sgtable`'s `ssize_t` byte count in an `int`. From 2 GiB up the
mapping succeeds, but the count goes negative and the ioctl returns
`-ENOMEM` (`failed to map buffer: size=-2147483648`). The error path then
removes the `drm_mm` node but leaves the IOMMU mapping in place. The next
`CREATE_BO` on that file is given the same IOVA and fails with
`-EADDRINUSE` (`size=-98`). The fix keeps the count in an `ssize_t`. The
bug is present in Linux 7.1, Armbian 7.3.6 and 7.3.8, and drm-misc-next
as of 2026-12-01, and dates from the commit that added the driver, `658ebeac3351`.

The per-file NPU address space is still 4 GiB, because `rockchip-iommu` sets
`aperture_end = DMA_BIT_MASK(32)`. A 2026-12-02 probe on the board called
only `CREATE_BO`:

| Buffers (MiB) on one fd | Stock or `0001`-`0007` | With `0008` |
|---|---|---|
| 2047 | ok | ok |
| 2048 | `ENOMEM` | ok |
| 3358 | `ENOMEM` | ok |
| 2048, then 100 | `ENOMEM`, then `EADDRINUSE` | ok, ok (the second at IOVA `0x80000000`) |
| 4095 | -- | ok |
| 1900, 1900, 200 | ok | ok |
| 1900, 1900, 300 | ok, ok, `ENOSPC` | ok, ok, `ENOSPC` |

Without `0008`, a model can still load by keeping every buffer under 2 GiB:
compile with `--iree-flag=--iree-stream-resource-max-allocation-size=1073741824`.

## Applying and building

Against a stock Armbian `7.3.8-edge-rockchip64` kernel source tree, apply
`0006`-`0008` with plain `git apply` from the kernel root, or `git apply -p4`
inside `drivers/accel/rocket/`. On 7.3.6, use `0*.patch` instead, all
eight, with `0008` from tag `v0.1.0-rc5`:

```sh
for p in /path/to/kernel-patches/7.3/000[678]-*.patch; do
  git apply --check "$p" && git apply "$p" || { echo "FAILED: $p"; break; }
done
```

Building out of tree, as the board does, means copying `drivers/accel/rocket/`
from a source tree **of the running kernel's version** into a directory of its
own, applying the patches there with `git apply -p4`, and building against
that kernel's headers from Armbian's `linux-headers-edge-rockchip64` package:

```sh
make -C /lib/modules/$(uname -r)/build M=$PWD W=1 modules
```

The build is clean with `W=1`. The module has 61 FUNC symbols and no module
parameters. For 7.3.8 the board passes `CONFIG_DRM_ACCEL_ROCKET=m` on the
`make` line as well. Armbian's `7.3.6-edge-rockchip64` config already has
`PM_DEVFREQ=y`, `DEVFREQ_GOV_SIMPLE_ONDEMAND=y`, `DEVFREQ_THERMAL=y` and
`PM_OPP=y`. The `userspace` and `performance` governors are modules (`=m`).

## The devicetree overlay

Without an `operating-points-v2` table the driver registers no devfreq and
the NPU stays at the 200 MHz boot rate.

```sh
dtc -@ -I dts -O dtb -o rocket-npu-dvfs.dtbo rocket-npu-dvfs.dts
sudo mkdir -p /boot/overlay-user && sudo cp rocket-npu-dvfs.dtbo /boot/overlay-user/
# armbianEnv.txt: user_overlays=rocket-npu-dvfs
```

`fdtoverlay` onto `rk3588-orangepi-5-max.dtb` was checked: the table is on all three cores,
`#cooling-cells` is on `rknn_core_0` and `map0` points at it. On this board,
`npu-supply` and `sram-supply` are the same regulator (`vdd_npu_s0`).

## Installing

If the board ran the old three-patch module, first remove `rocket_npu_clk_hz`
from `/etc/modprobe.d/` (the board had it in `rocket-clk.conf`); this module
has no such parameter. Then:

```sh
sudo install -m 644 rocket.ko /lib/modules/$(uname -r)/updates/rocket.ko
sudo depmod -a
sudo install -m 0755 npu-freq /usr/local/sbin/npu-freq
sudo install -m 0644 70-rocket-npu-devfreq.rules /etc/udev/rules.d/
sudo udevadm control --reload
sudo reboot
```

`updates/` only wins over `kernel/drivers/` after `depmod -a`, so a `.ko`
dropped there without it is inert. The initramfs does not carry `rocket.ko`,
so nothing needs regenerating.

**Reboot rather than `modprobe -r rocket`.** Unloading `rocket` also unloads
`drm_shmem_helper`, and on a kernel already tainted by NPU-timeout IOMMU
warnings -- exactly the state a stock module leaves behind -- reloading that
helper has failed BTF validation (`BTF: -22`), after which `rocket` would not
load at all. A reboot is the reliable reload.

### The governor: `performance`, set at boot

The driver registers the device with `simple_ondemand`, and there is no module
parameter to change that. [`70-rocket-npu-devfreq.rules`](70-rocket-npu-devfreq.rules)
switches the device to `performance` on every `add` uevent: at boot, and again
whenever `rocket.ko` is reloaded. It does this through `npu-freq governor performance`. That
command waits until the device's governor reads back before writing, because the
uevent fires before `devfreq_add_device()` has started the default governor.
The kernel loads `governor_performance` (`=m`) on its own.

`performance` holds max_freq, which is 1 GHz requested and about 850 MHz delivered,
and keeps all three cores runtime-active, so they are never power-gated. To
switch back for a session, run `sudo npu-freq governor simple_ondemand`. To
switch back for good, delete the rule. `simple_ondemand` samples every 50 ms;
our inferences are 10-50 ms bursts, so pin with `sudo npu-freq <hz>` for
benchmarks if you use it.

Verified on the board on 2026-12-01 by a reboot. Without any manual step since
boot, the governor read `performance` and `governor_performance` was
auto-loaded. Devfreq logged one transition (200 MHz to 1 GHz), and the CRU
showed clk_npu on the PVTPLL.

## Checking the module

```sh
sudo npu-freq        # devfreq state (governor, cur/min/max_freq) and the CRU selector
cat /sys/class/devfreq/fdab0000.npu/available_frequencies   # nine OPPs
```

Expect the governor `performance` and the CRU selector on the PVTPLL.
**Trust the CRU, not `cur_freq`:** a rate the firmware refuses is silent, and
`clk_set_rate` still reports success (see *Untested here*).

### The module on the board

**Status (2026-12-18): Armbian `7.3.8-edge-rockchip64` with `0006`-`0008`
installed (`updates/rocket.ko` sha256 `637701a4…`, overlay still loaded via
`user_overlays=rocket-npu-dvfs`).** The build is Armbian's 7.3.8 driver tree
plus `0006`-`0008`. Compared with the stock module, only three functions
change size (`rocket_ioctl_create_bo`, `rocket_job_cleanup`, `rocket_reset`),
and the interrupt mask is `0xf00` instead of `0x300`. The 2026-12-18
nightly's runtime tests pass on it: the HAL CTS and every hardware test.
The exceptions are the 7x7 int8 depthwise accumulator probe, a known
hardware fault that wedges the NPU until a reboot, and seven compiler unit
tests that look for a file at its path on the CI runner.

From 2026-12-02 to 2026-12-18 the board ran 7.3.6 with `0001`-`0008`
(sha256 `70ea31b4…`). From 2026-11-30 to 2026-12-02 it ran `0001`-`0007`
(sha256 `e4b8f4d0…`). Every measurement below is on that build.

- devfreq comes up as `fdab0000.npu` with all nine OPPs, and the cooling device
  is `devfreq-fdab0000.npu`, bound to `npu-thermal`.
- MobileNetV2 and ResNet50 fp16 on the NPU are bit-identical to the 11-25
  outputs from the old 600 MHz module.
- The governor can boost to 1 GHz without hanging the board.

A rebuild's sha256 never matches the installed module's, even when the code
is the same: the build directory's path is baked into the debug info, and
the build-id is a hash over all of it. Compare code, not files: `readelf -sW`
FUNC sizes, or every non-`.debug*` section with
`objcopy -O binary --only-section=<s>`.

## Measurements

### OPPs, 2026-11-30

Setup: CPUs on `performance`, NPU IRQs on cpu6, `--task_topology_cpu_ids=4,5,6,7`,
fp16.

**Every OPP is honoured.** With a 200 MHz reset before each step, every
rate from 300 to 1000 MHz moved `CLKSEL_CON74` to the PVTPLL. Timing fell
monotonically, and every output was byte-identical to the 11-25 reference.

Loop method (`--benchmark_min_time=3s`, `survey-2026-11-25-iree-3.14` vmfbs;
[`opp-sweep.sh`](opp-sweep.sh), `VIA200=1` resets to 200 MHz before each step):

| MHz | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| ResNet50 ms | 104 | 75.2 | 66.5 | 59.6 | 55.8 | 53.8 | 51.6 | 50.8 | 50.3 |
| MobileNetV2 ms | 22.1 | 15.5 | 13.2 | 11.6 | 10.4 | 10.1 | 9.48 | 9.22 | 8.97 |

Above 600 MHz the returns diminish: host time dominates.

Survey method (`model_survey.py`: `--benchmark_min_time=1x`, warm-up
dropped, median of 21) on the `survey-2026-11-27-main` vmfbs, against that
survey's old-module (0001+081+088, 600 MHz) numbers:

| | old module 600 | DVFS pinned 600 | DVFS 1 GHz |
|---|---|---|---|
| ResNet50 | 52.1 | 54.6 / 54.7 | 49.1 / 49.8 / 49.4 / 49.6 |
| MobileNetV2 | 8.8 | 11.0 / 9.9 | 9.2 / 9.3 / 9.0 / 8.6 |

**Open: at the same 600 MHz this module is ~5% (R50) to ~10-20% (MNv2)
slower than the old one.** At 1 GHz it is ~5% faster on R50 and level on
MNv2. There are two suspects. (a) Voltage: the old module never touched
`vdd_npu_s0`, while the OPP table runs 600 MHz at 700 mV, and the PVTPLL is
a ring oscillator. (b) A fixed cost per job. The job path's only additions
are spinlock-guarded busy/idle stamps. To tell them apart, test an overlay
that runs every OPP at 850 mV; failing that, run old against new module.

### Gates, 2026-12-01

**HAL hardware gate: pass.** `cargo nextest run -p iree-rocket-hal --release
--run-ignored all` was built natively on the board from 512fe2f. It ran
532/532 twice:
- pinned at 1 GHz: 746 s, 1 devfreq transition;
- under `simple_ondemand`: 471 s, 212 transitions. Boyd switched to
  `performance` 6 min into this pass.

The only kernel errors were the `NPU job timed out`s that
`c8_precision_transition_hw` provokes on purpose (11 and 8; the 3.14 gate
logged 8). No `rk_iommu` stall messages were logged during the gate. The 33
from this boot all came at 97 s, before the gate started. The previous boot
logged 1093 in one ~10-minute burst, with no job timeout or page fault beside
them. Its cause is unknown.

**Survey: same outputs, same speed or better.** The ten `survey-2026-11-27-main` NPU
vmfbs were re-run unchanged, with the same runtime binaries, at 1 GHz
(`performance`). All ten outputs are **byte-identical** to the 11-27 old-module
outputs, in each of three runs, all at 1 GHz. Timing used the
survey method (`--benchmark_min_time=1x`, 6 reps, first dropped, median), against
the old module at 600 MHz:

| model | old 600, 4c | DVFS 1 GHz, 4c | old 600, 8c | DVFS 1 GHz, 8c |
|---|---|---|---|---|
| mobilenet_v2 | 8.84 | 9.47 | 8.99 | 9.04 |
| resnet50 | 52.1 | 49.5 | 52.5 | 50.2 |
| resnext50_32x4d | 58.6 | 56.1 | 56.7 | 54.7 |
| convnext_tiny | 85.2 | 85.4 | 85.7 | 85.0 |
| wide_resnet50_2 | 85.3 | 80.5 | 84.3 | 79.2 |
| blip | 786 | 763 | 700 | 700 |
| vit_l_16 | 639 | 623 | 651 | 636 |
| vit_b_16 | 188 | 182-226* | 174 | 193-210* |
| bert_base | 100 | 96-165* | 98.5 | 101-134* |
| bert_base_384 | 402 | 382-461* | 437 | 448-475* |

\* Contended. Another session's CPU-heavy eval (~180% CPU) and NPU benchmarks
shared the board, and the CPU-heavy f32/ViT models swing with it. These are
not module regressions; re-time them on an idle board. A first pass that overlapped
another session's NPU benchmarks ran 10-65% slow everywhere and was discarded.
The 0.1.0 release survey ([`agent-docs/release-survey-0.1.0.md`](../../agent-docs/release-survey-0.1.0.md))
re-timed everything on an idle board with this module.

### Thermal soak, 2026-12-01: pass

Setup: the boot default (`performance`, 1 GHz requested), CPUs on
`performance`, NPU IRQs on cpu6, and an idle board. The load was
wide_resnet50_2 fp16 on the NPU, `--task_topology_cpu_ids=4,5,6,7`, run as
`iree-benchmark-module --benchmark_min_time=60s` back to back for 30 minutes:
20 chunks of about 93 s each, including module load. Every zone and cooling device was sampled every
5 s. The script is [`thermal-soak.sh`](thermal-soak.sh).

- **NPU temperature** went from 44.4 °C idle to a plateau of **51.8 °C** within about 8 minutes, and
  stayed there. The warmest zone was 53.6 °C, on the A76 cores. The passive trip is
  85 °C.
- **No throttling.** The NPU devfreq cooling device stayed at state 0, the CPU, GPU and
  fan cooling devices stayed at 0, and devfreq logged no transitions during the soak.
  The CRU showed the PVTPLL in every chunk.
- **Latency was flat** at 79.3-80.7 ms per inference, against 80.5 ms in the survey.
- **No errors.** The output after the soak was byte-identical to the 11-27 reference,
  with 0 job timeouts and 0 `rk_iommu` stalls.

The board's own cooling holds 1 GHz indefinitely at this ambient
temperature, so the devfreq cooling map is a safety net and never engages. The
soak did not cover a hot enclosure or a CPU-heavy load running beside it
(long `--no-offload` CPU runs on this board reach 80-82 °C).

## Untested here

- **The BL31 differs from the author's.** The author ran upstream TF-A v2.12 with
  `d2d6928641ba`, while this board boots Armbian's u-boot with Rockchip's BL31.
  `081` proved that this BL31 takes 600 MHz on the SCMI clock. Above that,
  the OPP sweep shows the CRU on the PVTPLL and timing falling at every
  step, but the delivered rate is not read back. A refused rate is
  **silent**: `clk_set_rate` reports success. Check the CRU, not
  `cur_freq`. 900 MHz hard-locked this board once, when the voltage was not
  coupled to the frequency. The OPP table now couples them.
- Only Armbian 7.3.6 and 7.3.8 were checked; 7.3.7 was never on the board.
  The old three-patch set also applied to 7.3.5; this set has not been
  tried there.
- On 7.3.8, the board has not booted without the overlay. Armbian's
  devicetree has the same OPP table and cooling map, so the overlay should
  be redundant there, but that is not verified.
- `simple_ondemand` has not been measured under the survey method.

## When Armbian bumps the kernel

Each new Armbian kernel package installs a fresh `/lib/modules/<version>/`
with **no `updates/`**, so the board silently boots the stock module again.
The symptom is unmistakable: pooling dispatches take ~500 ms and the HAL
refuses them at its hung-job floor, so MobileNetV2 fails while a model
without NPU pooling (ViT-B/16) still runs. That is how 7.3.6 was found on
2026-11-27. 7.3.8 was found on 2026-12-18 by repeated `NPU job timed out`
messages, about every 13 s, during the nightly's hardware tests. Two checks
confirm a stock module: `modinfo -n rocket` names `kernel/drivers/`, and
`objdump -d` of the module masks the interrupt status with `#0x300`; with
`0006` it is `#0xf00`.

1. **Diff the stable tags for the driver.** Fetch each file under
   `drivers/accel/rocket/` at both tags from
   `https://raw.githubusercontent.com/gregkh/linux/<tag>/drivers/accel/rocket/<file>`
   and diff them. git.kernel.org's anti-bot wall blocks scripted fetches, so
   use the GitHub mirror. Check Armbian's
   `patch/kernel/archive/rockchip64-<series>/rk3576-npu-*.patch` too: Armbian's
   module is upstream *plus* that series, not pristine upstream.
2. **Build an unpatched base** -- the previous unpatched driver tree plus
   that stable delta -- against the new kernel's headers.
3. **Confirm the base is stock.** The unpatched rebuild must match the
   `rocket.ko` Armbian ships for the new kernel, function for function:
   `readelf -sW` on both, compare every `FUNC` symbol's size. For 7.3.6 all
   48 matched; for 7.3.8 all 61 did. A mismatch means the base is wrong; do
   not patch on top of it.
4. **Apply the patches the kernel lacks** with the loop above. Check first
   whether the new kernel already carries any of them. `git apply -R
   --check` succeeds on a patch that is already in. A patch whose context
   moved fails that check anyway, so then look for its added lines in the
   tree. If a patch stops applying, rebase it and add a bracketed note
   recording the new kernel. A stable bump within 7.3 updates the files
   here in place; a new series
   (7.4) gets its own directory, as [`../README.md`](../README.md) describes.
5. **Build the patched module.** When checking it against an earlier build,
   compare sections or FUNC sizes, not sha256 (see above).
6. **Install to `updates/`, `depmod -a`, reboot** -- as above, never
   `modprobe -r`. The overlay and the udev rule survive a kernel bump.
7. **Check it took**, above, then run a pooling model end to end on the NPU.

What changed from 7.3.5 to 7.3.6, as a worked example: upstream stable made
exactly two changes to `drivers/accel/rocket`, and Armbian's RK3576 series
did not change. `rocket_gem.c` adds `#include <drm/drm_timeout.h>`, because
`drm_timeout_abs_to_jiffies` moved out of `drm_utils.h` (which is why a
7.3.5 driver directory no longer compiles against 7.3.6 headers), and
`rocket_job.c` drops `drm_sched_fini(&core->sched);` from
`rocket_job_init`'s `err_sched` error path.

What changed from 7.3.6 to 7.3.8, the second worked example:

- **Upstream stable** made two changes. First, it moved the per-file IOMMU
  domain, the `drm_mm` and its lock into a refcounted `struct rocket_vm`.
  `rocket_iommu_domain_get/put` became `rocket_vm_get/put`, and a BO and a
  job each hold a `vm` reference. This is why `0008` needed a rebase.
  Second, it took `0001`'s core numbering by devicetree position
  (`rocket_core_hw_index`), with shorter comments.
- **Armbian** added Igor Paunovic's DVFS v2 series as
  `rk3588-npu-dvfs-v2.patch`: `0002`-`0005`, the dt-binding, and the OPP
  table and NPU cooling in `rk3588-opp.dtsi` and `rk3588-base.dtsi`. Its
  `rocket_devfreq.c` and `rocket_devfreq.h` are byte-identical to ours.
  `0003`-`0005` reverse-apply cleanly to Armbian's tree. `0001` and `0002`
  do not, because the `rocket_vm` rename moved their context. Their code is
  present, with upstream's shorter comments in `0001`'s case.
- **The RK3576 series** (`rk3576-npu-v14.patch`) did not change.

The tree was Armbian `build` at `9e77f02396`, whose package was built on
2026-12-12. Armbian's main branch has since queued `rocket-rk356x-03`,
`-04`, `-10` and `-11`: reset before IOMMU detach (the same fix as `0007`),
keeping the domain attached across jobs, returning a failed submit's error,
and changing the NPU rate only between jobs. At the next bump, expect
`0007` to be redundant or to conflict.

## Provenance, licence and upstream status

The patches are **GPL-2.0**, as derivative works of Linux, and this
repository's own Apache-2.0-with-LLVM-exception licence does not cover this
directory. The overlay carries its own SPDX header, `GPL-2.0+ OR MIT`.

Authorship as the files themselves declare it, which `git mailinfo` will
confirm:

| File | Author | Where it comes from |
|---|---|---|
| `0001`-`0005`, `rocket-npu-dvfs.dts` | **Igor Paunovic** | The v2 DVFS series on linux-rockchip (above), rebased onto Armbian 7.3.6 |
| `0006` | this project's author | Patch 1 of a local series on top of `drm-misc-next`, rebased onto Armbian |
| `0007` | **Greg Tomko** | [`gregordinary/patches`](https://github.com/gregordinary/patches), `rocket/088-rocket-drv-reset-before-iommu-detach.patch` (2026-07-31), rebased onto Armbian and hand-merged with the DVFS series |
| `0008` | this project's author | Written against `drm-misc-next` `28f286b0df`; applied to Armbian 7.3.6 unchanged, rebased onto 7.3.8 |

Each rebased file carries its author's original `From:`, `Date:`,
`Subject:`, commit message and `Signed-off-by:`, with the rebase recorded as
a bracketed note above the diff, so `git am` credits the right author.

**Only `0001` is upstream**, in 7.3.8 stable. The rest of the DVFS series
is posted to linux-rockchip (v2, 2026-09-22) and not merged, though Armbian
carries it from 7.3.8; `0006` exists only on local branches of a
`drm-misc-next` checkout;
`0007` is out of tree; `0008` is not yet posted. Getting the PPU change upstream, and the DVFS series
merged, is the most useful thing anyone working on this driver could do for
this project.
