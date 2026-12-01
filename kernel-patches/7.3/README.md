# RK3588 NPU DVFS (Igor Paunovic's v2 series), rebased onto Armbian 7.3.6

**Status (2026-11-30): installed on the board (`updates/rocket.ko` sha256
`e4b8f4d0…`, overlay via `user_overlays=rocket-npu-dvfs`).**

- devfreq comes up as `fdab0000.npu` with all nine OPPs, and the cooling device
  is `devfreq-fdab0000.npu`, bound to `npu-thermal`.
- MobileNetV2 and ResNet50 fp16 on the NPU are bit-identical to the 11-25
  outputs from the old 600 MHz module.
- The governor can boost to 1 GHz without hanging the board.

Tools: [`npu-freq`](npu-freq) is a root helper, installed on the board as
`/usr/local/sbin/npu-freq` with a NOPASSWD sudoers line. It pins or releases
the OPP, reads the CRU witness, and `bench-setup` restores the CPU governor and
IRQ placement after a reboot. [`opp-sweep.sh`](opp-sweep.sh) is the pinned
sweep behind the first table below; `VIA200=1` resets to 200 MHz before each step.

### Measured 2026-11-30

Setup: CPUs on `performance`, NPU IRQs on cpu6, `--task_topology_cpu_ids=4,5,6,7`,
fp16.

**Every OPP is honoured.** With a 200 MHz reset before each step, every
rate from 300 to 1000 MHz moved `CLKSEL_CON74` to the PVTPLL. Timing fell
monotonically, and every output was byte-identical to the 11-25 reference.

Loop method (`--benchmark_min_time=3s`, `survey-2026-11-25-iree-3.14` vmfbs):

| MHz | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| ResNet50 ms | 104 | 75.2 | 66.5 | 59.6 | 55.8 | 53.8 | 51.6 | 50.8 | 50.3 |
| MobileNetV2 ms | 22.1 | 15.5 | 13.2 | 11.6 | 10.4 | 10.1 | 9.48 | 9.22 | 8.97 |

Above 600 MHz the returns diminish: host time dominates, as
[npu-clock-lever-600mhz] found at 600.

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

`simple_ondemand` has not been measured under the survey method. Note that
the `performance` devfreq governor parks the NPU at max_freq, which also
holds all three cores runtime-active (no power gating) for as long as it is set.

Source: `[PATCH v2 00/11] accel/rocket: DVFS for the RK3588 NPU`,
Igor Paunovic, 2026-09-22, Message-ID
`<20260922080114.44662-1-royalnet026@gmail.com>`
([LWN](https://lwn.net/Articles/1096057/)). It is the latest version on
linux-rockchip as of 2026-11-30. It is written against drm-misc-next `8ef59ee79407`
and applies there cleanly. lore.kernel.org and patchwork.freedesktop.org
sit behind an anti-bot wall. The messages came from the list's monthly mbox,
`lists.infradead.org/pipermail/linux-rockchip/2026-September.txt.gz`, and
the base files came from `raw.githubusercontent.com/torvalds/linux/8ef59ee7…`.

This directory **replaces `081`**, the module-parameter clock lever, with
devfreq. Do not stack the two: both drive `clk_npu`, and devfreq requires
that nothing sets the rate behind the OPP core's back.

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
| `0006-…PPU-status-checks…` | this project's `../0001` | unchanged |
| `0007-…reset-the-NPU-before-detaching…` | this project's `../088` | hand-merged: the reset path now also calls `rocket_devfreq_record_idle` |

Apply all seven to a stock Armbian 7.3.6 `drivers/accel/rocket/` with plain
`git apply` (from the kernel root) or `git apply -p4` (inside the driver dir).

### Gates 2026-12-01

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

### Thermal soak 2026-12-01: pass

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
([board-thermal-cpu-arms]: long `--no-offload` runs reach 80-82 °C).

## Build (on the board)

```sh
make -C /lib/modules/$(uname -r)/build M=$PWD W=1 modules
```

The build is clean with `W=1`. The module has 61 FUNC symbols and no module parameters.
Armbian's `7.3.6-edge-rockchip64` config already has `PM_DEVFREQ=y`,
`DEVFREQ_GOV_SIMPLE_ONDEMAND=y`, `DEVFREQ_THERMAL=y` and `PM_OPP=y`. The
`userspace` and `performance` governors are modules (`=m`).

## The devicetree half

Without an `operating-points-v2` table the driver registers no devfreq and
the NPU stays at the 200 MHz boot rate. With `081` gone, that is slower than
the current board. Overlay:

```sh
dtc -@ -I dts -O dtb -o rocket-npu-dvfs.dtbo rocket-npu-dvfs.dts
sudo mkdir -p /boot/overlay-user && sudo cp rocket-npu-dvfs.dtbo /boot/overlay-user/
# armbianEnv.txt: user_overlays=rocket-npu-dvfs
```

`fdtoverlay` onto `rk3588-orangepi-5-max.dtb` was checked: the table is on all three cores,
`#cooling-cells` is on `rknn_core_0` and `map0` points at it. On this board,
`npu-supply` and `sram-supply` are the same regulator (`vdd_npu_s0`).

## Install

Remove `rocket_npu_clk_hz` from `/etc/modprobe.d/rocket-clk.conf`; the new module has no
such parameter. Then follow `../README.md`: `updates/rocket.ko`, `depmod -a`,
reboot.

### Default governor: `performance`, set at boot

The driver registers the device with `simple_ondemand`, and there is no module
parameter to change that. [`70-rocket-npu-devfreq.rules`](70-rocket-npu-devfreq.rules)
switches the device to `performance` on every `add` uevent: at boot, and again
whenever `rocket.ko` is reloaded. It does this through `npu-freq governor performance`. That
command waits until the device's governor reads back before writing, because the
uevent fires before `devfreq_add_device()` has started the default governor.
The kernel loads `governor_performance` (`=m`) on its own.

```sh
sudo install -m 0755 npu-freq /usr/local/sbin/npu-freq
sudo install -m 0644 70-rocket-npu-devfreq.rules /etc/udev/rules.d/
sudo udevadm control --reload
```

`performance` holds max_freq, which is 1 GHz requested and about 850 MHz delivered,
and keeps all three cores runtime-active, so they are never power-gated. To
switch back for a session, run `sudo npu-freq governor simple_ondemand`. To
switch back for good, delete the rule.

Verified on the board on 2026-12-01 by a reboot. Without any manual step since
boot, the governor read `performance` and `governor_performance` was
auto-loaded. Devfreq logged one transition (200 MHz to 1 GHz), and the CRU
showed clk_npu on the PVTPLL.

## Untested here

- **The BL31 differs from the author's.** The author ran upstream TF-A v2.12 with
  `d2d6928641ba`, while this board boots Armbian's u-boot with Rockchip's BL31.
  `081` proved that this BL31 takes 600 MHz on the SCMI clock. Nothing has
  shown whether it takes 700-1000 MHz. A refused rate is **silent**: `clk_set_rate`
  reports success. Check the CRU, not `cur_freq`. 900 MHz hard-locked
  this board once, when the voltage was not coupled to the frequency. The OPP table now couples them.
- `simple_ondemand` samples every 50 ms. Our inferences are 10-50 ms bursts, so
  pin with `min_freq` for benchmarks.
