#!/usr/bin/env python3
"""Attribute an inference's WALL time (not CPU time) to IREE CPU dispatches.

`perf report` answers "which dispatch burned the most cycles", which is CPU
time summed over workers. On a model that alternates the NPU and four CPU
workers, the question that ranks levers is wall time: how many milliseconds
of the inference was each dispatch family the thing running. This script
answers it from timestamps.

Input is `perf script` output from a profiling build (agent-docs/
qdq-bert-profile.md, "How it was measured"):

    perf record -F 20000 -e cycles:u --user-callchains -o p.data \
        ./iree-benchmark-module ...
    perf script -i p.data -F tid,time,period,event,ip,sym,dso | gzip > p.txt.gz

Method: cut the run into fixed bins (default 50 us). A bin with any sample
in a generated dispatch belongs to the dispatch family with the most cycles
in it. A bin with only runtime/driver/libc samples is "host". A bin with no
user-space sample at all is "idle": every thread was blocked, which on a
Rocket module means waiting on the NPU, or the wake-up gaps around it.
Families are the dispatch symbol with its ordinal removed
(`main_graph$async_dispatch_17_elementwise_128x3072_f32xi8xi8` ->
`elementwise_128x3072_f32xi8xi8`); `--label FAMILY=NAME` renames one.

The inference count is the most common number of bursts (gaps > 20 ms)
per dispatch ordinal, so it includes the benchmark's warm-up call and is not
fooled by a dispatch that runs once. Only the cortex-a76 event is counted:
on the RK3588 the A55 cluster carries ~1% of user cycles once workers are
pinned to cpus 4-7.
"""
import argparse
import collections
import gzip
import re

LINE = re.compile(r"^\s*(\d+)\s+([\d.]+):\s+(\d+)\s+(\S+):\s+\S+\s+(.*?)\s+\((.*)\)\s*$")
DISPATCH = re.compile(r"\$async_dispatch_(\d+)_(.*)")
# The pack dispatches data tiling adds are executables of their own,
# `_encoding_<N>_encode_<shape>`, outside the `$async_dispatch_` numbering.
ENCODING = re.compile(r"^_encoding_(\d+)_(encode_.*)")
ENCODING_ORDINAL_BASE = 1_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("script", help="perf script output, optionally .gz")
    ap.add_argument("--bin-us", type=float, default=50.0)
    ap.add_argument("--ghz", type=float, default=2.4, help="A76 clock, for CPU-ms")
    ap.add_argument("--event", default="a76", help="substring of the event to count")
    ap.add_argument("--label", action="append", default=[], metavar="FAMILY=NAME")
    args = ap.parse_args()
    rename = dict(item.split("=", 1) for item in args.label)

    opener = gzip.open if args.script.endswith(".gz") else open
    samples = []
    with opener(args.script, "rt") as f:
        for line in f:
            m = LINE.match(line)
            if not m or args.event not in m.group(4):
                continue
            _tid, t, period, _ev, sym, dso = m.groups()
            d = DISPATCH.search(sym)
            e = None if d else ENCODING.match(sym)
            if d:
                ordinal, label = int(d.group(1)), rename.get(d.group(2), d.group(2))
            elif e:
                ordinal = ENCODING_ORDINAL_BASE + int(e.group(1))
                label = rename.get(e.group(2), e.group(2))
            else:
                ordinal = -1
                label = "host:" + dso.rsplit("/", 1)[-1]
            samples.append((float(t), int(period), label, ordinal))

    disp = [s for s in samples if s[3] >= 0]
    if not disp:
        raise SystemExit("no dispatch samples: was the module built with "
                         "--iree-llvmcpu-link-embedded=false and debug symbols?")
    t0, t1 = min(s[0] for s in disp), max(s[0] for s in disp)
    # Bursts per dispatch ordinal; the most common count is the number of
    # inferences (a dispatch hoisted into an initializer runs once).
    times = collections.defaultdict(list)
    for s in disp:
        times[s[3]].append(s[0])
    bursts = collections.Counter()
    for marks in times.values():
        marks.sort()
        bursts[1 + sum(1 for a, b in zip(marks, marks[1:]) if b - a > 0.02)] += 1
    n = bursts.most_common(1)[0][0]
    window = t1 - t0
    print(f"window {window * 1e3:.1f} ms, inferences {n}, "
          f"{window * 1e3 / n:.2f} ms per inference")

    width = args.bin_us * 1e-6
    cycles = collections.Counter()
    bins = collections.defaultdict(collections.Counter)
    for t, period, label, _ in samples:
        if t0 <= t <= t1:
            cycles[label] += period
            bins[int((t - t0) / width)][label] += period
    wall = collections.Counter()
    for i in range(int(window / width) + 1):
        c = bins.get(i)
        if not c:
            wall["idle (no user cycles)"] += 1
            continue
        work = {k: v for k, v in c.items() if not k.startswith("host:")}
        wall[max(work, key=work.get) if work else "host (driver+runtime)"] += 1

    total = sum(cycles.values())
    cpu_ms = lambda c: c / (args.ghz * 1e9) * 1e3 / n
    print(f"{'family':52s} {'cyc %':>6s} {'CPU-ms':>7s} {'wall-ms':>8s}  (per inference)")
    for k in sorted(set(cycles) | set(wall), key=lambda k: (-wall[k], -cycles[k])):
        print(f"{k:52s} {100 * cycles[k] / total:6.2f} {cpu_ms(cycles[k]):7.2f} "
              f"{wall[k] * width * 1e3 / n:8.2f}")
    print(f"{'total':52s} {100.0:6.2f} {cpu_ms(total):7.2f} {window * 1e3 / n:8.2f}")


if __name__ == "__main__":
    main()
