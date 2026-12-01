#!/bin/bash
# Pinned-OPP sweep for the DVFS rocket.ko: CRU witness, byte-exact outputs,
# ResNet50 + MobileNetV2 fp16 timing per OPP. Run on the board.
set -u
S=~/survey-2026-11-25-iree-3.14
OUT=~/rocket-ko/opp-sweep-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
FREQS=${FREQS:-"200000000 600000000 700000000 800000000 900000000 1000000000 600000000"}
log() { echo "$*" | tee -a "$OUT/log.txt"; }
temp() { cat /sys/class/thermal/thermal_zone6/temp; }

if [ "$(ps -eo comm | grep -c '^iree-')" != 0 ]; then
	log "ABORT: another iree process is running"; exit 1
fi
sudo -n /usr/local/sbin/npu-freq bench-setup >> "$OUT/log.txt"

for f in $FREQS; do
	[ "${VIA200:-0}" = 1 ] && { sudo -n /usr/local/sbin/npu-freq 200000000 > /dev/null; sleep 1; }
	sudo -n /usr/local/sbin/npu-freq "$f" > /dev/null
	sleep 1
	log "=== $f  $(sudo -n /usr/local/sbin/npu-freq cru)  npu_temp=$(temp)"
	for m in resnet50 mobilenet_v2; do
		d=$S/$m
		args=(--module=$d/$m.fp16.npu.vmfb --device=rocket --device=local-task
		      --task_topology_cpu_ids=4,5,6,7 --function=main_graph
		      --input=1x3x224x224xf16=@$d/$m.fp16.input.bin)
		npy=$OUT/$m.$f.npy
		$d/iree-run-module "${args[@]}" --output=@$npy > /dev/null 2> "$OUT/$m.$f.err"
		rc=$?
		if cmp -s "$npy" "$d/$m.fp16.npu.out.npy"; then same=identical; else same=DIFFERS; fi
		mt=3s; [ $m = mobilenet_v2 ] && mt=2s
		med=$($d/iree-benchmark-module "${args[@]}" --benchmark_repetitions=5 \
			--benchmark_min_time=$mt 2>&1 | tee "$OUT/$m.$f.bench" |
			awk '/real_time_median/{print $2, $3}')
		log "$f $m rc=$rc output=$same median=$med  post_cru=$(sudo -n /usr/local/sbin/npu-freq cru | awk '{print $NF}') npu_temp=$(temp)"
	done
done
sudo -n /usr/local/sbin/npu-freq 600000000 > /dev/null
log "done; left pinned at 600 MHz. dmesg tail:"
sudo -n dmesg 2>/dev/null | tail -5 >> "$OUT/log.txt"
echo "$OUT"
