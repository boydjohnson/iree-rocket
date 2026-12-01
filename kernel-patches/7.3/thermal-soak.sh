#!/bin/bash
# Thermal soak at the boot default (performance, 1 GHz): wide_resnet50_2 fp16 on the NPU
# in 60 s chunks for $MIN minutes, a 5 s sampler of every zone and cooling device,
# then a 5-minute cool-down. Aborts the load if any zone passes $ABORT mC.
set -u
MIN=${MIN:-30}; ABORT=${ABORT:-95000}
G=~/thermal-soak-$(date +%Y%m%d-%H%M); mkdir -p $G
S=~/survey-2026-11-27-main/wide_resnet50_2; D=/sys/class/devfreq/fdab0000.npu
T=/sys/class/thermal
sudo -n /usr/local/sbin/npu-freq bench-setup > $G/bench-setup.txt
{ echo "start $(date +%T) gov=$(cat $D/governor) cur=$(cat $D/cur_freq) min=$(cat $D/min_freq) max=$(cat $D/max_freq) $(sudo -n /usr/local/sbin/npu-freq cru)";
  echo "jobto=$(journalctl -k -b --no-pager | grep -c 'job timed out') iommu=$(journalctl -k -b --no-pager | grep -c 'rk_iommu.*timed out') $(grep 'Total transition' $D/trans_stat)"; } > $G/head
echo "t,pkg,big0,big2,little,center,gpu,npu,cd_cpu0,cd_cpu4,cd_cpu6,cd_gpu,cd_fan,cd_npu,npu_cur_freq,npu_trans,phase" > $G/samples.csv
phase=load; echo $phase > $G/phase
sampler() {
  local t0=$(date +%s)
  while [ ! -f $G/stop-sampler ]; do
    local row="$(( $(date +%s) - t0 ))"
    for z in 0 1 2 3 4 5 6; do row="$row,$(cat $T/thermal_zone$z/temp)"; done
    for c in 0 1 2 3 4 5; do row="$row,$(cat $T/cooling_device$c/cur_state)"; done
    row="$row,$(cat $D/cur_freq),$(grep 'Total transition' $D/trans_stat | awk '{print $NF}'),$(cat $G/phase)"
    echo "$row" >> $G/samples.csv
    for z in 0 1 2 3 4 5 6; do
      if [ "$(cat $T/thermal_zone$z/temp)" -gt $ABORT ]; then touch $G/abort; pkill -f -- "--module=wide_resnet50_2.fp16.npu.vmfb"; fi
    done
    sleep 5
  done
}
sampler & sp=$!
sleep 30   # idle baseline
cd $S
end=$(( $(date +%s) + MIN * 60 )); n=0
while [ $(date +%s) -lt $end ] && [ ! -f $G/abort ]; do
  n=$((n+1))
  ./iree-benchmark-module --module=wide_resnet50_2.fp16.npu.vmfb --function=main_graph --device=rocket --device=local-task \
    --task_topology_cpu_ids=4,5,6,7 --input=1x3x224x224xf16=@wide_resnet50_2.fp16.input.bin \
    --benchmark_min_time=60s --benchmark_repetitions=1 > $G/chunk.$n.txt 2>&1
  echo "chunk $n rc=$? $(date +%T) $(awk '/^BM_/{print $2, $3; exit}' $G/chunk.$n.txt) npu=$(cat $T/thermal_zone6/temp) cd_npu=$(cat $T/cooling_device5/cur_state) $(sudo -n /usr/local/sbin/npu-freq cru | awk '{print $NF}')" >> $G/head
done
./iree-run-module --module=wide_resnet50_2.fp16.npu.vmfb --function=main_graph --device=rocket --device=local-task \
  --input=1x3x224x224xf16=@wide_resnet50_2.fp16.input.bin --output=@$G/after.npy > /dev/null 2>&1
cmp -s $G/after.npy wide_resnet50_2.fp16.npu.out.npy && same=identical || same=DIFFERS
echo "post-soak output=$same $(date +%T)" >> $G/head
echo cool > $G/phase; sleep 300
touch $G/stop-sampler; wait $sp
{ echo "end $(date +%T) jobto=$(journalctl -k -b --no-pager | grep -c 'job timed out') iommu=$(journalctl -k -b --no-pager | grep -c 'rk_iommu.*timed out') $(grep 'Total transition' $D/trans_stat) abort=$([ -f $G/abort ] && echo YES || echo no)"; } >> $G/head
echo $G > ~/thermal-soak-last; touch $G/done
