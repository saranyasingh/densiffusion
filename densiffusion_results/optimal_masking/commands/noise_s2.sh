#!/bin/bash
# Runner, seed 2, noise fill: train, then grouped sampling at every step and below step 30 from the same checkpoint.
S=/tmp/claude-0/s/252973844253/scratchpad
R=$S/runs/suite
count() { ps -eo comm | grep -c "^python"; }
sleep "${1:-1}"
while [ "$(count)" -ge 4 ]; do sleep 5; done
grep -q placeholder $R/noise_s2/results.json 2>/dev/null && rm -f $R/noise_s2/results.json
if [ ! -f $R/noise_s2/results.json ]; then
  bash $S/work/suite_run.sh noise_s2 --seed 2 --unavailable-fill noise &
fi
# The checkpoint is written before the one-shot fill starts; the two grouped runs can share that time.
while [ ! -f $R/noise_s2/csdi.pt ] || [ ! -f $R/noise_s2/csdi.pt.meta.json ]; do sleep 10; done
sleep 20
for v in grouped late30; do
  name=noise_s2_$v
  if [ ! -f $R/$name/results.json ]; then
    mkdir -p $R/$name
    cp $R/noise_s2/csdi.pt $R/noise_s2/csdi.pt.meta.json $R/$name/
    extra=""; [ $v = late30 ] && extra="--sampling-group-below 30"
    bash $S/work/suite_run.sh $name --seed 2 --allow-stale-checkpoint --unavailable-fill noise --sampling-groups 3 $extra &
  fi
done
wait
echo NOISE_S2_DONE
