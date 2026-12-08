#!/bin/bash
# Noise-fill checkpoint of seed 1 with grouped sampling, then the noise-fill pair of seed 2.
S=/tmp/claude-0/s/252973844253/scratchpad
R=$S/runs/suite
if [ -f $R/noise_s1/csdi.pt ] && [ ! -f $R/noise_s1_grouped/results.json ]; then
  mkdir -p $R/noise_s1_grouped
  cp $R/noise_s1/csdi.pt $R/noise_s1/csdi.pt.meta.json $R/noise_s1_grouped/
  bash $S/work/suite_run.sh noise_s1_grouped --seed 1 --allow-stale-checkpoint --unavailable-fill noise --sampling-groups 3
fi
grep -q placeholder $R/noise_s2/results.json 2>/dev/null && rm -f $R/noise_s2/results.json
[ -f $R/noise_s2/results.json ] || bash $S/work/suite_run.sh noise_s2 --seed 2 --unavailable-fill noise
if [ -f $R/noise_s2/csdi.pt ] && [ ! -f $R/noise_s2_grouped/results.json ]; then
  mkdir -p $R/noise_s2_grouped
  cp $R/noise_s2/csdi.pt $R/noise_s2/csdi.pt.meta.json $R/noise_s2_grouped/
  bash $S/work/suite_run.sh noise_s2_grouped --seed 2 --allow-stale-checkpoint --unavailable-fill noise --sampling-groups 3
fi
echo CHAIN_N1G_DONE
