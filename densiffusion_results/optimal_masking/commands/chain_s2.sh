#!/bin/bash
# Third paired seed in the suite runner: zero-fill checkpoint, one-shot and grouped sampling.
S=/tmp/claude-0/s/252973844253/scratchpad
R=$S/runs/suite
grep -q placeholder $R/zeros_s2/results.json 2>/dev/null && rm -f $R/zeros_s2/results.json
[ -f $R/zeros_s2/results.json ] || bash $S/work/suite_run.sh zeros_s2 --seed 2
if [ -f $R/zeros_s2/csdi.pt ] && [ ! -f $R/zeros_s2_grouped/results.json ]; then
  mkdir -p $R/zeros_s2_grouped
  cp $R/zeros_s2/csdi.pt $R/zeros_s2/csdi.pt.meta.json $R/zeros_s2_grouped/
  bash $S/work/suite_run.sh zeros_s2_grouped --seed 2 --allow-stale-checkpoint --sampling-groups 3
fi
echo CHAIN_S2_DONE
