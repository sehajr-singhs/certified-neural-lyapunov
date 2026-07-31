#!/usr/bin/env bash
# Run E9 across all five seeds, train and measure as SEPARATE processes per seed so
# training memory is reclaimed before measurement (the same staging E7 needed at 4-D).
# Launched detached so it survives the session that starts it.
set -u
ROOT="/c/Users/sehaj/cnl-work"
PY="/c/Users/sehaj/anaconda3/python.exe"
LOG="${1:-$ROOT/e9_run.log}"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
cd "$ROOT" || exit 1
echo "=== E9 run started $(date) ===" >> "$LOG"
for k in 0 1 2 3 4; do
  # Resume-aware: a finished train stage leaves both the checkpoint and its sidecar,
  # so a rerun after a measure-stage fix does not retrain what is already trained.
  if [ -f "$ROOT/results/lyap_opreg_seed$k.pt" ] && [ -f "$ROOT/results/_e9_traininfo_seed$k.json" ]; then
    echo "--- seed $k train SKIPPED, checkpoint present $(date +%H:%M:%S) ---" >> "$LOG"
  else
    echo "--- seed $k train $(date +%H:%M:%S) ---" >> "$LOG"
    "$PY" experiments/e9_operating_region.py --seed "$k" --stage train >> "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "!!! seed $k TRAIN failed rc=$rc" >> "$LOG"; continue; fi
  fi
  echo "--- seed $k measure $(date +%H:%M:%S) ---" >> "$LOG"
  "$PY" experiments/e9_operating_region.py --seed "$k" --stage measure >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "!!! seed $k MEASURE failed rc=$rc" >> "$LOG"; fi
done
echo "=== E9 run finished $(date) ===" >> "$LOG"
