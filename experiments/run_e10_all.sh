#!/usr/bin/env bash
set -u
ROOT="/c/Users/sehaj/cnl-work"
PY="/c/Users/sehaj/anaconda3/python.exe"
LOG="$ROOT/e10_run.log"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
cd "$ROOT" || exit 1
# Single-instance lock. Two runners looping over the same seeds write the same
# checkpoint and sidecar files concurrently, which is what produced the rc=127
# "command not found" failures: not a missing interpreter, file contention. Worse, a
# runner started before a source fix keeps the old code loaded and can leave a stale
# checkpoint that the other runner then SKIPS retraining and measures. Refuse to start
# if another instance holds the lock.
LOCK="$ROOT/.e10_run.lock"
if [ -e "$LOCK" ]; then
  if kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "!!! another E10 runner (pid $(cat "$LOCK")) is already running, refusing to start" >> "$LOG"
    exit 1
  fi
  echo "(stale lock from pid $(cat "$LOCK"), taking over)" >> "$LOG"
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
echo "=== E10 run started $(date) pid $$ ===" >> "$LOG"
for k in 0 1 2 3 4; do
  if [ -f "$ROOT/results/lyap_pd_seed$k.pt" ] && [ -f "$ROOT/results/_e10_traininfo_seed$k.json" ]; then
    echo "--- seed $k train SKIPPED (checkpoint present) $(date +%H:%M:%S) ---" >> "$LOG"
  else
    echo "--- seed $k train $(date +%H:%M:%S) ---" >> "$LOG"
    "$PY" experiments/e10_pd_operating.py --seed "$k" --stage train >> "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "!!! seed $k TRAIN failed rc=$rc" >> "$LOG"; continue; fi
  fi
  echo "--- seed $k measure $(date +%H:%M:%S) ---" >> "$LOG"
  "$PY" experiments/e10_pd_operating.py --seed "$k" --stage measure >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "!!! seed $k MEASURE failed rc=$rc" >> "$LOG"; fi
done
echo "=== E10 run finished $(date) ===" >> "$LOG"
