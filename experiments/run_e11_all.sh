#!/usr/bin/env bash
set -u
ROOT="/c/Users/sehaj/cnl-work"
PYEXE="/c/Users/sehaj/anaconda3/python.exe"
# Every stage runs under keepawake, which suppresses system sleep for the lifetime of the
# command. The first 4-D attempt suspended overnight mid-run, which made wall-clock
# meaningless (a 300 s-budget step logged 47072.8 s of suspended time) and, because
# certify_box's budget checks are wall-clock, can also make the verifier bail early on
# resume and report "unknown" for boxes it had the budget to decide. So this protects the
# verdicts, not just the timings.
PY="$PYEXE $ROOT/experiments/keepawake.py --  $PYEXE"
LOG="$ROOT/e11_run.log"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
cd "$ROOT" || exit 1
# Same single-instance lock as run_e10_all.sh, for the same measured reason: two runners
# over the same seeds write the same checkpoint and sidecar concurrently, which is what
# produced the earlier rc=127 failures (file contention, not a missing interpreter), and
# a runner started before a source fix keeps the old code loaded and can leave a stale
# checkpoint the other runner then SKIPS retraining and measures.
LOCK="$ROOT/.e11_run.lock"
if [ -e "$LOCK" ]; then
  if kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "!!! another E11 runner (pid $(cat "$LOCK")) is already running, refusing to start" >> "$LOG"
    exit 1
  fi
  echo "(stale lock from pid $(cat "$LOCK"), taking over)" >> "$LOG"
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
echo "=== E11 (4-D) run started $(date) pid $$ ===" >> "$LOG"
for k in 0 1 2 3 4; do
  # train and measure are SEPARATE processes at 4-D. E7's 4-D climb hard-crashed (exit 1,
  # no Python traceback, buffered stdout lost) when both ran in one long-lived process,
  # from cumulative memory across the batched training BoundedModules plus the whole
  # measurement. That was a harness artifact, not a verification wall. Splitting the
  # process reclaims training memory before measurement starts.
  if [ -f "$ROOT/results/lyap_pd4d_seed$k.pt" ] && [ -f "$ROOT/results/_e11_traininfo_seed$k.json" ]; then
    echo "--- seed $k train SKIPPED (checkpoint present) $(date +%H:%M:%S) ---" >> "$LOG"
  else
    # Retry loop, not a single call. This host has silently killed long-running
    # training more than once (rc=143, no forrtl abort text, cause not pinned down --
    # see NOTES.md E11). train() now checkpoints every checkpoint_every steps to
    # results/_e11_resume_seed$k.pt when pd_operating_4d.yaml sets that key, so a retry
    # here resumes from the last checkpoint instead of losing the whole run. Bounded at
    # 40 attempts so a genuinely broken config fails loud instead of looping forever.
    train_rc=1
    for attempt in $(seq 1 40); do
      echo "--- seed $k train attempt $attempt $(date +%H:%M:%S) ---" >> "$LOG"
      $PY experiments/e11_pd_operating_4d.py --seed "$k" --stage train >> "$LOG" 2>&1
      train_rc=$?
      if [ $train_rc -eq 0 ]; then break; fi
      echo "!!! seed $k TRAIN attempt $attempt failed rc=$train_rc, retrying from checkpoint" >> "$LOG"
      sleep 3
    done
    if [ $train_rc -ne 0 ]; then
      echo "!!! seed $k TRAIN exhausted all attempts, giving up on this seed" >> "$LOG"
      continue
    fi
  fi
  if [ -f "$ROOT/results/e11_seed$k.json" ]; then
    echo "--- seed $k measure SKIPPED (result present) $(date +%H:%M:%S) ---" >> "$LOG"
    continue
  fi
  # Measure has no resumability (it is many independent verifier calls, not one
  # trainable loop), so a retry here is a full restart. Smaller bound: each attempt is
  # itself a real cost, and a genuine verifier problem should surface, not be retried
  # away. Checked INSIDE the loop, not just before it: e11_pd_operating_4d.py's
  # measure_stage writes results/e11_seed$k.json via e10.measure_stage (the core Track
  # A/B, dense-diagnostic, beta and Jacobian numbers) BEFORE running its own supplementary
  # method_recheck_4d comparison, so a crash in that later, secondary step can leave a
  # complete, valid, but not-yet-"final" file on disk. Seed 0's attempt 1 hit exactly
  # this (rc=1, no traceback, core result already saved) and a loop that only checked
  # before starting redid the whole ~70-minute e10.measure_stage from scratch for no
  # reason. This does not recover the missing method_recheck_4d section on its own; it
  # only stops burning an hour to re-derive numbers already on disk.
  measure_rc=1
  for attempt in $(seq 1 5); do
    if [ -f "$ROOT/results/e11_seed$k.json" ]; then
      echo "--- seed $k measure: result already present after attempt $((attempt - 1)), not retrying $(date +%H:%M:%S) ---" >> "$LOG"
      measure_rc=0
      break
    fi
    echo "--- seed $k measure attempt $attempt $(date +%H:%M:%S) ---" >> "$LOG"
    $PY experiments/e11_pd_operating_4d.py --seed "$k" --stage measure >> "$LOG" 2>&1
    measure_rc=$?
    if [ $measure_rc -eq 0 ]; then break; fi
    echo "!!! seed $k MEASURE attempt $attempt failed rc=$measure_rc, retrying" >> "$LOG"
    sleep 3
  done
  if [ $measure_rc -ne 0 ]; then echo "!!! seed $k MEASURE exhausted all attempts" >> "$LOG"; fi
done
echo "=== E11 run finished $(date) ===" >> "$LOG"
