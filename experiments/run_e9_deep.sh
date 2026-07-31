#!/usr/bin/env bash
set -u
ROOT="/c/Users/sehaj/cnl-work"
PY="/c/Users/sehaj/anaconda3/python.exe"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
cd "$ROOT" || exit 1
for k in "$@"; do
  echo "=== deep probe seed $k $(date +%H:%M:%S) ===" >> "$ROOT/e9_deep.log"
  "$PY" experiments/e9_deep_probe.py --seed "$k" >> "$ROOT/e9_deep.log" 2>&1
  echo "=== deep probe seed $k rc=$? $(date +%H:%M:%S) ===" >> "$ROOT/e9_deep.log"
done
echo "=== DEEP PROBE ALL DONE ===" >> "$ROOT/e9_deep.log"
