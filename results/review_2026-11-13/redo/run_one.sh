#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # repository root
# one job: exp|e3|nat <args...>
PY="$ROOT/.venv/bin/python"; C="$ROOT/code/tss"; cd "$ROOT/results/review_2026-11-13/redo"
kind=$1; shift; log="logs/${kind}_$(echo "$@" | tr ' /' '__' | cut -c1-60).log"; echo "START $(date)" > "$log"
case $kind in
  exp) "$PY" "$C/run_exp.py" "$@" >> "$log" 2>&1 ;;
  e3)  "$PY" "$C/run_ext3.py" "$@" >> "$log" 2>&1 ;;
  nat) "$PY" "$C/nat26.py" "$@" >> "$log" 2>&1 ;;
esac
echo "EXIT $? $(date)" >> "$log"
