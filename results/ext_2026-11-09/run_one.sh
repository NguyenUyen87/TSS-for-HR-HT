#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
# one job: <mode> <scenario> <seed_start> <nseeds>   (Q = run_exp.py quality, ILP 900 s)
PY="$ROOT/.venv/bin/python"; C="$ROOT/code/tss"; cd "$ROOT/results/ext_2026-11-09"
log="logs/$1_$2_s$3.log"; mkdir -p logs; echo "START $(date)" > $log
if [ "$1" = Q ]; then "$PY" "$C/run_exp.py" quality $2 $4 900 $3 >> $log 2>&1
else "$PY" "$C/run_ext.py" $1 $2 $3 $4 "$ROOT/results/ext_2026-11-09/tuned.json" >> $log 2>&1; fi
echo "EXIT $? $(date)" >> $log
