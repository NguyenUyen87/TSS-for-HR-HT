#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
# one job: <mode> <scenario> <seed_start> <nseeds> [arg]
PY="$ROOT/.venv/bin/python"; C="$ROOT/code/tss"; cd "$ROOT/results/ext2_2026-11-09"
log="logs/$1_$2${5:+_c$5}_s$3.log"; echo "START $(date)" > $log
"$PY" "$C/run_ext2.py" $1 $2 $3 $4 "$ROOT/results/ext2_2026-11-09/tuned.json" $5 >> $log 2>&1
echo "EXIT $? $(date)" >> $log
