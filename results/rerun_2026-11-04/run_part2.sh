#!/bin/bash
# Part 2 (2026-11-04 15:3x): S6 with 3600 s per-method limit (PROTOCOL E4), 3 seeds in parallel; Table 2 ladder now.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$ROOT/.venv/bin/python"; C="$ROOT/code/tss"; O="$ROOT/results/rerun_2026-11-04"
job() { d="$O/$1"; shift; mkdir -p "$d"; ( cd "$d" && echo "START $(date)" > run.log && /usr/bin/time -l "$PY" "$@" >> run.log 2>&1; echo "EXIT $? $(date)" >> run.log ); }
for s in 7200 7201 7202; do mkdir -p "$O/scale_S6_$s"; cp "$O/tune/tuned.json" "$O/scale_S6_$s/"; job scale_S6_$s "$C/run_exp.py" scale S6 1 3600 $s & done
for sc in S1 S2 S3; do job ladder_$sc "$C/run_ladder.py" $sc & done
job ladder_S4 "$C/run_ladder.py" S4 1 10 &
wait; echo ALLDONE > "$O/ALLDONE_part2"
