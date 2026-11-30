#!/bin/bash
# Rerun of code/tss on 2026-11-04 (Python 3.13, HiGHS 1.15.1, Apple M-series, jobs in parallel, 1 thread each)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$ROOT/.venv/bin/python"; C="$ROOT/code/tss"; O="$ROOT/results/rerun_2026-11-04"
job() { d="$O/$1"; shift; mkdir -p "$d"; ( cd "$d" && echo "START $(date)" > run.log && /usr/bin/time -l "$PY" "$@" >> run.log 2>&1; echo "EXIT $? $(date)" >> run.log ); }
export -f job; export PY C O
chain() {   # E3 tuning -> tuned.json -> E1/E3 quality + E4 scale
  job tune "$C/run_exp.py" tune && (cd "$O/tune" && "$PY" "$C/pick_tuned.py" >> run.log 2>&1)
  for s in S1:30:120 S2:30:300 S3:20:900 S4:10:900; do IFS=: read sc ns lim <<< "$s"
    mkdir -p "$O/quality_$sc"; cp "$O/tune/tuned.json" "$O/quality_$sc/"; job quality_$sc "$C/run_exp.py" quality $sc $ns $lim & done
  for s in S5:10 S6:3; do IFS=: read sc ns <<< "$s"
    mkdir -p "$O/scale_$sc"; cp "$O/tune/tuned.json" "$O/scale_$sc/"; job scale_$sc "$C/run_exp.py" scale $sc $ns & done
  wait
}
chain &
job verify "$C/verify.py" &
job incr "$C/run_exp.py" incr &
job transfer_S1 "$C/run_exp.py" transfer S1 30 300 &
job transfer_S2 "$C/run_exp.py" transfer S2 30 300 &
for v in rule2026 prio_heavy g0.01 g0.25; do job nat26_$v "$C/nat26.py" $v 5 300 & done
( job e8_S1 "$C/e6e8.py" e8 S1 30; job e8_S2 "$C/e6e8.py" e8 S2 30; job gran "$C/gran.py" ) &
wait
for sc in S1 S2 S3; do job ladder_$sc "$C/run_ladder.py" $sc & done; job ladder_S4 "$C/run_ladder.py" S4 1 10 & wait
echo ALLDONE > "$O/ALLDONE"
