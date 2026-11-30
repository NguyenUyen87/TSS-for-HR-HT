"""Timing on an otherwise idle machine, one process. Table S4 (incremental evaluation), TLS times (Sect. 5.5), S4 MinMax ILP."""
import sys, time, csv, random, platform
sys.path.insert(0, '../../code/tss')
import numpy as np, highspy
from fs import *
w = csv.writer(open('timing_idle.csv', 'w', newline=''))
w.writerow(['part', 'scenario', 'seed', 'mode', 'n_evaluations', 'mean_eval_ms', 'total_s', 'objective', 'same_solution'])
print('python', platform.python_version(), 'numpy', np.__version__, 'highspy', highspy.__version__ if hasattr(highspy, '__version__') else '1.15.1', platform.machine(), flush=True)
SC = {'S1': 100, 'S2': 400, 'S3': 1600, 'S4': 6400, 'S5': 25600, 'S6': 100000}; SEED0 = {'S2': 7000, 'S3': 7000, 'S4': 7000, 'S5': 7100, 'S6': 7200}
# Table 6
for sc, ns, full in (('S2', 5, True), ('S3', 5, True), ('S4', 5, True), ('S5', 2, False), ('S6', 1, False)):
    for seed in range(SEED0[sc], SEED0[sc] + ns):
        I = gen_admission(SC[sc], seed)
        t0 = time.process_time(); ri = tls(I, phi_cost, incremental=True); ti = time.process_time() - t0
        if full:
            t0 = time.process_time(); rs = tls(I, phi_cost, incremental=False); ts = time.process_time() - t0
            w.writerow(['incr', sc, seed, 'scratch', rs['evals'], 1e3 * ts / rs['evals'], round(ts, 3), rs['obj'][0], rs['p'] == ri['p'] and rs['M'] == ri['M']])
        else:
            rng = random.Random(seed); hs = rng.sample(range(I['m']), 200); t0 = time.process_time()
            for h in hs:
                p = list(I['q']); p[h] += 1; TA(I).solve(p)
            te = (time.process_time() - t0) / 200
            w.writerow(['incr', sc, seed, 'scratch (sampled)', 200, 1e3 * te, round(te * ri['evals'], 1), '', 'n/a'])
        w.writerow(['incr', sc, seed, 'incremental', ri['evals'], 1e3 * ti / ri['evals'], round(ti, 3), ri['obj'][0], ''])
        print('incr', sc, seed, flush=True)
# TLS times (both objectives), S1-S4, 5 seeds
for sc in ('S1', 'S2', 'S3', 'S4'):
    for seed in range(7000, 7005):
        I = gen_admission(SC[sc], seed)
        if sum(inc(I, TA(I).solve(I['q']).load)) == 0: continue
        for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
            t0 = time.process_time(); r = tls(I, phi); t = time.process_time() - t0
            w.writerow(['tls', sc, seed, on, r['evals'], '', round(t, 4), r['obj'][0], ''])
        t0 = time.process_time(); TA(I).solve(I['q']); w.writerow(['minsum', sc, seed, '', 1, '', round(time.process_time() - t0, 5), '', ''])
    print('tls', sc, flush=True)
# ILP MinMax, S4, 5 seeds (wall clock, one thread)
for seed in range(7000, 7005):
    I = gen_admission(6400, seed); rm = tls(I, phi_max); res = ilp(I, 'minmax', 900, warm=TA(I).solve(rm['p']).M)
    w.writerow(['ilp_minmax', 'S4', seed, res['status'], '', '', round(res['time'], 1), round(res['obj']), '']); print('ilp', seed, flush=True)
