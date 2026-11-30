"""Main experiment driver.  usage: python run_exp.py <mode> [args]
modes: tune | quality <S1..S4> [nseeds] [ilp_limit] | scale <S5|S6> [nseeds] | incr | transfer <S1|S2> [nseeds] [limit]"""
import sys, csv, json, time, statistics as stt
from fs import *
from meta import *

SC = {'S1': 100, 'S2': 400, 'S3': 1600, 'S4': 6400, 'S5': 25600, 'S6': 100000}
OBJ = {'minmax': phi_max, 'cost': phi_cost}
SEED0 = {'S1': 7000, 'S2': 7000, 'S3': 7000, 'S4': 7000, 'S5': 7100, 'S6': 7200}

def check(I, phi, res):
    st = TA(I).solve(res['p'])
    assert phi(I, st.load) == res['obj'] and strongly_stable(I, st.M, st.qprime())
    return st

def writer(path, header):
    f = open(path, 'w', newline=''); w = csv.writer(f); w.writerow(header); return f, w

mode = sys.argv[1]

if mode == 'tune':                                    # E3: tune SA and tabu on development seeds 1000-1009
    grid = [('SA', dict(accept0=a, alpha=al)) for a in (0.2, 0.5, 0.8) for al in (0.95, 0.99, 0.995)]
    grid += [('tabu', dict(tenure=t, sample=s)) for t in (5, 10, 20, 'sqrtH') for s in (0.25, 0.5, 1.0)]
    # optional: tune <scenario> <method>  (e.g. tune S3 tabu) to run parts in parallel; output E3_tuning[_<sc>_<method>].csv
    SCS = [sys.argv[2]] if len(sys.argv) > 2 else ['S2', 'S3']; ONLY = sys.argv[3] if len(sys.argv) > 3 else None
    f, w = writer('E3_tuning.csv' if len(sys.argv) <= 2 else f'E3_tuning_{SCS[0]}_{ONLY or "all"}.csv', ['scenario', 'seed', 'objective', 'method', 'params', 'rel_obj', 'evals', 'time_s'])
    for sc in SCS:
        for seed in range(1000, 1010):
            I = gen_admission(SC[sc], seed)
            for on, phi in OBJ.items():
                ref = tls(I, phi); B = 10 * ref['evals']
                for meth, prm in grid:
                    if ONLY and meth != ONLY: continue
                    label = dict(prm) if meth == 'SA' else dict(prm, tenure=str(prm['tenure']))   # keep 'sqrtH' as a label
                    prm = dict(prm)
                    if prm.get('tenure') == 'sqrtH': prm['tenure'] = max(1, round(I['m'] ** .5))   # resolved per instance
                    t0 = time.time(); r = (sa if meth == 'SA' else tabu)(I, phi, B, seed=seed, **prm)
                    w.writerow([sc, seed, on, meth, json.dumps(label),
                                scal(r['obj']) / max(scal(ref['obj']), 1e-9), r['evals'], round(time.time() - t0, 3)])
            f.flush(); print('tuned', sc, seed, flush=True)

elif mode == 'quality':                               # E1/E3: all methods on test seeds, equal budgets, vs ILP
    sc = sys.argv[2]; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 10; lim = float(sys.argv[4]) if len(sys.argv) > 4 else 600
    tuned = json.load(open('tuned.json'))
    q0 = int(sys.argv[5]) if len(sys.argv) > 5 else SEED0[sc]            # optional first seed (E1: extra S4 seeds in parallel)
    f, w = writer(f'E1E3_quality_{sc}.csv' if len(sys.argv) <= 5 else f'E1E3_quality_{sc}_s{q0}.csv', ['scenario', 'seed', 'objective', 'method', 'value', 'lb', 'lb_status', 'evals', 'time_s'])
    for seed in range(q0, q0 + ns):
        I = gen_admission(SC[sc], seed)
        if sum(inc(I, TA(I).solve(I['q']).load)) == 0: continue          # admits an SSM: excluded
        for on, phi in OBJ.items():
            rows = []
            def rec(name, r, dt):
                check(I, phi, r); rows.append([name, r['obj'][0], r['evals'], round(dt, 3)]); return r
            t0 = time.time(); r0 = TA(I).solve(I['q']); rows.append(['MinSum alg.', phi(I, r0.load)[0], 1, round(time.time() - t0, 3)])
            t0 = time.time(); rt = tls(I, phi); dt_tls = time.time() - t0; rec('TLS', rt, dt_tls); B = rt['evals']
            t0 = time.time(); rec('TLS-T', tls_t(I, phi), time.time() - t0)
            t0 = time.time(); rec('Greedy', greedy(I, phi, seed), time.time() - t0)
            ps = tuned[on]['SA']; pt = dict(tuned[on]['tabu'])
            if pt['tenure'] == 'sqrtH': pt['tenure'] = max(1, round(I['m'] ** .5))
            for mult in (1, 10):
                t0 = time.time(); rec(f'SA tuned ({mult}x evals)', sa(I, phi, mult * B, seed=seed, **ps), time.time() - t0)
                t0 = time.time(); rec(f'Tabu ({mult}x evals)', tabu(I, phi, mult * B, seed=seed, **pt), time.time() - t0)
            t0 = time.time(); rec('ILS (10x evals)', ils(I, phi, 10 * B, seed=seed), time.time() - t0)
            best = min(rows, key=lambda x: x[1])
            # exact reference
            t0 = time.time(); bestM = TA(I).solve(rt['p']).M
            res = ilp(I, on, lim, warm=bestM); dt = time.time() - t0
            rows.append(['ILP (warm, limit)', round(res['obj']), '', round(dt, 1)])
            lb = round(res['obj']) if res['status'] == 'Optimal' else math.ceil(res['bound'] - 1e-6)
            for row in rows: w.writerow([sc, seed, on] + row[:2] + [lb, res['status']] + row[2:])
            f.flush()
        print(sc, seed, 'done', flush=True)

elif mode == 'scale':                                 # E4: large scenarios, heuristics only
    sc = sys.argv[2]; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    TL = float(sys.argv[4]) if len(sys.argv) > 4 else float('inf')   # per-method time limit (s), PROTOCOL E4: 3600
    s0 = int(sys.argv[5]) if len(sys.argv) > 5 else SEED0[sc]          # first seed (to run seeds in parallel)
    tuned = json.load(open('tuned.json'))
    f, w = writer(f'E4_scale_{sc}_s{s0}.csv' if len(sys.argv) > 5 else f'E4_scale_{sc}.csv', ['scenario', 'seed', 'n', 'H', 'objective', 'method', 'value', 'lb', 'evals', 'time_s', 'tls_time_s'])
    for seed in range(s0, s0 + ns):
        I = gen_admission(SC[sc], seed); r0 = TA(I).solve(I['q']); k = sum(inc(I, r0.load))
        for on, phi in OBJ.items():
            lb = 1 if (on == 'minmax' and k > 0) else (min(I['cost']) * k if on == 'cost' else 0)
            rows = [['MinSum alg.', phi(I, r0.load)[0], 1, 0.0]]
            t0 = time.time(); rt = tls(I, phi, time_limit=TL); T = time.time() - t0; check(I, phi, rt); rows.append(['TLS (incremental)', rt['obj'][0], rt['evals'], round(T, 2)])
            t0 = time.time(); r = tls_t(I, phi, time_limit=TL); check(I, phi, r); rows.append(['TLS-T (incremental)', r['obj'][0], r['evals'], round(time.time() - t0, 2)])
            ps = tuned[on]['SA']; pt = dict(tuned[on]['tabu'])
            if pt['tenure'] == 'sqrtH': pt['tenure'] = max(1, round(I['m'] ** .5))
            for name, fn in [('SA tuned (equal CPU)', lambda: sa(I, phi, 10**12, seed=seed, time_limit=T, **ps)),
                             ('Tabu (equal CPU)', lambda: tabu(I, phi, 10**12, seed=seed, time_limit=T, **pt)),
                             ('ILS (equal CPU)', lambda: ils(I, phi, 10**12, seed=seed, time_limit=T))]:
                t0 = time.time(); r = fn(); check(I, phi, r); rows.append([name, r['obj'][0], r['evals'], round(time.time() - t0, 2)])
            for row in rows: w.writerow([sc, seed, SC[sc], I['m'], on, row[0], row[1], lb, row[2], row[3], round(T, 2)])
            f.flush()
        print(sc, seed, 'done', flush=True)

elif mode == 'incr':                                  # E5: TLS (MinSum-Cost) with scratch vs incremental evaluation
    f, w = writer('E5_incremental.csv', ['scenario', 'seed', 'mode', 'n_evaluations', 'mean_eval_ms', 'total_tls_s', 'final_objective_cost', 'same_solution'])
    plan = [('S2', 5, True), ('S3', 5, True), ('S4', 5, True), ('S5', 2, True), ('S6', 2, False)]
    for sc, ns, full_scratch in plan:
        for seed in range(SEED0[sc], SEED0[sc] + ns):
            I = gen_admission(SC[sc], seed)
            t0 = time.time(); ri = tls(I, phi_cost, incremental=True); ti = time.time() - t0
            if full_scratch:
                t0 = time.time(); rs = tls(I, phi_cost, incremental=False); ts = time.time() - t0
                same = rs['p'] == ri['p'] and rs['M'] == ri['M']
                w.writerow([sc, seed, 'scratch', rs['evals'], 1e3 * ts / rs['evals'], round(ts, 2), rs['obj'][0], same])
            else:   # S6: time 200 scratch evaluations of neighbours of p = q
                rng = random.Random(seed); hs = rng.sample(range(I['m']), 200); t0 = time.time()
                for h in hs:
                    p = list(I['q']); p[h] += 1; TA(I).solve(p)
                ts_eval = (time.time() - t0) / 200
                w.writerow([sc, seed, 'scratch (sampled)', 200, 1e3 * ts_eval, round(ts_eval * ri['evals'], 1), '', 'n/a'])
            w.writerow([sc, seed, 'incremental', ri['evals'], 1e3 * ti / ri['evals'], round(ti, 2), ri['obj'][0], ''])
            f.flush(); print(sc, seed, 'done', flush=True)

elif mode == 'transfer':                              # E7: delta-bounded transfer
    sc = sys.argv[2]; ns = int(sys.argv[3]); lim = float(sys.argv[4])
    t0s = int(sys.argv[5]) if len(sys.argv) > 5 else SEED0[sc]          # optional first seed (parallel jobs)
    f, w = writer(f'E7_delta_{sc}.csv' if len(sys.argv) <= 5 else f'E7_delta_{sc}_s{t0s}.csv', ['scenario', 'seed', 'delta', 'capacity', 'matched', 'seats_moved', 'programs_changed', 'max_change', 'orig_complaints', 'ilp_status', 'time_s', 'seats_added', 'seats_removed'])
    for seed in range(t0s, t0s + ns):
        I = gen_admission(SC[sc], seed)
        for d in (1, 2, 3, 5, None):
            t0 = time.time(); r = transfer_ilp(I, d, lim); dt = round(time.time() - t0, 1)
            if 'M' not in r:
                w.writerow([sc, seed, d if d else 'inf', sum(I['q']), '', '', '', '', '', r['status'], dt]); continue
            assert strongly_stable(I, r['M'], r['qp'])
            sd = [a - b for a, b in zip(r['qp'], I['q'])]; diff = [abs(x) for x in sd]
            add, rem = sum(max(0, x) for x in sd), sum(max(0, -x) for x in sd)   # seats moved = seats added (Definition 2)
            w.writerow([sc, seed, d if d else 'inf', sum(I['q']), r['matched'], add, sum(x > 0 for x in diff), max(diff),
                        complaints_orig(I, r['M']), r['status'], dt, add, rem])
        f.flush(); print(sc, seed, 'done', flush=True)
