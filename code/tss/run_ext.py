"""Driver for the quota-space, baseline and fewest-unfair experiments. One process = one (mode, scenario, seed range).
usage: python run_ext.py <mode> <scenario> <seed_start> <nseeds> <tuned.json>
modes:
  e10    quota-space search (B2): LS, SA 1x/10x, tabu 1x/10x of the TLS evaluations; feasible-neighbour share
  e11    greedy marginal (B3), Chilean flexible quotas (B1), ILP cold start, ILP with the TLS time (B7)
  e11cp  CP-SAT on the compact model (B7)  -- separate process: OR-Tools and highspy cannot be loaded together
  e14    Pareto extra seats vs unfair (E14): hybrid delta rule (F4, delta=0: 2026 rule, inf: flexible quotas = B1),
         STB, STB+SIC (F1), min-unfair ILP for budgets B in {0, k/4, k/2, 3k/4, k} (B=0: F3)
scenarios: S1..S4 (admission model, quality seeds) or E6 (national-calibrated 2026 rules, n=6400)"""
import sys, csv, json, time, random, math
from fs import *

mode, sc, s0, ns, tj = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
SC = {'S1': 100, 'S2': 400, 'S3': 1600, 'S4': 6400}
LIM = {'S1': 120, 'S2': 300, 'S3': 900, 'S4': 900, 'E6': 300}
OBJ = {'minmax': phi_max, 'cost': phi_cost}
tuned = json.load(open(tj))

def inst(seed):
    if sc == 'E6':
        from nat26 import gen_nat
        return gen_nat(6400, seed, 'rule2026')
    return gen_admission(SC[sc], seed)

def loads(I, M):
    ld = [0] * I['m']
    for h in M:
        if h >= 0: ld[h] += 1
    return ld

out = open(f'{mode}_{sc}_s{s0}.csv', 'w', newline=''); w = csv.writer(out)
if mode == 'e10':
    from ext import qsearch
    w.writerow(['scenario', 'seed', 'objective', 'method', 'value', 'value_lowered', 'evals', 'feasible_frac', 'time_s', 'tls_value', 'tls_evals'])
elif mode in ('e11', 'e11cp'):
    w.writerow(['scenario', 'seed', 'objective', 'method', 'value', 'status', 'bound', 'time_s', 'evals'])
else:
    w.writerow(['scenario', 'seed', 'k', 'capacity', 'method', 'param', 'matched', 'extra_seats', 'unfair', 'status', 'unfair_lb', 'time_s'])

for seed in range(s0, s0 + ns):
    I = inst(seed); s_0 = TA(I).solve(I['q']); k = sum(inc(I, s_0.load))
    if k == 0 and mode != 'e14': continue
    if mode == 'e10':
        from ext import qsearch
        for on, phi in OBJ.items():
            rt = tls(I, phi); B = rt['evals']
            for name, meth, mult in (('Q-LS (10x evals)', 'ls', 10), ('Q-SA (1x evals)', 'sa', 1), ('Q-SA (10x evals)', 'sa', 10),
                                     ('Q-tabu (1x evals)', 'tabu', 1), ('Q-tabu (10x evals)', 'tabu', 10)):
                prm = dict(tuned[on]['SA']) if meth == 'sa' else (dict(tuned[on]['tabu']) if meth == 'tabu' else {})
                if prm.get('tenure') == 'sqrtH': prm['tenure'] = max(1, round(I['m'] ** .5))
                t0 = time.time(); r = qsearch(I, phi, mult * B, meth, seed, **prm); dt = time.time() - t0
                w.writerow([sc, seed, on, name, r['obj'][0], r['obj_lowered'][0], r['evals'], round(r['feasible_frac'], 4), round(dt, 2), rt['obj'][0], B])
            out.flush()
    elif mode == 'e11':
        from ext import greedy_marginal, hybrid_rule
        Mf = hybrid_rule(I, float('inf'), random.Random(seed)); ldf = loads(I, Mf)
        assert strongly_stable(I, Mf, [max(a, b) for a, b in zip(I['q'], ldf)])
        for on, phi in OBJ.items():
            w.writerow([sc, seed, on, 'B1 flexible quotas (student-proposing)', phi(I, ldf)[0], '', '', '', 1])
            t0 = time.time(); g = greedy_marginal(I, phi); dt = time.time() - t0
            w.writerow([sc, seed, on, 'B3 greedy marginal', g['obj'][0] if g['done'] else '', 'done' if g['done'] else 'fail', '', round(dt, 2), g['evals']])
            t0 = time.time(); rt = tls(I, phi); T = time.time() - t0
            for name, lim in (('B7 ILP cold start', LIM[sc]), ('B7 ILP cold, TLS time', max(T, 0.05))):
                res = ilp(I, on, lim, warm=None)
                ok = res['obj'] is not None and math.isfinite(res['obj']) and res['obj'] < 1e20
                if ok:
                    assert strongly_stable(I, res['M'], [max(a, b) for a, b in zip(I['q'], loads(I, res['M']))])
                w.writerow([sc, seed, on, name, round(res['obj']) if ok else '', res['status'], res['bound'], round(res['time'], 2), ''])
            out.flush()
    elif mode == 'e11cp':
        from ext import cpsat
        for on, phi in OBJ.items():
            res = cpsat(I, on, LIM[sc])
            if res['M'] is not None:
                assert strongly_stable(I, res['M'], [max(a, b) for a, b in zip(I['q'], loads(I, res['M']))])
            w.writerow([sc, seed, on, 'B7 CP-SAT (1 worker)', round(res['obj']) if res['obj'] is not None else '', res['status'], res['bound'], round(res['time'], 2), ''])
            out.flush()
    elif mode == 'e14':
        from ext import hybrid_rule, sic, min_unfair_ilp, is_weakly_stable, unfair_count
        from e6e8 import rule_stb
        cap = sum(I['q'])
        def rec(name, param, M, status='', lb='', t=0.0):
            ld = loads(I, M); extra = sum(max(0, ld[h] - I['q'][h]) for h in range(I['m']))
            w.writerow([sc, seed, k, cap, name, param, sum(ld), extra, unfair_count(I, M), status, lb, round(t, 2)])
        Mstb = rule_stb(I, random.Random(seed)); rec('STB lottery', '', Mstb)
        t0 = time.time(); Ms, cyc = sic(I, Mstb); rec('F1 STB + SIC', cyc, Ms, t=time.time() - t0)
        for d in (0, 1, 2, 3, 5, float('inf')):
            rec('F4 hybrid rule', d, hybrid_rule(I, d, random.Random(seed)))
        rec('Strong stability, MinSum seats', '', s_0.M)
        for Bud in sorted({0, round(k / 4), round(k / 2), round(3 * k / 4), k}):
            r = min_unfair_ilp(I, Bud, LIM[sc])
            if r['M'] is None:
                w.writerow([sc, seed, k, cap, 'F3/E14 min-unfair ILP', Bud, '', '', '', r['status'], '', round(r['time'], 2)]); continue
            ld = loads(I, r['M'])
            assert is_weakly_stable(I, r['M'], [max(a, b) for a, b in zip(I['q'], ld)])
            rec('F3/E14 min-unfair ILP', Bud, r['M'], r['status'], r['unfair_lb'], r['time'])
        out.flush()
    print(mode, sc, seed, 'done', flush=True)
