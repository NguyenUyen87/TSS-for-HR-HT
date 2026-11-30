"""Driver for the incentive test, Transfer on the 2026-rule instances, the rules on these instances and the cost models.
usage: python run_ext3.py <mode> <a> <b> [c]
  manip <first_instance> <n_instances>     profitable misreports on small instances (exhaustive over reports)
  transfer_e6 <seed> <time_limit>          delta-bounded Transfer on the 2026-rule instances (n = 6400)
  e14lite <first_seed> <nseeds>            STB, 2026 rule, SIC, hybrid rule on the 2026-rule instances (no ILP)
  costsens <scenario> <first_seed> <nseeds> <cost_model> <tuned.json>   cost models '01' and 'prestige'
  cutq <scenario|E6> <first_seed> <nseeds> <time_limit>   cut-off ILP (one fullness row per program), warm start from TLS
  transfer_cut <scenario|E6> <first_seed> <nseeds> <time_limit>   delta-bounded Transfer with the cut-off fullness rows"""
import sys, csv, json, time, random, itertools, math
import numpy as np
from fs import *

mode = sys.argv[1]

# ----------------------------------------------------------------------------- M5 small instances
def small_instance(seed, n=8, H=4, ncomb=2, smax=4):
    """Integer scores 0..smax per combination (many ties), programs use one of ncomb combinations, lists of 2-3
    programs drawn by prestige, quotas 1-2, costs 1-5. Returns true lists and a builder for any reported lists."""
    rng = random.Random(seed)
    combo = [rng.randrange(ncomb) for _ in range(H)]
    score = [[rng.randint(0, smax) for _ in range(ncomb)] for _ in range(n)]
    prest = [rng.random() for _ in range(H)]
    lists = []
    for i in range(n):
        u = sorted(range(H), key=lambda h: -(prest[h] + rng.gauss(0, 0.5)))
        lists.append(u[:rng.randint(2, 3)])
    q = [rng.randint(1, 2) for _ in range(H)]
    cost = [rng.randint(1, 5) for _ in range(H)]
    def build(rl):
        app = [[] for _ in range(H)]
        for i, L in enumerate(rl):
            for h in L: app[h].append(i)
        ties = []
        for h in range(H):
            s = {}
            for i in app[h]: s.setdefault(score[i][combo[h]], []).append(i)
            ties.append([s[k] for k in sorted(s, reverse=True)])
        return make_inst(rl, ties, q, cost)
    return lists, build

def mechanisms(I, seed):
    from e6e8 import rule_stb, rule_vn2026
    out = {}
    out['MinSum algorithm'] = TA(I).solve(I['q']).M
    out['TLS (MinMax)'] = TA(I).solve(tls(I, phi_max)['p']).M
    out['TLS (MinSum-Cost)'] = TA(I).solve(tls(I, phi_cost)['p']).M
    out['STB lottery'] = rule_stb(I, random.Random(seed))
    out['2026 rule'] = rule_vn2026(I, random.Random(seed))
    r = transfer_ilp(I, 3, 30)
    out['Transfer, delta=3'] = r['M'] if 'M' in r else None
    return out

def true_rank(L, h): return L.index(h) if h >= 0 and h in L else len(L)   # unmatched = worst

if mode == 'manip':
    a, nb = int(sys.argv[2]), int(sys.argv[3])
    w = csv.writer(open(f'manip_s{a}.csv', 'w', newline=''))
    w.writerow(['instance', 'mechanism', 'applicants', 'manipulable_applicants', 'best_gain_sum', 'truthful_feasible'])
    for inst in range(a, a + nb):
        lists, build = small_instance(inst)
        I = build(lists); base = mechanisms(I, inst)
        stats = {m: [0, 0] for m in base}
        for i, L in enumerate(lists):
            reports = [list(p) for k in range(1, min(3, len(L)) + 1) for p in itertools.permutations(L, k)]
            gain = {m: 0 for m in base}
            for rep in reports:
                if rep == L: continue
                rl = [list(x) for x in lists]; rl[i] = rep
                J = build(rl); out = mechanisms(J, inst)
                for m, M in out.items():
                    if M is None or base[m] is None: continue
                    g = true_rank(L, base[m][i]) - true_rank(L, M[i])
                    gain[m] = max(gain[m], g)
            for m in base:
                if gain[m] > 0: stats[m][0] += 1; stats[m][1] += gain[m]
        for m in base:
            w.writerow([inst, m, len(lists), stats[m][0], stats[m][1], base[m] is not None])
        print('manip', inst, 'done', flush=True)

# ----------------------------------------------------------------------------- M4 Transfer on 2026-rule instances
elif mode == 'transfer_e6':
    from nat26 import gen_nat
    seed, lim = int(sys.argv[2]), float(sys.argv[3])
    w = csv.writer(open(f'transfer_e6_s{seed}.csv', 'w', newline=''))
    w.writerow(['scenario', 'seed', 'delta', 'capacity', 'matched', 'seats_moved', 'programs_changed', 'max_change', 'orig_complaints', 'ilp_status', 'time_s'])
    I = gen_nat(6400, seed, 'rule2026')
    for d in (1, 2, 3, 5, None):
        t0 = time.time(); r = transfer_ilp(I, d, lim); dt = round(time.time() - t0, 1)
        if 'M' not in r:
            w.writerow(['E6', seed, d if d else 'inf', sum(I['q']), '', '', '', '', '', r['status'], dt]); continue
        assert strongly_stable(I, r['M'], r['qp'])
        diff = [x - y for x, y in zip(r['qp'], I['q'])]
        w.writerow(['E6', seed, d if d else 'inf', sum(I['q']), r['matched'], sum(max(0, x) for x in diff), sum(x != 0 for x in diff),
                    max(abs(x) for x in diff), complaints_orig(I, r['M']), r['status'], dt])
        print('transfer_e6', seed, d, r['status'], flush=True)

# ----------------------------------------------------------------------------- more seeds for the 2026-rule rules comparison
elif mode == 'e14lite':
    from nat26 import gen_nat
    from ext import hybrid_rule, sic, unfair_count
    from e6e8 import rule_stb
    a, nb = int(sys.argv[2]), int(sys.argv[3])
    w = csv.writer(open(f'e14lite_E6_s{a}.csv', 'w', newline=''))
    w.writerow(['scenario', 'seed', 'k', 'capacity', 'method', 'param', 'matched', 'extra_seats', 'unfair'])
    for seed in range(a, a + nb):
        I = gen_nat(6400, seed, 'rule2026'); s0 = TA(I).solve(I['q']); k = sum(inc(I, s0.load)); cap = sum(I['q'])
        def rec(name, prm, M):
            ld = [0] * I['m']
            for h in M:
                if h >= 0: ld[h] += 1
            w.writerow(['E6', seed, k, cap, name, prm, sum(ld), sum(max(0, ld[h] - I['q'][h]) for h in range(I['m'])), unfair_count(I, M)])
        Ms = rule_stb(I, random.Random(seed)); rec('STB lottery', '', Ms)
        rec('F1 STB + SIC', '', sic(I, Ms)[0])
        for d in (0, 1, 2, 3, 5, float('inf')): rec('F4 hybrid rule', d, hybrid_rule(I, d, random.Random(seed)))
        rec('Strong stability, MinSum seats', '', s0.M)
        print('e14lite', seed, 'done', flush=True)

# ----------------------------------------------------------------------------- cost sensitivity
elif mode == 'costsens':
    from meta import tabu
    sc, a, nb, cm, tj = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
    SC = {'S2': 400, 'S3': 1600}; LIM = {'S2': 300, 'S3': 900}
    tuned = json.load(open(tj))
    w = csv.writer(open(f'costsens_{sc}_{cm}_s{a}.csv', 'w', newline=''))
    w.writerow(['scenario', 'seed', 'cost_model', 'method', 'value', 'total_increase', 'lb', 'ilp_status', 'time_s'])
    for seed in range(a, a + nb):
        I = gen_admission(SC[sc], seed, cost_model=cm); s0 = TA(I).solve(I['q'])
        if sum(inc(I, s0.load)) == 0: continue
        rows = [('MinSum algorithm', phi_cost(I, s0.load), 0.0)]
        t0 = time.time(); rt = tls(I, phi_cost); rows.append(('TLS', rt['obj'], time.time() - t0))
        pt = dict(tuned['cost']['tabu'])
        if pt['tenure'] == 'sqrtH': pt['tenure'] = max(1, round(I['m'] ** .5))
        t0 = time.time(); rb = tabu(I, phi_cost, 10 * rt['evals'], seed=seed, **pt); rows.append(('Tabu (10x evals)', rb['obj'], time.time() - t0))
        res = ilp(I, 'cost', LIM[sc], warm=TA(I).solve(rt['p']).M)
        ld = [0] * I['m']
        for h in res['M']:
            if h >= 0: ld[h] += 1
        assert strongly_stable(I, res['M'], [max(x, y) for x, y in zip(I['q'], ld)])
        rows.append(('ILP (warm, limit)', phi_cost(I, ld), res['time']))
        lb = round(res['obj']) if res['status'] == 'Optimal' else math.ceil(res['bound'] - 1e-6)
        for name, v, t in rows:
            w.writerow([sc, seed, cm, name, v[0], v[1], lb, res['status'], round(t, 2)])
        print('costsens', sc, cm, seed, 'done', flush=True)

# ----------------------------------------------------------------------------- M2c cut-off formulation
elif mode in ('cutq', 'transfer_cut'):
    from ext2 import Model
    sc, a, nb, lim = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    SC = {'S1': 100, 'S2': 400, 'S3': 1600, 'S4': 6400}
    def inst(seed):
        if sc == 'E6':
            from nat26 import gen_nat
            return gen_nat(6400, seed, 'rule2026')
        return gen_admission(SC[sc], seed)
    w = csv.writer(open(f'{mode}_{sc}_s{a}.csv', 'w', newline=''))
    if mode == 'cutq':
        w.writerow(['scenario', 'seed', 'objective', 'form', 'nnz', 'status', 'value', 'bound', 'time_s', 'tls_value'])
    else:
        w.writerow(['scenario', 'seed', 'delta', 'capacity', 'matched', 'seats_added', 'seats_removed', 'programs_changed', 'max_change', 'orig_complaints', 'ilp_status', 'time_s'])
    for seed in range(a, a + nb):
        I = inst(seed)
        if mode == 'cutq':
            if sum(inc(I, TA(I).solve(I['q']).load)) == 0: continue
            for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
                rt = tls(I, phi); Mw = TA(I).solve(rt['p']).M
                md = Model(I, on, 'cutoff'); r = md.solve(md.highs(time_limit=lim), warm=Mw)
                if r['M'] is not None:
                    ld = [0] * I['m']
                    for h in r['M']:
                        if h >= 0: ld[h] += 1
                    assert strongly_stable(I, r['M'], [max(x, y) for x, y in zip(I['q'], ld)])
                w.writerow([sc, seed, on, 'cutoff', md.nnz, r['status'], round(r['obj']) if r['obj'] is not None else '', r['bound'], round(r['time'], 1), rt['obj'][0]])
                del md
        else:
            for d in (1, 2, 3, 5, None):
                t0 = time.time(); r = transfer_ilp(I, d, lim, form='cutoff'); dt = round(time.time() - t0, 1)
                if 'M' not in r:
                    w.writerow([sc, seed, d if d else 'inf', sum(I['q']), '', '', '', '', '', '', r['status'], dt]); continue
                assert strongly_stable(I, r['M'], r['qp'])
                sd = [x - y for x, y in zip(r['qp'], I['q'])]
                w.writerow([sc, seed, d if d else 'inf', sum(I['q']), r['matched'], sum(max(0, x) for x in sd), sum(max(0, -x) for x in sd),
                            sum(x != 0 for x in sd), max(abs(x) for x in sd), complaints_orig(I, r['M']), r['status'], dt])
        print(mode, sc, seed, 'done', flush=True)

# ----------------------------------------------------------------------------- E12 with cut-off sub-ILPs
elif mode == 'lns_cut':
    from ext2 import lns_ilp
    sc, a, nb, lim = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    SC = {'S3': 1600, 'S4': 6400}
    w = csv.writer(open(f'lns_cut_{sc}_s{a}.csv', 'w', newline=''))
    w.writerow(['scenario', 'seed', 'objective', 'method', 'value', 'iterations', 'improved', 'time_s', 'tls_value'])
    for seed in range(a, a + nb):
        if sc == 'E6':
            from nat26 import gen_nat
            I = gen_nat(6400, seed, 'rule2026')
        else:
            I = gen_admission(SC[sc], seed)
        if sum(inc(I, TA(I).solve(I['q']).load)) == 0: continue
        rt = tls(I, phi_cost)
        t0 = time.time(); r = lns_ilp(I, phi_cost, 'cost', rt['p'], time_budget=lim, cluster=20, sub_limit=30, seed=seed, form='cutoff'); dt = time.time() - t0
        ld = [0] * I['m']
        for h in r['M']:
            if h >= 0: ld[h] += 1
        assert strongly_stable(I, r['M'], [max(x, y) for x, y in zip(I['q'], ld)])
        w.writerow([sc, seed, 'cost', 'LNS-ILP (cut-off sub-ILPs)', r['obj'][0], r['iterations'], r['improved'], round(dt, 1), rt['obj'][0]])
        print('lns_cut', sc, seed, 'done', flush=True)
