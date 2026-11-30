"""Instances calibrated to the 2026 national percentile tables and the 2026 scoring rules (Sect. 5.6).
usage: python nat26.py <variant: rule2026|g0.01|g0.25|prio_heavy> <nseeds> <ilp_limit> [n] [H]
ASSUMPTIONS: applicants = whole exam population; each program uses one of the 5 combinations with official 2026
percentile tables; scores of one applicant across combinations correlated (0.8 a + 0.6 eps); prestige U(0,1);
5-15 choices (Circular 06/2026 Art. 14(3): at most 15), 20% teacher-training programs only consider choices 1-5;
capacity 0.8n split in proportion to applicants+1; costs U{1..5}; no bonus points."""
import sys, os, csv, time, random, math
import numpy as np
from scipy.stats import norm, spearmanr
from fs import *
from meta import tls_t
from e6e8 import rule_stb, rule_vn2026, rule_hungarian, metrics

PCT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'moet2026', 'percentiles_2026.csv')
COMBOS = ['A00', 'A01', 'B00', 'C00', 'D01']
_t = np.genfromtxt(PCT, delimiter=',', names=True)
QF = {}
for c in COMBOS:
    y = np.sort(_t[c])                                                 # monotone rearrangement (sorting)
    p = np.r_[0.0, _t['percentile'] / 100, 1.0]
    y = np.r_[max(0, y[0] - 2 * (y[1] - y[0])), y, min(30, y[-1] + 2 * (y[-1] - y[-2]))]
    QF[c] = (p, y)
PRIO = {'paper': ([0, .25, .5, .75], [.7, .15, .1, .05]), 'heavy': ([0, .25, .5, .75], [.15, .30, .35, .20])}

def gen_nat(n, seed, variant='rule2026', H=None, lmin=5, lmax=15, teacher=0.2):
    rng = np.random.default_rng(seed); H = H or max(1, n // 64)
    a = rng.normal(size=n); eps = rng.normal(size=(n, 5))
    combo = rng.integers(0, 5, size=H); isteach = rng.random(H) < teacher
    u01 = norm.cdf(0.8 * a[:, None] + 0.6 * eps)
    raw = np.column_stack([np.interp(u01[:, k], *QF[c]) for k, c in enumerate(COMBOS)])
    vals, pr = PRIO['heavy' if variant == 'prio_heavy' else 'paper']
    m = rng.choice(vals, p=pr, size=n)[:, None]
    if variant in ('rule2026', 'prio_heavy'):
        raw = np.round(raw / 0.05) * 0.05                              # subject scores on a 0.05 grid
        pt = np.where(raw >= 22.5, np.round((30 - raw) / 7.5 * m, 2), m)   # Art. 7(4)
        score = np.round(np.minimum(raw + pt, 30), 2)                  # Art. 2(24)
    else:
        g = float(variant[1:]); score = np.round(np.minimum(raw + m, 30) / g) * g
    prest = rng.uniform(0, 1, size=H)
    rlist = []
    for i in range(n):
        u = (1 + 0.5 * a[i]) * np.sqrt(prest) + rng.gumbel(size=H)
        L = [int(h) for h in np.argsort(-u)[:min(H, int(rng.integers(lmin, lmax + 1)))]]
        rlist.append([h for k, h in enumerate(L) if not (isteach[h] and k >= 5)])
    app = [[] for _ in range(H)]
    for i, L in enumerate(rlist):
        for h in L: app[h].append(i)
    ties = []
    for h in range(H):
        s = {}
        for i in app[h]: s.setdefault(round(float(score[i, combo[h]]), 6), []).append(i)
        ties.append([s[k] for k in sorted(s, reverse=True)])
    w = np.array([len(x) + 1 for x in app], float)
    q = np.floor(0.8 * n * w / w.sum()).astype(int)
    q = [int(max(1, min(q[h], max(1, len(app[h]))))) for h in range(H)]
    I = make_inst(rlist, ties, q, [int(c) for c in rng.integers(1, 6, size=H)])
    I['offgrid'] = float(np.mean(np.round(score * 100) % 5 != 0)); I['nthr'] = float(np.mean([len(t) for t in ties]))
    return I

if __name__ == '__main__':
    var, ns, lim = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 6400; H = int(sys.argv[5]) if len(sys.argv) > 5 else None
    sfx = f'_s{sys.argv[6]}' if len(sys.argv) > 6 else ''
    w6 = csv.writer(open(f'N26_e6_{var}_n{n}{sfx}.csv', 'w', newline=''))
    w6.writerow(['variant', 'seed', 'n', 'H', 'cap', 'T', 'offgrid', 'objective', 'method', 'value', 'lb', 'ilp_status', 'time_s', 'extra_pct'])
    w8 = csv.writer(open(f'N26_e8_{var}_n{n}{sfx}.csv', 'w', newline=''))
    w8.writerow(['variant', 'seed', 'rule', 'capacity', 'matched', 'filled_pct', 'unfair', 'empty_seat', 'extra_seats'])
    s0 = int(sys.argv[6]) if len(sys.argv) > 6 else 8000                 # optional first seed
    for seed in range(s0, s0 + ns):
        I = gen_nat(n, seed, var, H); cap = sum(I['q'])
        rng = random.Random(seed)
        for name, M in (('STB lottery', rule_stb(I, rng)), ('Vietnamese 2026 rule', rule_vn2026(I, rng)), ('Hungarian rule', rule_hungarian(I))):
            mt = metrics(I, M); w8.writerow([var, seed, name, cap, mt['matched'], mt['filled'], mt['unfair'], mt['empty_seat'], 0])
        s0 = TA(I).solve(I['q']); k = sum(inc(I, s0.load))
        mt = metrics(dict(I, q=s0.qprime()), s0.M)
        w8.writerow([var, seed, 'Strong stability + MinSum seats', cap, mt['matched'], 100 * mt['matched'] / cap, mt['unfair'], mt['empty_seat'], k])
        base = [var, seed, n, I['m'], cap, I['T'], round(I['offgrid'], 4)]
        if k == 0:
            w6.writerow(base + ['-', 'no augmentation needed', 0, 0, '', 0, 0]); continue
        for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
            t0 = time.time(); rt = tls(I, phi); tt = time.time() - t0
            st = TA(I).solve(rt['p']); assert strongly_stable(I, st.M, st.qprime())
            t0 = time.time(); rg = tls_t(I, phi); tg = time.time() - t0
            res = ilp(I, on, lim, warm=st.M)
            triv = 1 if on == 'minmax' else min(I['cost']) * k
            fin = lambda x: x is not None and math.isfinite(x)
            lb = round(res['obj']) if res['status'] == 'Optimal' else max(triv, math.ceil(res['bound'] - 1e-6) if fin(res['bound']) else triv)
            ilp_v = round(res['obj']) if fin(res['obj']) else ''
            for meth, v, t in (('MinSum alg.', phi(I, s0.load)[0], 0), ('TLS', rt['obj'][0], tt), ('TLS-T', rg['obj'][0], tg), ('ILP', ilp_v, res['time'])):
                w6.writerow(base + [on, meth, v, lb, res['status'], round(t, 2), 100 * k / cap])
        print(var, seed, 'k', k, 'T', I['T'], flush=True)
