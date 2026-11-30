"""Collect every number of the experimental section from the raw results, so that the article uses one source.
Run from results/unify_2026-11-10:  ../../.venv/bin/python build_numbers.py   -> numbers.txt"""
import glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon, PermutationMethod
R = '..'
out = open('numbers.txt', 'w')
def P(*a): print(*a); print(*a, file=out)

Q = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/rerun_2026-11-04/tabu_fix/E1E3_quality_S*.csv')) +
               sorted(glob.glob(f'{R}/ext_2026-11-09/E1E3_quality_S4_s*.csv'))])
Q['value'] = Q.value.astype(float)
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v, float); m = rng.choice(v, (5000, len(v))).mean(1); return np.percentile(m, [2.5, 97.5])

# ---------------- Table 2 (ladder): S1-S3 from the ladder reruns, S4 from 30 quality seeds
P('=== Table 2 ===')
for sc in ('S1', 'S2', 'S3'):
    d = pd.read_csv(f'{R}/rerun_2026-11-04/ladder_{sc}/ladder_{sc}_ps1.csv'); x = d[d.k > 0]
    P(sc, f'n={d.n.iloc[0]} H={d.H.iloc[0]} cap={d.cap.mean():.0f} T={d["T"].mean():.1f} seeds={len(d)} noSSM={len(x)} extra={d.extra_pct.mean():.1f} '
          f'OPT={int(x.ilp_mm.min())}-{int(x.ilp_mm.max())} MM={int((x.ilp_mm_status == "Optimal").sum())}/{len(x)} C={int((x.ilp_cost_status == "Optimal").sum())}/{len(x)}')
P('note: quality runs use S3 with 20 seeds:', Q[Q.scenario == 'S3'].seed.nunique(), 'instances; S1', Q[Q.scenario == 'S1'].seed.nunique(), 'S2', Q[Q.scenario == 'S2'].seed.nunique(), 'S4', Q[Q.scenario == 'S4'].seed.nunique())

# ---------------- Tables 3-4 as LaTeX rows
ROWS = [('MinSum alg.', 'Ranjan et al.'), ('Greedy', 'Threshold greedy'), ('SA tuned (1x evals)', 'SA, equal evaluations'),
        ('SA tuned (10x evals)', 'SA, ten-fold evaluations'), ('Tabu (1x evals)', 'Tabu search, equal evaluations'),
        ('Tabu (10x evals)', 'Tabu search, ten-fold evaluations'), ('ILS (10x evals)', 'ILS, ten-fold evaluations'),
        ('TLS', 'TLS'), ('TLS-T', 'TLS-T'), ('ILP (warm, limit)', 'ILP (warm start, limit)')]
for on, fmt in (('minmax', '{:.2f}'), ('cost', '{:.1f}')):
    P(f'\n=== Table {"3 (MinMax)" if on == "minmax" else "4 (MinSum-Cost)"} rows ===')
    for pair in (('S1', 'S2'), ('S3', 'S4')):
        P('% ' + ' / '.join(pair))
        for m, label in ROWS:
            cells = []
            for sc in pair:
                x = Q[(Q.scenario == sc) & (Q.objective == on) & (Q.method == m)]
                v = (x.value - x.lb) if on == 'minmax' else 100 * (x.value - x.lb) / x.lb
                lo, hi = boot(v); cells.append(f'\\repro{{{fmt.format(v.mean())} [{fmt.format(lo)},{fmt.format(hi)}]}} & \\repro{{{100 * np.mean(x.value <= x.lb):.0f}}}')
            P(f'{label} & ' + ' & '.join(cells) + r'\\')
    for sc in ('S1', 'S2', 'S3', 'S4'):
        x = Q[(Q.scenario == sc) & (Q.objective == on)]
        P(sc, on, 'instances', x.seed.nunique(), 'ILP optimal', (x[x.method == 'TLS'].lb_status == 'Optimal').sum())

# ---------------- E2 tests (all S1-S4, S4 with 30 seeds)
def ptest(d):
    nz = d[d != 0]
    if len(nz) == 0: return 1.0, 1.0
    return (wilcoxon(nz, method=PermutationMethod(n_resamples=20000, rng=0)).pvalue if len(nz) > 1 else 1.0,
            binomtest(int((nz < 0).sum()), len(nz)).pvalue)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(p) - i) * p[j])); adj[j] = run
    return adj
P('\n=== E2 tests (TLS vs X; wins = TLS better) ===')
for on in ('minmax', 'cost'):
    W = Q[Q.objective == on].pivot_table(index=['scenario', 'seed'], columns='method', values='value')
    rows = []
    for vs in ('MinSum alg.', 'Greedy', 'SA tuned (1x evals)', 'SA tuned (10x evals)', 'Tabu (1x evals)', 'Tabu (10x evals)', 'ILS (10x evals)', 'TLS-T'):
        d = (W['TLS'] - W[vs]).dropna().values; pw, ps = ptest(d)
        rows.append(dict(vs=vs, wins=int((d < 0).sum()), ties=int((d == 0).sum()), losses=int((d > 0).sum()), pw=pw, ps=ps))
    T = pd.DataFrame(rows); T['pw_holm'] = holm(T.pw); T['ps_holm'] = holm(T.ps)
    P(on, f'({len(W)} instances)'); P(T.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    # improvement of TLS over the MinSum algorithm
    P(f'   TLS improves MinSum alg on {100 * np.mean(W["TLS"] < W["MinSum alg."]):.0f}% of instances')
x = Q[(Q.objective == 'cost')]
for sc in ('S1', 'S2', 'S3', 'S4'):
    y = x[x.scenario == sc].pivot_table(index='seed', columns='method', values='value'); best = y.drop(columns=['ILP (warm, limit)']).min(axis=1).combine(y['ILP (warm, limit)'], min)
    P(sc, 'cost: above best known %: ' + ', '.join(f'{m} {100 * ((y[m] - best) / best).mean():.1f}' for m in ('MinSum alg.', 'TLS', 'Tabu (10x evals)', 'SA tuned (10x evals)', 'ILP (warm, limit)')))
    P(sc, 'cost: ILP gap minus TLS gap (pp):', f"{(100 * (y['TLS'] - y['ILP (warm, limit)']) / x[x.scenario == sc].groupby('seed').lb.first()).mean():.1f}")

# ---------------- timing (scale paragraph)
P('\n=== timing (s) and evaluations of TLS; jobs ran in parallel ===')
for on in ('minmax', 'cost'):
    t = Q[(Q.objective == on) & (Q.method == 'TLS')].groupby('scenario').agg(mean_t=('time_s', 'mean'), max_t=('time_s', 'max'), med_evals=('evals', 'median'))
    P(on); P(t.to_string(float_format=lambda v: f'{v:.3f}'))
    n = np.array([400, 1600, 6400]); tt = t.loc[['S2', 'S3', 'S4'], 'mean_t'].values
    P('   exponent S2->S4:', f'{np.polyfit(np.log(n), np.log(np.maximum(tt, 1e-4)), 1)[0]:.1f}')
P('MinSum alg max time:', Q[Q.method == 'MinSum alg.'].time_s.max())
ilp = Q[(Q.scenario == 'S4') & (Q.objective == 'minmax') & (Q.method == 'ILP (warm, limit)')]
P('S4 MinMax ILP time min/median/max:', ilp.time_s.min(), ilp.time_s.median(), ilp.time_s.max())

# ---------------- Fig. 1 text
g = pd.read_csv(f'{R}/rerun_2026-11-04/gran/granularity.csv'); g = g[g.pscale == 1]
a = g.groupby(['g', 'n']).agg(extra=('extra_pct', 'mean'), no=('no_ssm', 'mean')).reset_index()
P('\n=== Fig. 1 (rerun, pscale 1) ==='); P(a.pivot(index='g', columns='n', values='extra').round(2).to_string()); P((100 * a.pivot(index='g', columns='n', values='no')).round(0).to_string())

# ---------------- Table 10 (fixed capacity): STB, Hungarian (E8 rerun), Transfer (E7, delta = inf)
P('\n=== Table 10 ===')
for sc in ('S1', 'S2'):
    e8 = pd.read_csv(f'{R}/rerun_2026-11-04/e8_{sc}/E8_rules_{sc}.csv'); t = pd.read_csv(f'{R}/rerun_2026-11-04/transfer_{sc}/E7_delta_{sc}.csv')
    for rule in ('STB lottery', 'Hungarian rule'):
        x = e8[e8.rule == rule]; P(sc, f'cap={x.capacity.mean():.1f}', rule, f'matched={x.matched.mean():.1f} filled={x.filled_pct.mean():.1f} unfair={x.unfair.mean():.1f} empty={x.empty_seat.mean():.1f}')
    x = t[t.delta.astype(str) == 'inf']
    P(sc, 'Transfer', f'matched={x.matched.mean():.1f} filled={100 * x.matched.mean() / x.capacity.mean():.1f} moved={x.seats_moved.mean():.1f} changed={x.programs_changed.mean():.1f} '
          f'orig={x.orig_complaints.mean():.1f} optimal={(x.ilp_status == "Optimal/Optimal").sum()}/{len(x)}')
    m = pd.read_csv(f'{R}/rerun_2026-11-04/e8_{sc}/E8_rules_{sc}.csv')
out.close()
