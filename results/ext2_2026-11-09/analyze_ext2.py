"""Analysis of the formulation, LNS-ILP, welfare and subject-combination experiments. Run from results/ext2_2026-11-09: ../../.venv/bin/python analyze_ext2.py"""
import glob, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon, PermutationMethod
pd.set_option('display.width', 220)
R = '../rerun_2026-11-04/tabu_fix/'
Q = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + 'E1E3_quality_S*.csv'))]); Q['value'] = Q.value.astype(float)
out = open('ext2_summary.txt', 'w')
def P(*a): print(*a); print(*a, file=out)
def ld(pat):
    f = sorted(glob.glob(pat)); return pd.concat([pd.read_csv(x) for x in f]) if f else pd.DataFrame()
def ptest(d):
    nz = d[d != 0]
    if len(nz) == 0: return 1.0, 1.0
    return (wilcoxon(nz, method=PermutationMethod(n_resamples=20000, rng=0)).pvalue if len(nz) > 1 else 1.0,
            binomtest(int((nz < 0).sum()), len(nz)).pvalue)
ref = Q.pivot_table(index=['scenario', 'seed', 'objective'], columns='method', values='value')
lb = Q.groupby(['scenario', 'seed', 'objective']).lb.first()

# ---------------------------------------------------------------- E12 LNS-ILP
e = ld('e12_*.csv')
P('=== E12: LNS-ILP (MinSum-Cost, start TLS, 900 s, clusters of 20 programs, sub-ILPs 30 s) ===')
e = e.join(ref, on=['scenario', 'seed', 'objective']).join(lb.rename('lb'), on=['scenario', 'seed', 'objective'])
for sc, g in e.groupby('scenario'):
    gap = lambda v: (100 * (v - g.lb) / g.lb).mean()
    P(f'{sc}: {len(g)} inst | gap to LB %: TLS {gap(g.tls_value):.2f}, tabu 10x {gap(g["Tabu (10x evals)"]):.2f}, LNS {gap(g.value):.2f}, ILP 900 s {gap(g["ILP (warm, limit)"]):.2f}'
      f' | iterations {g.iterations.mean():.0f}, improving {g.improved.mean():.1f}')
    for other in ('TLS', 'Tabu (10x evals)', 'ILP (warm, limit)'):
        d = (g.value - g[other]).values; pw, ps = ptest(d)
        P(f'   LNS vs {other:18s}: better {int((d < 0).sum())}, equal {int((d == 0).sum())}, worse {int((d > 0).sum())}; p(W)={pw:.3g}, p(sign)={ps:.3g}')

# ---------------------------------------------------------------- anytime
a = ld('anytime_*.csv')
if not a.empty:
    P('\n=== Anytime (S4, MinSum-Cost, 300 s per method; best-so-far relative to the best value found on the instance) ===')
    best = a[a.method != 'start (MinSum algorithm)'].groupby('seed').value.min()
    meths = [m for m in a.method.unique() if m != 'start (MinSum algorithm)']
    grid = [0.1, 1, 3, 10, 30, 100, 300]
    start = a[a.method == 'start (MinSum algorithm)'].set_index('seed').value
    rows = []
    for m in meths:
        r = []
        for t in grid:
            v = []
            for s in best.index:
                x = a[(a.method == m) & (a.seed == s) & (a.t <= t)]
                cur = x.value.min() if len(x) else start[s]
                v.append(100 * (cur - best[s]) / best[s])
            r.append(np.mean(v))
        rows.append([m] + r)
    T = pd.DataFrame(rows, columns=['method'] + [f't<={t}s' for t in grid]); P(T.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(4.8, 3.0)); ts = np.logspace(-2, np.log10(300), 120); cmap = plt.get_cmap('tab10')
    for j, m in enumerate(meths):
        y = []
        for t in ts:
            v = []
            for s in best.index:
                x = a[(a.method == m) & (a.seed == s) & (a.t <= t)]
                v.append(100 * ((x.value.min() if len(x) else start[s]) - best[s]) / best[s])
            y.append(np.median(v))
        ax.step(ts, y, where='post', lw=1.2, color=cmap(j), ls=':' if 'quota' in m else '-', label=m)
    ax.set_xscale('log'); ax.set_xlabel('CPU time (s)'); ax.set_ylabel('median % above best found'); ax.set_ylim(0, 25); ax.grid(alpha=.3, lw=.5)
    ax.legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig('anytime_S4.pdf'); P('wrote anytime_S4.pdf')

# ---------------------------------------------------------------- F3 on E6
f = ld('f3e6_*.csv')
if not f.empty:
    P('\n=== F3 / E14 on the 2026-rule instances (warm start from the 2026 rule, 900 s) ===')
    P(f.groupby('budget' if False else f.budget.eq(0).map({True: 'B=0', False: 'B=k/2'})).agg(start=('start_unfair', 'mean'), unfair=('unfair', 'mean'),
      extra=('extra', 'mean'), k=('k', 'mean'), lb=('unfair_lb', 'mean'), optimal=('status', lambda s: (s == 'Optimal').sum()), n=('seed', 'size')).to_string(float_format=lambda v: f'{v:.1f}'))

# ---------------------------------------------------------------- E16 combinations
c = ld('e16_*.csv')
if not c.empty:
    P('\n=== E16: number of subject combinations (same markets, scores per program from c combinations) ===')
    c = c[c.ilp_status != 'no augmentation needed'].copy()
    c['gap_tls'] = np.where(c.objective == 'minmax', c.tls_value - c.ilp_value, 100 * (c.tls_value - c.ilp_value) / c.ilp_value)
    c['gap_minsum'] = np.where(c.objective == 'minmax', c.minsum_value - c.ilp_value, 100 * (c.minsum_value - c.ilp_value) / c.ilp_value)
    g = c.groupby(['scenario', 'ncomb', 'objective']).agg(n=('seed', 'size'), T=('T', 'mean'), extra_pct=('extra_pct', 'mean'),
        gap_minsum=('gap_minsum', 'mean'), gap_tls=('gap_tls', 'mean'), tls_opt=('gap_tls', lambda x: (x <= 0).mean() * 100),
        ilp_opt=('ilp_status', lambda s: (s == 'Optimal').sum()), ilp_time=('ilp_time', 'mean'))
    P(g.to_string(float_format=lambda v: f'{v:.2f}'))
    P('   (gaps relative to the ILP value: excess in seats for MinMax, % for MinSum-Cost)')

# ---------------------------------------------------------------- B8 formulations
b = ld('b8_*.csv')
if not b.empty:
    P('\n=== B8: compact model vs aggregated big-M model (both warm-started from TLS) ===')
    g = b.groupby(['scenario', 'objective', 'form']).agg(n=('seed', 'size'), nnz=('nnz', 'mean'), optimal=('status', lambda s: (s == 'Optimal').sum()),
        time=('time_s', 'mean'), value=('value', 'mean'))
    P(g.to_string(float_format=lambda v: f'{v:.1f}'))

# ---------------------------------------------------------------- E15 welfare
wv = ld('e15_*.csv')
if not wv.empty:
    P('\n=== E15: applicant welfare (mean over instances) ===')
    g = wv.groupby(['scenario', 'solution'], sort=False).agg(n=('seed', 'size'), cost=('cost', 'mean'), matched=('matched', 'mean'), mean_rank=('mean_rank', 'mean'),
        first=('first_choice', lambda x: 100 * x.mean()), total_rank=('total_rank', 'mean'))
    P(g.to_string(float_format=lambda v: f'{v:.3f}'))
    x = wv.pivot_table(index=['scenario', 'seed'], columns='solution', values='total_rank')
    d = (x['Cost-optimal, then minimum total rank'] - x['Cost-optimal ILP (any optimum)']).values
    P(f'   lexicographic vs any cost optimum: total rank lower on {int((d < 0).sum())}, equal {int((d == 0).sum())} of {len(d)}')

# ---------------------------------------------------------------- B6 multi-start
m6 = ld('b6_*.csv')
if not m6.empty:
    P('\n=== B6: multi-start TLS (10x the TLS evaluations) vs TLS ===')
    m6 = m6.join(lb.rename('lb'), on=['scenario', 'seed', 'objective'])
    for (sc, on), g in m6.groupby(['scenario', 'objective']):
        gap = (lambda v: (v - g.lb).mean()) if on == 'minmax' else (lambda v: (100 * (v - g.lb) / g.lb).mean())
        r10 = ref.loc[[(sc, s, on) for s in g.seed]]
        P(f'{sc} {on:6s}: TLS {gap(g.tls_value):.2f}  multi-start {gap(g.value):.2f}  tabu 10x {gap(r10["Tabu (10x evals)"].values):.2f}  ILS 10x {gap(r10["ILS (10x evals)"].values):.2f}'
          f'  (better than TLS on {(g.value < g.tls_value).sum()}/{len(g)}; starts {g.starts.mean():.1f})')
out.close()
