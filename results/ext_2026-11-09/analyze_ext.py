"""Analysis of the quota-space, baseline and fewest-unfair experiments. Run from results/ext_2026-11-09:  ../../.venv/bin/python analyze_ext.py
Reference values (TLS, threshold-space SA/tabu, ILP lower bounds) come from ../rerun_2026-11-04/tabu_fix (S1-S4, 10/20/30
seeds) and from the extra E1 seeds in this folder (S4 7010-7029)."""
import glob, os, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon, PermutationMethod
pd.set_option('display.width', 200)
R = '../rerun_2026-11-04/tabu_fix/'

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(p) - i) * p[j])); adj[j] = run
    return adj
def ptest(d):
    nz = d[d != 0]
    if len(nz) == 0: return 1.0, 1.0
    w, l = int((nz < 0).sum()), int((nz > 0).sum())
    pw = wilcoxon(nz, method=PermutationMethod(n_resamples=20000, rng=0)).pvalue if len(nz) > 1 else 1.0
    return pw, binomtest(w, w + l).pvalue
def gap(on, v, lb): return (v - lb) if on == 'minmax' else 100 * (v - lb) / lb

# ------------------------------------------------------------------ reference quality data (threshold space + ILP)
Q = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + 'E1E3_quality_S*.csv')) + sorted(glob.glob('E1E3_quality_S4_s*.csv'))])
Q['value'] = Q.value.astype(float)
LB = Q.groupby(['scenario', 'seed', 'objective']).agg(lb=('lb', 'first'), lb_status=('lb_status', 'first')).reset_index()
out = open('ext_summary.txt', 'w')
def P(*a):
    print(*a); print(*a, file=out)

# ------------------------------------------------------------------ E1: S4 with 30 seeds
s4 = Q[Q.scenario == 'S4']
P(f'=== E1: S4, {s4.seed.nunique()} instances without SSM ===')
for on in ('minmax', 'cost'):
    d = s4[s4.objective == on]; lbs = LB[(LB.scenario == 'S4') & (LB.objective == on)]
    P(f'-- {on}: ILP optimal on {(lbs.lb_status == "Optimal").sum()}/{len(lbs)}; LB range {lbs.lb.min()}-{lbs.lb.max()}')
    for m in dict.fromkeys(d.method):
        x = d[d.method == m]; v = gap(on, x.value, x.lb)
        bt = np.percentile(np.random.default_rng(0).choice(v.values, (5000, len(v))).mean(1), [2.5, 97.5])
        P(f'   {m:24s} {v.mean():7.2f} [{bt[0]:6.2f},{bt[1]:6.2f}]  %LB={100 * np.mean(x.value <= x.lb):5.1f}  time={x.time_s.mean():8.1f}')

# ------------------------------------------------------------------ E10: quota space vs threshold space
f10 = sorted(glob.glob('e10_S*_s*.csv'))
if f10:
    E10 = pd.concat([pd.read_csv(f) for f in f10]).merge(LB, on=['scenario', 'seed', 'objective'])
    P('\n=== E10 (B2): quota-space search vs threshold-space search (same instances, same evaluation budgets) ===')
    pairs = [('Q-LS (10x evals)', 'TLS'), ('Q-SA (1x evals)', 'SA tuned (1x evals)'), ('Q-SA (10x evals)', 'SA tuned (10x evals)'),
             ('Q-tabu (1x evals)', 'Tabu (1x evals)'), ('Q-tabu (10x evals)', 'Tabu (10x evals)')]
    rows = []
    for on in ('minmax', 'cost'):
        for sc in sorted(E10.scenario.unique()):
            e = E10[(E10.objective == on) & (E10.scenario == sc)]; q = Q[(Q.objective == on) & (Q.scenario == sc)]
            P(f'-- {on} {sc} ({e.seed.nunique()} inst.): mean {"excess" if on == "minmax" else "gap %"} to LB; feasible share of evaluated neighbours')
            for qm, tm in pairs:
                a = e[e.method == qm].set_index('seed'); b = q[q.method == tm].set_index('seed').reindex(a.index)
                P(f'   {qm:20s} {gap(on, a.value_lowered, a.lb).mean():7.2f} (raw {gap(on, a.value, a.lb).mean():6.2f}) feasible={100 * a.feasible_frac.mean():5.1f}%   '
                  f'| threshold {tm:22s} {gap(on, b.value, a.lb).mean():7.2f}')
        e = E10[E10.objective == on]
        for qm, tm in pairs:
            a = e[e.method == qm].set_index(['scenario', 'seed']).value_lowered
            b = Q[(Q.objective == on) & (Q.method == tm)].set_index(['scenario', 'seed']).value.reindex(a.index)
            d = (b - a).dropna().values                   # negative = threshold space better
            pw, ps = ptest(d); rows.append(dict(objective=on, threshold=tm, quota=qm, thr_better=int((d < 0).sum()), ties=int((d == 0).sum()),
                                               quota_better=int((d > 0).sum()), p_wilcoxon=pw, p_sign=ps))
    T = pd.DataFrame(rows)
    for on in ('minmax', 'cost'):
        m = T.objective == on; T.loc[m, 'p_wilcoxon_holm'] = holm(T[m].p_wilcoxon); T.loc[m, 'p_sign_holm'] = holm(T[m].p_sign)
    P('\n-- paired: threshold space vs quota space (same method, same budget), Holm within objective'); P(T.to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    T.to_csv('E10_tests.csv', index=False)

# ------------------------------------------------------------------ E11: B1, B3, B7
f11 = sorted(glob.glob('e11_S*_s*.csv')) + sorted(glob.glob('e11cp_S*_s*.csv'))
if f11:
    E11 = pd.concat([pd.read_csv(f) for f in f11]).merge(LB, on=['scenario', 'seed', 'objective'])
    E11['value'] = pd.to_numeric(E11.value, errors='coerce')
    P('\n=== E11: B1 flexible quotas, B3 greedy marginal, B7 ILP cold / ILP with TLS time / CP-SAT ===')
    for on in ('minmax', 'cost'):
        for sc in sorted(E11.scenario.unique()):
            e = E11[(E11.objective == on) & (E11.scenario == sc)]; q = Q[(Q.objective == on) & (Q.scenario == sc)]
            P(f'-- {on} {sc}')
            for m in dict.fromkeys(e.method):
                x = e[e.method == m]; v = gap(on, x.value, x.lb)
                opt = (x.status.astype(str).str.upper() == 'OPTIMAL').sum()
                P(f'   {m:40s} {v.mean():7.2f}  found={x.value.notna().sum():3d}/{len(x)}  proven opt={opt:3d}  time={pd.to_numeric(x.time_s, errors="coerce").mean():7.1f}')
            for m in ('TLS', 'Tabu (10x evals)', 'ILP (warm, limit)'):
                x = q[q.method == m].merge(e[['seed']].drop_duplicates(), on='seed')
                P(f'   {"[ref] " + m:40s} {gap(on, x.value, x.lb).mean():7.2f}')

# ------------------------------------------------------------------ E14: Pareto extra seats vs unfair; F1, F3, F4
f14 = sorted(glob.glob('e14_*_s*.csv'))
if f14:
    E = pd.concat([pd.read_csv(f) for f in f14]); pn = pd.to_numeric(E.param, errors='coerce')
    E['param'] = np.where(E.method == 'F4 hybrid rule', 'delta=' + pn.astype(str),
                 np.where(E.method == 'F3/E14 min-unfair ILP', 'B=' + ((4 * pn / E.k.replace(0, np.nan)).round() / 4).astype(str) + 'k', '-'))
    P('\n=== E14 / F1 / F3 / F4: fixed or budgeted capacity (means over seeds) ===')
    for sc in ('S1', 'S2', 'E6'):
        e = E[E.scenario == sc]
        if e.empty: continue
        P(f'-- {sc}: {e.seed.nunique()} seeds, capacity {e.capacity.mean():.1f}, MinSum extra k = {e.k.mean():.2f}')
        g = e.groupby(['method', 'param'], sort=False).agg(matched=('matched', 'mean'), extra=('extra_seats', 'mean'), unfair=('unfair', 'mean'),
                                                          n=('seed', 'size'), optimal=('status', lambda s: (s == 'Optimal').sum()))
        P(g.to_string(float_format=lambda v: f'{v:.2f}'))
        def col(meth, prm=None):
            z = e[e.method == meth]
            if prm is not None: z = z[z.param == prm]
            return z.set_index('seed').unfair
        stb = col('STB lottery')
        for name, other in (('2026 rule (hybrid delta=0)', col('F4 hybrid rule', 'delta=0.0')), ('STB + SIC (F1)', col('F1 STB + SIC')),
                            ('min-unfair ILP, B=0 (F3)', col('F3/E14 min-unfair ILP', 'B=0.0k'))):
            d = (other - stb.reindex(other.index)).dropna().values; pw, ps = ptest(d)
            P(f'   unfair, {name} vs STB: lower {int((d < 0).sum())}, equal {int((d == 0).sum())}, higher {int((d > 0).sum())}; '
              f'mean {other.mean():.2f} vs {stb.mean():.2f}; p(Wilcoxon)={pw:.3g}, p(sign)={ps:.3g}')
    E.to_csv('E14_all.csv', index=False)

# ------------------------------------------------------------------ performance profiles (Dolan & More 2002)
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
frames = [Q[['scenario', 'seed', 'objective', 'method', 'value']]]
if f10:
    frames.append(E10[['scenario', 'seed', 'objective', 'method', 'value_lowered']].rename(columns={'value_lowered': 'value'}))
if f11:
    frames.append(E11[['scenario', 'seed', 'objective', 'method', 'value']])
A = pd.concat(frames); A = A[A.method != 'ILP (warm, limit)']
keep = ['MinSum alg.', 'TLS', 'TLS-T', 'Greedy', 'SA tuned (10x evals)', 'Tabu (10x evals)', 'ILS (10x evals)', 'Q-tabu (10x evals)',
        'Q-SA (10x evals)', 'B3 greedy marginal', 'B1 flexible quotas (student-proposing)', 'B7 CP-SAT (1 worker)', 'B7 ILP cold start']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for k_, on in enumerate(('minmax', 'cost')):
    W = A[(A.objective == on) & A.method.isin(keep)].pivot_table(index=['scenario', 'seed'], columns='method', values='value').dropna()
    best = W.min(axis=1); ratio = W.div(best, axis=0)
    taus = np.linspace(1, 2 if on == 'cost' else 2.5, 300)
    cmap = plt.get_cmap('tab20')
    for j, m in enumerate([c for c in keep if c in ratio]):
        ls = '--' if m.startswith('B7') else (':' if m.startswith('Q-') else '-')
        ax[k_].step(taus, [(ratio[m] <= t).mean() for t in taus], where='post', lw=1.2, ls=ls, color=cmap(2 * (j % 10) + (j >= 10)), label=m)
    ax[k_].set_title(f'{"MinMax" if on == "minmax" else "MinSum-Cost"}: performance profile ({len(W)} instances, S1–S4)', fontsize=8)
    ax[k_].set_xlabel(r'$\tau$ (ratio to the best value found)'); ax[k_].set_ylim(0, 1.02); ax[k_].grid(alpha=.3, lw=.5)
ax[1].legend(fontsize=5.5, frameon=False, loc='lower right', title='dashed: exact (B7), dotted: quota space', title_fontsize=5.5); fig.tight_layout(); fig.savefig('perf_profiles.pdf')
P('\nwrote perf_profiles.pdf'); out.close()
