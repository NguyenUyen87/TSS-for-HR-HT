"""Tables and paired statistical tests for the quality experiments."""
import glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon, PermutationMethod

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(p) - i) * p[j])); adj[j] = run
    return adj

def boot(x, B=5000, rng=np.random.default_rng(0)):
    x = np.asarray(x, float)
    if len(x) == 0: return (np.nan, np.nan)
    m = rng.choice(x, size=(B, len(x))).mean(1); return np.percentile(m, [2.5, 97.5])

def ptest(d):
    nz = d[d != 0]
    if len(nz) == 0: return 1.0, 1.0
    w, l = (nz < 0).sum(), (nz > 0).sum()
    ps = binomtest(int(w), int(w + l)).pvalue
    pw = wilcoxon(nz, method=PermutationMethod(n_resamples=20000, rng=0)).pvalue if len(nz) > 1 else 1.0
    return pw, ps

q = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('E1E3_quality_*.csv'))])
q['value'] = q['value'].astype(float)
print('=== Quality tables (instances without SSM) ===')
for on in ('minmax', 'cost'):
    print(f'\n--- {on}: ' + ('mean excess over LB [95% CI], %LB' if on == 'minmax' else 'mean gap % to LB [95% CI], %LB'))
    d = q[q.objective == on]
    meths = list(dict.fromkeys(d.method))
    for sc in sorted(d.scenario.unique()):
        ds = d[d.scenario == sc]; nsolved = ds[ds.method == 'MinSum alg.'].lb_status.eq('Optimal').sum(); ninst = ds.seed.nunique()
        print(f'{sc} ({ninst} inst., ILP optimal on {nsolved})')
        for m in meths:
            x = ds[ds.method == m]
            v = (x.value - x.lb) if on == 'minmax' else 100 * (x.value - x.lb) / x.lb
            lo, hi = boot(v)
            print(f'   {m:24s} {v.mean():7.2f} [{lo:6.2f},{hi:6.2f}]  %LB={100 * np.mean(x.value <= x.lb):5.1f}')

print('\n=== E2: paired tests (smaller is better), Holm within each objective ===')
rows = []
for on in ('minmax', 'cost'):
    d = q[q.objective == on].pivot_table(index=['scenario', 'seed'], columns='method', values='value')
    fam = []
    for ref, vs in [('TLS', 'Greedy'), ('TLS', 'SA tuned (1x evals)'), ('TLS', 'Tabu (1x evals)'), ('TLS', 'SA tuned (10x evals)'),
                    ('TLS', 'Tabu (10x evals)'), ('TLS', 'ILS (10x evals)'), ('TLS', 'TLS-T'), ('TLS', 'MinSum alg.')]:
        dd = (d[ref] - d[vs]).dropna().values
        pw, ps = ptest(dd)
        fam.append(dict(objective=on, ref=ref, vs=vs, wins=int((dd < 0).sum()), ties=int((dd == 0).sum()), losses=int((dd > 0).sum()), p_wilcoxon_perm=pw, p_sign=ps))
    f = pd.DataFrame(fam); f['p_wilcoxon_holm'] = holm(f.p_wilcoxon_perm); f['p_sign_holm'] = holm(f.p_sign); rows.append(f)
E2 = pd.concat(rows); E2.to_csv('E2_tests.csv', index=False)
print(E2.to_string(index=False, float_format=lambda x: f'{x:.3g}'))

for f in sorted(glob.glob('E4_scale_*.csv')):
    s = pd.read_csv(f); print(f'\n=== {f}: mean over {s.seed.nunique()} seeds ===')
    for on in ('minmax', 'cost'):
        x = s[s.objective == on]
        best = x.groupby('seed').value.min().rename('best'); x = x.join(best, on='seed')
        g = x.groupby('method', sort=False).agg(value=('value', 'mean'), lb=('lb', 'mean'), vs_best=('value', lambda v: 0),
                                                time_s=('time_s', 'mean'), evals=('evals', 'mean'))
        g['gap_lb_%'] = 100 * (x.groupby('method', sort=False).value.mean() - g.lb) / g.lb
        g['above_best_%'] = 100 * (x.groupby('method', sort=False).apply(lambda t: ((t.value - t.best) / t.best).mean(), include_groups=False))
        print(on); print(g.drop(columns='vs_best').to_string(float_format=lambda v: f'{v:.2f}'))

if glob.glob('E5_incremental.csv'):
    e = pd.read_csv('E5_incremental.csv'); print('\n=== E5 ===')
    print(e.groupby(['scenario', 'mode']).agg(evals=('n_evaluations', 'mean'), ms=('mean_eval_ms', 'mean'), tls_s=('total_tls_s', 'mean')).to_string(float_format=lambda v: f'{v:.3f}'))
    print('same solution:', e[e['mode'] == 'scratch'].same_solution.tolist())
for f in sorted(glob.glob('E7_delta_*.csv')):
    t = pd.read_csv(f); print(f'\n=== {f} ===')
    t['ok'] = t.matched.notna()
    print(t.groupby('delta', sort=False).agg(n=('seed', 'size'), feasible=('ok', 'sum'), capacity=('capacity', 'mean'), matched=('matched', 'mean'),
          moved=('seats_moved', 'mean'), changed=('programs_changed', 'mean'), maxchg=('max_change', 'max'), orig=('orig_complaints', 'mean'),
          optimal=('ilp_status', lambda s: (s == 'Optimal/Optimal').sum()), time=('time_s', 'mean')).to_string(float_format=lambda v: f'{v:.2f}'))
