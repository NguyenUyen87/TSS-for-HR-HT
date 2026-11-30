"""Summaries not covered by analyze.py: Table 2 (ladder), Table 8 (nat26 / E6, E8 on E6 instances), Fig. 1 (gran.csv).
Run from results/rerun_2026-11-04:  ../../.venv/bin/python summarize_extra.py"""
import glob, os, numpy as np, pandas as pd

print('=== Table 2 (ladder) ===')
for f in sorted(glob.glob('ladder_*/ladder_*.csv')):
    if os.path.getsize(f) < 300: continue
    d = pd.read_csv(f); x = d[d.k > 0]
    print(f"{d.scen.iloc[0]}: n={d.n.iloc[0]} H={d.H.iloc[0]} cap={d.cap.mean():.0f} T={d['T'].mean():.1f} seeds={len(d)} noSSM={len(x)} "
          f"extra%={d.extra_pct.mean():.2f} OPT(MinMax)={x.ilp_mm.min()}-{x.ilp_mm.max()} "
          f"MM opt {(x.ilp_mm_status == 'Optimal').sum()}/{len(x)}  C opt {(x.ilp_cost_status == 'Optimal').sum()}/{len(x)}")

print('\n=== Table 8 (E6, national-calibrated 2026) ===')
for v in ('rule2026', 'prio_heavy', 'g0.01', 'g0.25'):
    f = f'nat26_{v}/N26_e6_{v}_n6400.csv'
    if not os.path.exists(f): continue
    d = pd.read_csv(f)
    mm = d[d.objective == 'minmax'].pivot_table(index='seed', columns='method', values='value', aggfunc='first')
    c = d[d.objective == 'cost'].pivot_table(index='seed', columns='method', values='value', aggfunc='first')
    st = d[d.objective == 'cost'].groupby('seed').ilp_status.first()
    red = 100 * (1 - c['TLS'] / c['MinSum alg.'])
    impr_c = (c['ILP'] < c[['TLS', 'TLS-T']].min(axis=1)).sum(); impr_m = (mm['ILP'] < mm[['TLS', 'TLS-T']].min(axis=1)).sum()
    lbc = d[(d.objective == 'cost')].groupby('seed').lb.first()
    print(f"{v:11s} seeds={d.seed.nunique()} offgrid%={100 * d.offgrid.mean():.1f} extra%={d.extra_pct.mean():.2f} "
          f"MinMax MinSum/TLS={mm['MinSum alg.'].mean():.1f}/{mm['TLS'].mean():.1f} (ILP {mm['ILP'].mean():.1f}) "
          f"costred%={red.mean():.1f} [{red.min():.1f},{red.max():.1f}] ILPimpr cost {impr_c}/{len(c)} mm {impr_m}/{len(mm)} "
          f"cost gap TLS->LB %={100 * ((c['TLS'] - lbc) / lbc).mean():.1f} ILP status={dict(st.value_counts())}")
    e8 = pd.read_csv(f'nat26_{v}/N26_e8_{v}_n6400.csv')
    print('   ', e8.groupby('rule', sort=False)[['matched', 'filled_pct', 'unfair', 'empty_seat', 'extra_seats']].mean().round(1).to_dict('index'))

print('\n=== Fig. 1 (gran.csv, pscale=1) ===')
if os.path.exists('gran/granularity.csv'):
    g = pd.read_csv('gran/granularity.csv')
    for ps in sorted(g.pscale.unique()):
        a = g[g.pscale == ps].groupby(['g', 'n']).agg(no_ssm=('no_ssm', 'mean'), extra=('extra_pct', 'mean')).reset_index()
        print(f'pscale={ps}'); print((a.pivot(index='g', columns='n', values='extra')).round(2).to_string())
        print((100 * a.pivot(index='g', columns='n', values='no_ssm')).round(0).to_string())
