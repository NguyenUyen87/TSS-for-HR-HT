"""Re-run only the tabu-search rows of an existing E1/E3 quality or E4 scale CSV with a new tuned.json
(used after fixing the sqrt|H| tenure label bug in `run_exp.py tune`, 05/11/2026). Same instances, seeds and budgets:
quality -> 1x and 10x the TLS evaluations recorded in the CSV; scale -> the TLS CPU time recorded in the CSV.
usage: python rerun_tabu.py <quality|scale> <in.csv> <out.csv> <tuned.json> [seed]"""
import sys, json, time
import pandas as pd
from fs import gen_admission, TA, strongly_stable, phi_max, phi_cost
from meta import tabu

SC = {'S1': 100, 'S2': 400, 'S3': 1600, 'S4': 6400, 'S5': 25600, 'S6': 100000}
OBJ = {'minmax': phi_max, 'cost': phi_cost}
kind, src, dst, tj = sys.argv[1:5]
only = int(sys.argv[5]) if len(sys.argv) > 5 else None
d = pd.read_csv(src); tuned = json.load(open(tj))
if only is not None: d = d[d.seed == only].copy()
for (sc, seed), g in d.groupby(['scenario', 'seed'], sort=False):
    I = gen_admission(SC[sc], int(seed))
    for on, phi in OBJ.items():
        x = g[g.objective == on]
        if x.empty: continue
        pt = dict(tuned[on]['tabu'])
        if pt['tenure'] == 'sqrtH': pt['tenure'] = max(1, round(I['m'] ** .5))
        jobs = ([(f'Tabu ({k}x evals)', dict(budget=k * int(x[x.method == 'TLS'].evals.iloc[0]))) for k in (1, 10)] if kind == 'quality'
                else [('Tabu (equal CPU)', dict(budget=10 ** 12, time_limit=float(x.tls_time_s.iloc[0])))])
        for name, kw in jobs:
            t0 = time.time(); r = tabu(I, phi, kw['budget'], seed=int(seed), time_limit=kw.get('time_limit', float('inf')), **pt); dt = time.time() - t0
            st = TA(I).solve(r['p'])
            assert phi(I, st.load) == r['obj'] and strongly_stable(I, st.M, st.qprime())
            idx = x.index[x.method == name]
            assert len(idx) == 1, (sc, seed, on, name)
            d.loc[idx, ['value', 'evals', 'time_s']] = [r['obj'][0], r['evals'], round(dt, 3 if kind == 'quality' else 2)]
    d.to_csv(dst, index=False); print(sc, seed, 'done', flush=True)
d.to_csv(dst, index=False)
