"""
E2: paired tests for the result tables.
Input CSV (long format): instance,scenario,method,objective   (smaller objective = better)
Usage: python stats_tests.py results.csv --ref TLS --rq RQ2 --vs "BT-search" "SA, equal evaluations" "SA, equal CPU time"
Output: wins/ties/losses, exact Wilcoxon p, sign-test p, Holm-adjusted p (within the given family).
"""
import argparse, pandas as pd, numpy as np
from scipy.stats import wilcoxon, binomtest

def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i])); adj[i] = running
    return adj

ap = argparse.ArgumentParser()
ap.add_argument('csv'); ap.add_argument('--ref', required=True); ap.add_argument('--vs', nargs='+', required=True)
ap.add_argument('--rq', default=''); ap.add_argument('--out', default='E2_tests.csv')
a = ap.parse_args()
df = pd.read_csv(a.csv)
wide = df.pivot_table(index=['scenario', 'instance'], columns='method', values='objective')
rows = []
for m in a.vs:
    d = (wide[a.ref] - wide[m]).dropna()          # negative = ref better
    w, t, l = int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())
    nz = d[d != 0]
    p_w = wilcoxon(nz, zero_method='wilcox', method='exact' if len(nz) <= 50 else 'auto').pvalue if len(nz) else 1.0
    p_s = binomtest(w, w + l, 0.5).pvalue if (w + l) else 1.0
    rows.append(dict(rq=a.rq, ref=a.ref, vs=m, wins=w, ties=t, losses=l, p_wilcoxon=p_w, p_sign=p_s))
res = pd.DataFrame(rows)
res['p_wilcoxon_holm'] = holm(res['p_wilcoxon'].values)
res['p_sign_holm'] = holm(res['p_sign'].values)
print(res.to_string(index=False)); res.to_csv(a.out, index=False)
