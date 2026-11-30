"""Sensitivity of E6 to the interpolation of the published percentile table: repeated consecutive percentile values
create point masses (about 1% of applicants per repeat) under linear interpolation. 'smoothed' keeps one point per run of
equal values, placed at the mid percentile of the run, so the score distribution has no artificial atoms."""
import numpy as np, nat26
from fs import TA, inc
from e13_model import densities
orig = dict(nat26.QF); sm = {}
for c, (p, y) in orig.items():
    pm, ym = [], []
    i = 0
    while i < len(y):
        j = i
        while j + 1 < len(y) and y[j + 1] == y[i]: j += 1
        pm.append((p[i] + p[j]) / 2); ym.append(y[i]); i = j + 1
    sm[c] = (np.array(pm), np.array(ym))
print('table      variant    extra%  (E13 predicted%)')
for name, QF in (('published', orig), ('smoothed', sm)):
    nat26.QF.clear(); nat26.QF.update(QF)
    for var, g in (('g0.01', 0.01), ('rule2026', 0.05), ('g0.25', 0.25)):
        ex, pr = [], []
        for seed in range(8000, 8005):
            I = nat26.gen_nat(6400, seed, var); cap = sum(I['q']); ex.append(100 * sum(inc(I, TA(I).solve(I['q']).load)) / cap)
            I1 = nat26.gen_nat(6400, seed, 'g1.0'); st = TA(I1).solve(I1['q'])
            pr.append(100 * sum(l * g / 2 for l in densities(I1, st)) / sum(I1['q']))
        print(f'{name:10s} {var:9s} {np.mean(ex):6.2f}  ({np.mean(pr):.2f})', flush=True)
