"""E13 forecast for the national-calibrated 2026 instances: estimate lambda_h on the g = 1 version of each market
(same seed = same applicants, lists and raw scores), then predict extra seats for g = 0.01, 0.05 (= the 0.05 grid of
the 2026 rule) and 0.25 with extra = sum_h lambda_h g / 2; compare with the E6 simulations (MinSum optimum)."""
import math
from fs import TA, inc
from nat26 import gen_nat
from e13_model import densities
print('seed  g     observed%  predicted%')
rows = []
for seed in range(8000, 8005):
    I1 = gen_nat(6400, seed, 'g1.0'); st = TA(I1).solve(I1['q']); lam = densities(I1, st); cap = sum(I1['q'])
    for var, g in (('g0.01', 0.01), ('rule2026', 0.05), ('g0.25', 0.25)):
        I = gen_nat(6400, seed, var); k = sum(inc(I, TA(I).solve(I['q']).load))
        pred = 100 * sum(l * g / 2 for l in lam) / cap; rows.append((var, 100 * k / cap, pred))
        print(seed, var.ljust(9), f'{100 * k / cap:6.2f}   {pred:6.2f}', flush=True)
for var in ('g0.01', 'rule2026', 'g0.25'):
    o = [r[1] for r in rows if r[0] == var]; p = [r[2] for r in rows if r[0] == var]
    print('MEAN', var, f'observed {sum(o) / len(o):.2f}  predicted {sum(p) / len(p):.2f}')
