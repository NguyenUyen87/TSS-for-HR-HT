import csv
from fs import *
w = csv.writer(open('granularity.csv', 'w', newline='')); w.writerow(['pscale', 'g', 'n', 'seed', 'T', 'k', 'cap', 'extra_pct', 'no_ssm'])
for ps in (1, 100):
    for g in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        for n in (100, 400, 1600, 6400):
            for s in range(20 if n < 6400 else 10):
                I = gen_admission(n, 40000 + s, g=g, pscale=ps); k = sum(inc(I, TA(I).solve(I['q']).load))
                w.writerow([ps, g, n, s, I['T'], k, sum(I['q']), 100 * k / sum(I['q']), int(k > 0)])
    print('pscale', ps, 'done', flush=True)
