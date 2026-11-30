"""E13: analytical model for the extra seats as a function of the score granularity g (boundary-tie model, Sect. 5.6 of the article).
For each market (seed, n) we estimate, at g = 1, the density lambda_h (applicants per point) of the applicants that
still compete for program h around its cut-off: residents in the ties t*-2..t*+2 of h (t* = last tie proposed by
the MinSum algorithm) who are not matched to a program they prefer to h. With the same seed the market is identical
for every g (all random draws precede the rounding), so the model predicts, without simulation,
    plan model (Poisson tie at a fixed point): extra(g) = sum_h (lambda_h g - 1 + exp(-lambda_h g)) / 2
    corrected model: TA always proposes the next NON-EMPTY tie, so the boundary tie is X = 1 + Poisson(lambda_h g)
      and, with the free seats U uniform on {1..X}, E[X - U] = lambda_h g / 2 (linear in g at every g);
      P(no SSM) = 1 - prod_h (1 - lambda_h g / 2) ~ 1 - exp(-sum_h lambda_h g / 2)
over the programs that fill their quota; compared with the observed MinSum optimum.
Output: e13_model.csv and e13_model.pdf."""
import sys, math, csv
import numpy as np
from fs import gen_admission, TA, inc

GS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
def E_extra(lam): return (lam - 1 + math.exp(-lam)) / 2

def densities(I, st):
    lam = []
    for h in range(I['m']):
        if st.load[h] < I['q'][h] or st.k[h] == 0: continue          # program does not fill its quota: no cut-off tie
        t = st.k[h] - 1; L = len(I['ties'][h]); w = range(max(0, t - 2), min(L, t + 3))
        cnt = 0
        for tt in w:
            for r in I['ties'][h][tt]:
                cur = st.M[r]
                if cur < 0 or cur == h or I['rrank'][r][cur] > I['rrank'][r][h]: cnt += 1
        lam.append(cnt / len(w))                                       # per tie of width 1 point = per point
    return lam

if __name__ == '__main__':
    out = csv.writer(open('e13_model.csv', 'w', newline=''))
    out.writerow(['n', 'seed', 'g', 'cap', 'observed_extra_pct', 'pred_plan_poisson_pct', 'pred_boundary_tie_pct', 'observed_no_ssm', 'pred_no_ssm', 'n_binding'])
    for n in (100, 400, 1600, 6400):
        for s in range(20 if n < 6400 else 10):
            I1 = gen_admission(n, 40000 + s, g=1.0); st = TA(I1).solve(I1['q']); lam = densities(I1, st); cap = sum(I1['q'])
            for g in GS:
                I = gen_admission(n, 40000 + s, g=g); k = sum(inc(I, TA(I).solve(I['q']).load))
                pred = sum(E_extra(l * g) for l in lam); lin = sum(l * g / 2 for l in lam)
                pno = 1 - math.prod(max(0.0, 1 - l * g / 2) for l in lam)
                out.writerow([n, s, g, cap, 100 * k / cap, 100 * pred / cap, 100 * lin / cap, int(k > 0), pno, len(lam)])
        print('n', n, 'done', flush=True)

    import pandas as pd, matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    d = pd.read_csv('e13_model.csv'); a = d.groupby(['n', 'g']).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7)); col = ['#1f77d4', '#e8603c', '#1aa874', '#eba000']
    for i, n in enumerate(sorted(a.n.unique())):
        x = a[a.n == n]
        ax[0].plot(x.g, x.observed_extra_pct, 'o', color=col[i], ms=4, label=f'observed, $n={n}$')
        ax[0].plot(x.g, x.pred_boundary_tie_pct, '-', color=col[i], lw=1.2)
        ax[1].plot(x.g, 100 * x.observed_no_ssm, 'o', color=col[i], ms=4)
        ax[1].plot(x.g, 100 * x.pred_no_ssm, '-', color=col[i], lw=1.2)
    x = a[a.n == 6400]; ax[0].plot(x.g, x.pred_plan_poisson_pct, ':', color='grey', lw=1.2, label='Poisson tie at a fixed point')
    for x_, t in zip(ax, ('Extra seats (% of capacity): points observed, lines model', 'Instances without SSM (%)')):
        x_.set_xscale('log'); x_.set_xticks(GS); x_.set_xticklabels([f'{v:g}' for v in GS]); x_.minorticks_off()
        x_.set_xlabel('score granularity $g$'); x_.set_title(t, fontsize=8.5); x_.grid(alpha=.3, lw=.6)
    ax[0].set_yscale('log'); ax[0].legend(fontsize=6.5, frameon=False); fig.tight_layout(); fig.savefig('e13_model.pdf'); print('wrote e13_model.pdf')
