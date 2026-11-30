"""Draw Fig. 1 (score granularity) as a vector PDF.
Input: either per-instance raw results (columns g,n,no_ssm,extra_pct; no_ssm in {0,1})
       or aggregated values (columns n,g,no_ssm_pct,extra_pct), e.g. results/fig1_granularity_digitized.csv.
Usage (from the package root): python code/tools/plot_granularity.py results/fig1_granularity_digitized.csv paper/figures/fig_granularity.pdf"""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
d = pd.read_csv(sys.argv[1], comment='#'); out = sys.argv[2]
if 'no_ssm_pct' in d:
    agg = d.rename(columns={'no_ssm_pct': 'no_ssm', 'extra_pct': 'extra'})
else:
    agg = d.groupby(['n', 'g']).agg(no_ssm=('no_ssm', 'mean'), extra=('extra_pct', 'mean')).reset_index()
    agg['no_ssm'] *= 100
style = [('#1f77d4', 'o'), ('#e8603c', 's'), ('#1aa874', '^'), ('#eba000', 'D')]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for i, n in enumerate(sorted(agg.n.unique())):
    a = agg[agg.n == n].sort_values('g'); c, m = style[i % 4]; lab = f'S{i + 1} ($n={n}$)'
    for k, col in enumerate(('no_ssm', 'extra')):
        ax[k].plot(a.g, a[col], marker=m, color=c, lw=1.6, ms=5, label=lab, zorder=3 + i)
gs = sorted(agg.g.unique())
for x, t in zip(ax, ('Instances without a strongly stable matching (%)', 'Extra seats (MinSum), % of capacity')):
    x.set_xscale('log'); x.set_xticks(gs); x.set_xticklabels([f'{v:g}' for v in gs]); x.minorticks_off()
    x.set_xlabel('score granularity $g$ (points)'); x.set_title(t, fontsize=9); x.grid(alpha=.3, lw=.6)
ax[0].set_ylim(0, 105); ax[1].set_ylim(0, None); ax[1].legend(fontsize=7.5, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(out); print('wrote', out)
