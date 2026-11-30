import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '../../code/tss')
from fs import gen_admission, TA, inc
from concurrent.futures import ProcessPoolExecutor
Q = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('../rerun_2026-11-04/tabu_fix/E1E3_quality_S*.csv')) + sorted(glob.glob('../ext_2026-11-09/E1E3_quality_S4_s*.csv'))])
SEEDS = {'S1': (100, 30), 'S2': (400, 30), 'S3': (1600, 20), 'S4': (6400, 30)}
LIM = {'S1': '120 s', 'S2': '300 s', 'S3': '900 s', 'S4': '900 s'}
def stats(args):
    n, s, kw = args; I = gen_admission(n, s, **kw); k = sum(inc(I, TA(I).solve(I['q']).load)); return n, s, sum(I['q']), I['T'], k
if __name__ == '__main__':
    with ProcessPoolExecutor(8) as ex:
        print('=== Table 2 (same instances as Tables 3-4) ===')
        for sc, (n, ns) in SEEDS.items():
            r = list(ex.map(stats, [(n, s, {}) for s in range(7000, 7000 + ns)]))
            cap = np.array([x[2] for x in r]); T = np.array([x[3] for x in r]); k = np.array([x[4] for x in r])
            q = Q[(Q.scenario == sc) & (Q.method == 'TLS')]
            mm = q[q.objective == 'minmax']; c = q[q.objective == 'cost']
            opt = Q[(Q.scenario == sc) & (Q.objective == 'minmax') & (Q.method == 'ILP (warm, limit)') & (Q.lb_status == 'Optimal')].value
            print(f"{sc} & {n} & {n // 20} & \\repro{{{cap.mean():.0f}}} & \\repro{{{T.mean():.1f}}} & \\repro{{{ns}}} & \\repro{{{(k > 0).sum()}}} & \\repro{{{(100 * k / cap).mean():.1f}}} & "
                  f"\\repro{{{int(opt.min())}--{int(opt.max())}}} & {LIM[sc]} & \\repro{{{(mm.lb_status == 'Optimal').sum()}/{len(mm)} \\ {(c.lb_status == 'Optimal').sum()}/{len(c)}}}\\\\")
        print('\n=== Table 8 (sensitivity; seeds 50000+, 20 per size, 10 for n=6400) ===')
        VAR = [('Base ($|\\mathcal{H}|=n/20$, 3--6 choices)', {}), ('Fixed $|\\mathcal{H}|=20$', {'H': 20}), ('Long lists (10--15 choices)', {'lmin': 10, 'lmax': 15}),
               ('Narrower scores (spread 2.4)', {'spread': 2.4}), ('Wider scores (spread 4.0)', {'spread': 4.0})]
        for name, kw in VAR:
            cells = []
            for g in (0.05, 0.25, 1.0):
                means = []
                for n in (100, 400, 1600, 6400):
                    r = list(ex.map(stats, [(n, s, dict(kw, g=g)) for s in range(50000, 50000 + (20 if n < 6400 else 10))]))
                    means.append(np.mean([100 * x[4] / x[2] for x in r]))
                cells.append(f'\\repro{{{min(means):.1f}--{max(means):.1f}}}')
            print(name + ' & ' + ' & '.join(cells) + r'\\', flush=True)
