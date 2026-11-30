import time
from fs import *
from ext2 import *
from ext import hybrid_rule
import random
bad = []
for n, seeds in ((100, range(7000, 7004)), (400, range(7000, 7003))):
    for seed in seeds:
        I = gen_admission(n, seed)
        if sum(inc(I, TA(I).solve(I['q']).load)) == 0: continue
        for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
            ref = ilp(I, on, 120)
            md = Model(I, on); r = md.solve(md.highs(time_limit=120))
            if round(r['obj']) != round(ref['obj']): bad.append(('model != fs.ilp', n, seed, on))
            lc = lp_bound(I, on, 'compact'); lb = lp_bound(I, on, 'bigM')
            if lb['lp'] > lc['lp'] + 1e-6 or lc['lp'] > ref['obj'] + 1e-6: bad.append(('LP order', n, seed, on, lc['lp'], lb['lp']))
            mb = Model(I, on, 'bigM'); rb = mb.solve(mb.highs(time_limit=120))
            if round(rb['obj']) != round(ref['obj']): bad.append(('bigM ILP != ILP', n, seed, on))
            a = tls_from(I, phi, I['q']); b = tls(I, phi)
            if a['obj'] != b['obj'] or a['p'] != b['p']: bad.append(('tls_from != tls', n, seed, on))
            lr = lp_rounding(I, phi, on); ms = multistart_tls(I, phi, 10 * b['evals'], seed)
            if lr['repaired'] < round(ref['obj']) or ms['obj'][0] < round(ref['obj']) or ms['obj'] > b['obj']: bad.append(('B4/B6', n, seed, on))
            ln = lns_ilp(I, phi, on, b['p'], time_budget=20, sub_limit=5, seed=seed)
            if ln['obj'][0] < round(ref['obj']) or ln['obj'] > b['obj']: bad.append(('LNS', n, seed, on))
            print(n, seed, on, 'OPT', round(ref['obj']), 'LP', round(lc['lp'], 2), 'LPbigM', round(lb['lp'], 2), 'nnz', lc['nnz'], lb['nnz'],
                  'TLS', b['obj'][0], 'B4', lr['repaired'], 'B6', ms['obj'][0], 'LNS', ln['obj'][0], flush=True)
        w = lex_welfare(I, 60)
        if w and (phi_cost(I, loads(I, w['M_lex']))[0] != w['cost'] or rank_stats(I, w['M_lex'])['total'] > rank_stats(I, w['M_cost'])['total']
                  or not strongly_stable(I, w['M_lex'], [max(a, b) for a, b in zip(I['q'], loads(I, w['M_lex']))])): bad.append(('lex', n, seed))
print('PROBLEMS:', bad)
