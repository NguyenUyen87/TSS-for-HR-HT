import sys, csv, time
from fs import *
scen = {'S1': (100, 30, 60), 'S2': (400, 30, 120), 'S3': (1600, 10, 300), 'S4': (6400, 3, 600)}
name = sys.argv[1]; n, seeds, lim = scen[name]; PS = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else seeds
out = open(f'ladder_{name}_ps{PS:g}.csv', 'w', newline=''); w = csv.writer(out)
w.writerow(['scen','seed','n','H','cap','T','k','extra_pct','ranjan_mm','tls_mm','ilp_mm','ilp_mm_status','ilp_mm_bound','ilp_mm_t',
            'ranjan_cost','tls_cost','ilp_cost','ilp_cost_status','ilp_cost_bound','ilp_cost_t','tls_cost_time','tls_cost_evals','tls_mm_time'])
for seed in range(seeds):
    I = gen_admission(n, 7000 + seed, pscale=PS)
    s0 = TA(I).solve(I['q']); a0 = inc(I, s0.load); k = sum(a0)
    t0 = time.time(); rm = tls(I, phi_max); tm = time.time() - t0
    t0 = time.time(); rc = tls(I, phi_cost); tc = time.time() - t0
    for r_ in (rm, rc): assert strongly_stable(I, r_['M'], [max(x, y) for x, y in zip(I['q'], r_['load'])])
    if k == 0:
        w.writerow([name, seed, n, I['m'], sum(I['q']), I['T'], 0, 0] + ['']*15); out.flush(); continue
    best_warm_mm = rm['M']; best_warm_c = rc['M']
    im = ilp(I, 'minmax', lim, warm=best_warm_mm); ic = ilp(I, 'cost', lim, warm=best_warm_c)
    for res in (im, ic):
        ld = [0]*I['m']
        for h in res['M']:
            if h >= 0: ld[h] += 1
        assert strongly_stable(I, res['M'], [max(x, y) for x, y in zip(I['q'], ld)]), 'ILP solution not SS'
    w.writerow([name, seed, n, I['m'], sum(I['q']), I['T'], k, 100*k/sum(I['q']), max(a0), rm['obj'][0], round(im['obj']), im['status'], im['bound'], round(im['time'],1),
                phi_cost(I, s0.load)[0], rc['obj'][0], round(ic['obj']), ic['status'], ic['bound'], round(ic['time'],1), round(tc,2), rc['evals'], round(tm,2)])
    out.flush(); print(name, seed, 'done', flush=True)
