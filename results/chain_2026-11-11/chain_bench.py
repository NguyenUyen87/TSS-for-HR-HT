import sys, csv
sys.path.insert(0, '../../code/tss')
from concurrent.futures import ProcessPoolExecutor
def job(a):
    from fs import gen_admission, TA, tls, phi_max, phi_cost
    from ext2 import Model
    sc, n, seed, on, lim = a; I = gen_admission(n, seed); phi = phi_max if on == 'minmax' else phi_cost
    Mw = TA(I).solve(tls(I, phi)['p']).M; out = []
    for f in ('compact', 'chain'):
        md = Model(I, on, f); r = md.solve(md.highs(time_limit=lim), warm=Mw)
        out.append([sc, seed, on, f, md.nnz, r['status'], round(r['obj']) if r['obj'] is not None else '', round(r['time'], 1)])
    return out
if __name__ == '__main__':
    jobs = [('S2', 400, s, on, 300) for s in range(7000, 7010) for on in ('minmax', 'cost')] + [('S3', 1600, s, on, 900) for s in range(7000, 7005) for on in ('minmax', 'cost')]
    w = csv.writer(open('chain_bench.csv', 'w', newline='')); w.writerow(['scenario', 'seed', 'objective', 'form', 'nnz', 'status', 'value', 'time_s'])
    with ProcessPoolExecutor(8) as ex:
        for rows in ex.map(job, jobs):
            w.writerows(rows); print(rows, flush=True)
