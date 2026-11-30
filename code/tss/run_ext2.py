"""Driver for the formulation, LNS-ILP, welfare, subject-combination and anytime experiments.
usage: python run_ext2.py <mode> <scenario> <seed_start> <nseeds> <tuned.json> [arg]
modes: b8 (compact vs aggregated big-M ILP), b6 (multi-start TLS), e12 (LNS-ILP, MinSum-Cost, 900 s),
       e15 (lexicographic welfare), e16 <ncomb> (number of subject combinations), f3e6 (min-unfair ILP on the
       2026-rule instances with warm start), anytime (S4 MinSum-Cost trajectories, 300 s per method)"""
import sys, csv, json, time, random, math
from fs import *
import ext2
from ext2 import Model, multistart_tls, lns_ilp, lex_welfare, rank_stats, loads, tls_from

mode, sc, s0, ns, tj = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
arg = sys.argv[6] if len(sys.argv) > 6 else None
SC = {'S1': 100, 'S2': 400, 'S3': 1600, 'S4': 6400}
LIM = {'S1': 120, 'S2': 300, 'S3': 900, 'S4': 900}
OBJ = {'minmax': phi_max, 'cost': phi_cost}
tuned = json.load(open(tj))
out = open(f'{mode}_{sc}{"_c" + arg if arg else ""}_s{s0}.csv', 'w', newline=''); w = csv.writer(out)

def prm(on, meth, I):
    p = dict(tuned[on][meth])
    if p.get('tenure') == 'sqrtH': p['tenure'] = max(1, round(I['m'] ** .5))
    return p

def ss_check(I, M): assert strongly_stable(I, M, [max(a, b) for a, b in zip(I['q'], loads(I, M))])

hdr = {'b8': ['scenario', 'seed', 'objective', 'form', 'nnz', 'build_s', 'status', 'value', 'bound', 'time_s'],
       'b6': ['scenario', 'seed', 'objective', 'method', 'value', 'evals', 'starts', 'time_s', 'tls_value'],
       'e12': ['scenario', 'seed', 'objective', 'method', 'value', 'iterations', 'improved', 'time_s', 'tls_value'],
       'e15': ['scenario', 'seed', 'solution', 'cost', 'matched', 'mean_rank', 'first_choice', 'total_rank', 'status'],
       'e16': ['scenario', 'seed', 'ncomb', 'T', 'k', 'extra_pct', 'objective', 'minsum_value', 'tls_value', 'ilp_value', 'ilp_status', 'ilp_bound', 'ilp_time'],
       'f3e6': ['scenario', 'seed', 'k', 'budget', 'start_unfair', 'unfair', 'extra', 'matched', 'status', 'unfair_lb', 'time_s'],
       'anytime': ['scenario', 'seed', 'method', 't', 'value']}[mode]
w.writerow(hdr)

for seed in range(s0, s0 + ns):
    if mode == 'f3e6':
        from nat26 import gen_nat
        from ext import hybrid_rule, min_unfair_ilp, unfair_count, is_weakly_stable
        I = gen_nat(6400, seed, 'rule2026')
    else:
        I = gen_admission(SC[sc], seed, ncomb=int(arg) if mode == 'e16' else 5)
    s_0 = TA(I).solve(I['q']); k = sum(inc(I, s_0.load))
    if k == 0 and mode not in ('e16',): continue
    if mode == 'b8':
        for on, phi in OBJ.items():
            rt = tls(I, phi); Mw = TA(I).solve(rt['p']).M
            for form in ('compact', 'bigM'):
                t0 = time.time(); md = Model(I, on, form); tb = time.time() - t0
                r = md.solve(md.highs(time_limit=LIM[sc]), warm=Mw)
                if r['M'] is not None: ss_check(I, r['M'])
                w.writerow([sc, seed, on, form, md.nnz, round(tb, 1), r['status'], round(r['obj']) if r['obj'] is not None else '', r['bound'], round(r['time'], 1)])
                del md
            out.flush()
    elif mode == 'b6':
        for on, phi in OBJ.items():
            rt = tls(I, phi)
            t0 = time.time(); r = multistart_tls(I, phi, 10 * rt['evals'], seed); dt = time.time() - t0
            st = TA(I).solve(r['p']); assert phi(I, st.load) == r['obj']; ss_check(I, st.M)
            w.writerow([sc, seed, on, 'B6 multi-start TLS (10x evals)', r['obj'][0], r['evals'], r['starts'], round(dt, 2), rt['obj'][0]])
        out.flush()
    elif mode == 'e12':
        on, phi = 'cost', phi_cost
        rt = tls(I, phi)
        t0 = time.time(); r = lns_ilp(I, phi, on, rt['p'], time_budget=LIM[sc], cluster=20, sub_limit=30, seed=seed); dt = time.time() - t0
        ss_check(I, r['M'])
        w.writerow([sc, seed, on, 'E12 LNS-ILP (start TLS)', r['obj'][0], r['iterations'], r['improved'], round(dt, 1), rt['obj'][0]])
        out.flush()
    elif mode == 'e15':
        from ext import hybrid_rule
        rt = tls(I, phi_cost); Mw = TA(I).solve(rt['p']).M
        r = lex_welfare(I, LIM[sc], warm=Mw)
        Mf = hybrid_rule(I, float('inf'), random.Random(seed))
        for name, M, stt in (('MinSum algorithm (program-proposing)', s_0.M, ''), ('Cost-optimal ILP (any optimum)', r['M_cost'], r['status1']),
                             ('Cost-optimal, then minimum total rank', r['M_lex'], r['status2']), ('B1 flexible quotas (student-proposing)', Mf, '')):
            ss_check(I, M); rs = rank_stats(I, M)
            w.writerow([sc, seed, name, phi_cost(I, loads(I, M))[0], rs['matched'], round(rs['mean_rank'], 4), round(rs['first'], 4), rs['total'], stt])
        out.flush()
    elif mode == 'e16':
        for on, phi in OBJ.items():
            if k == 0:
                w.writerow([sc, seed, arg, I['T'], 0, 0, on, 0, 0, 0, 'no augmentation needed', 0, 0]); continue
            rt = tls(I, phi); Mw = TA(I).solve(rt['p']).M
            res = ilp(I, on, LIM[sc], warm=Mw)
            w.writerow([sc, seed, arg, I['T'], k, 100 * k / sum(I['q']), on, phi(I, s_0.load)[0], rt['obj'][0], round(res['obj']), res['status'], res['bound'], round(res['time'], 1)])
        out.flush()
    elif mode == 'f3e6':
        M0 = hybrid_rule(I, 0, random.Random(seed)); u0 = unfair_count(I, M0)
        for Bud in (0, round(k / 2)):
            r = min_unfair_ilp(I, Bud, 900, warm=M0)
            if r['M'] is None:
                w.writerow(['E6', seed, k, Bud, u0, '', '', '', r['status'], '', round(r['time'], 1)]); continue
            ld = loads(I, r['M']); assert is_weakly_stable(I, r['M'], [max(a, b) for a, b in zip(I['q'], ld)])
            w.writerow(['E6', seed, k, Bud, u0, unfair_count(I, r['M']), sum(max(0, ld[h] - I['q'][h]) for h in range(I['m'])), sum(ld), r['status'], r['unfair_lb'], round(r['time'], 1)])
            out.flush()
    elif mode == 'anytime':
        import meta, ext
        T = float(arg) if arg else 300.0; on, phi = 'cost', phi_cost
        def run_traced(name, fn):
            tr = []; t0 = time.time()
            orig_apply = meta.Searcher.apply
            def apply(self, h, s, v=None):
                orig_apply(self, h, s, v)
                if not tr or self.best[0][0] < tr[-1][1]: tr.append((time.time() - t0, self.best[0][0]))
            orig_acc = ext.QSearch.accept
            def accept(self, v, q2):
                orig_acc(self, v, q2)
                if not tr or self.best[0][0] < tr[-1][1]: tr.append((time.time() - t0, self.best[0][0]))
            meta.Searcher.apply = apply; ext.QSearch.accept = accept
            try: fn(tr, t0)
            finally: meta.Searcher.apply = orig_apply; ext.QSearch.accept = orig_acc
            for t, v in tr: w.writerow([sc, seed, name, round(t, 3), v])
            out.flush()
        start = phi(I, s_0.load)[0]; w.writerow([sc, seed, 'start (MinSum algorithm)', 0, start])
        run_traced('TLS', lambda tr, t0: tls_from(I, phi, I['q'], time_limit=T, trace=tr, t0=t0))
        run_traced('Multi-start TLS', lambda tr, t0: multistart_tls(I, phi, 10 ** 12, seed, time_limit=T, trace=tr))
        run_traced('ILS', lambda tr, t0: meta.ils(I, phi, 10 ** 12, seed=seed, time_limit=T))
        run_traced('Tabu search', lambda tr, t0: meta.tabu(I, phi, 10 ** 12, seed=seed, time_limit=T, **prm(on, 'tabu', I)))
        run_traced('SA', lambda tr, t0: meta.sa(I, phi, 10 ** 12, seed=seed, time_limit=T, **prm(on, 'SA', I)))
        run_traced('Tabu search, quota space', lambda tr, t0: ext.qsearch(I, phi, 10 ** 12, 'tabu', seed, time_limit=T, **prm(on, 'tabu', I)))
        rt = tls(I, phi)
        run_traced('LNS-ILP (after TLS)', lambda tr, t0: lns_ilp(I, phi, on, rt['p'], time_budget=T, cluster=20, sub_limit=30, seed=seed, trace=tr))
    print(mode, sc, seed, 'done', flush=True)
