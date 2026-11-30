"""Checks that the code implements Algorithms 1-4 of the article as stated and reproduces the stored results.  usage: python test_algorithms.py [path/to/results] [nseeds]
  1. Running example (Example 2) and its trace table: p = q gives phi_max = (2,1,2); the move
     p(h1) <- 2, evaluated by EvalRaise, proposes one tie, moves one resident and gives (1,2,2).
  2. Algorithm 1 is order independent (Theorem 3): random initial worklist orders give the same state.
  3. EvalRaise (Algorithm 3) equals a run from scratch and leaves the state unchanged (Proposition 4).
  4. TLS (Algorithm 4) returns the same solution with incremental and with scratch evaluation.
  5. If a results folder is given: TLS, TLS-T, greedy, SA, tabu search and ILS reproduce the stored raw
     results of S1 and S2 (value and number of evaluations) exactly."""
import sys, os, csv, random
from fs import gen_admission, make_inst, TA, inc, tls, eval_raise, phi_max, phi_cost, strongly_stable
from meta import tls_t, greedy, sa, tabu, ils

# ---------------------------------------------------------------- 1. running example
def running_example():
    # residents r1..r5 = 0..4, hospitals h1..h8 = 0..7 (Table 3 of the article)
    rlist = [[1, 2], [0, 7], [0, 3], [3, 5], [3, 6, 4]]
    ties = [[[1], [2]], [[0]], [[0]], [[4, 2, 3]], [[4]], [[3]], [[4]], [[1]]]
    return make_inst(rlist, ties, [1] * 8)

I = running_example()
st = TA(I).solve(I['q'])
assert st.qprime() == [1, 1, 1, 3, 1, 1, 1, 1] and phi_max(I, st.load) == (2, 1, 2)
st.log = []; st.p[0] = 2; st.run([0]); log = st.log
assert [e[0] for e in log] == [0, 1], log            # one tie proposed, one resident moved: |E_Delta| = 1
assert st.M == [1, 0, 0, 3, 3] and phi_max(I, st.load) == (1, 2, 2)
assert strongly_stable(I, st.M, st.qprime())
st.undo(); st.p[0] = 1
assert phi_max(I, st.load) == (2, 1, 2)
r = tls(I, phi_max)
assert r['obj'] == (1, 2, 2) and r['p'] == [2, 1, 1, 1, 1, 1, 1, 1]
print('1. running example and trace: ok')

# ---------------------------------------------------------------- 2.-4. structural checks
rng = random.Random(1)
n_inst = 0
for n, seed in [(100, s) for s in range(7000, 7010)] + [(400, s) for s in range(7000, 7005)]:
    I = gen_admission(n, seed); m = I['m']; n_inst += 1
    for _ in range(5):                                # random thresholds p >= q
        p = [q + rng.randint(0, 3) for q in I['q']]
        ref = TA(I).solve(p)
        for _ in range(3):                            # 2. random processing orders
            st = TA(I); st.p = list(p); order = list(range(m)); rng.shuffle(order); st.run(order)
            assert st.k == ref.k and st.M == ref.M and st.load == ref.load
        for phi in (phi_max, phi_cost):               # 3. EvalRaise
            for h in rng.sample(range(m), min(m, 5)):
                if ref.k[h] >= len(I['ties'][h]): continue
                s = rng.randint(1, 3); before = (list(ref.k), list(ref.M), list(ref.load), list(ref.p))
                v = eval_raise(I, ref, h, s, phi)
                p2 = list(p); p2[h] += s
                assert v == phi(I, TA(I).solve(p2).load)
                assert (ref.k, ref.M, ref.load, ref.p) == before
    for phi in (phi_max, phi_cost):                   # 4. TLS incremental = scratch
        a, b = tls(I, phi), tls(I, phi, incremental=False)
        assert a['p'] == b['p'] and a['M'] == b['M'] and a['obj'] == b['obj']
print(f'2.-4. order independence, EvalRaise, TLS incremental = scratch on {n_inst} instances: ok')

# ---------------------------------------------------------------- 5. regression against stored raw results
if len(sys.argv) > 1:
    res = sys.argv[1]; ns = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    TUNED = {'minmax': dict(SA=dict(accept0=0.5, alpha=0.99), tabu=dict(tenure=20, sample=0.25)),
             'cost': dict(SA=dict(accept0=0.2, alpha=0.95), tabu=dict(tenure='sqrtH', sample=0.25))}
    def load(path):
        return {(r['seed'], r['objective'], r['method']): (float(r['value']), float(r['evals'] or 'nan'))
                for r in csv.DictReader(open(path))}
    total = 0
    for sc, n in (('S1', 100), ('S2', 400)):
        ref = load(os.path.join(res, 'rerun_2026-11-04', f'quality_{sc}', f'E1E3_quality_{sc}.csv'))
        tab = load(os.path.join(res, 'rerun_2026-11-04', 'tabu_fix', f'E1E3_quality_{sc}.csv'))
        for seed in range(7000, 7000 + ns):
            I = gen_admission(n, seed)
            if sum(inc(I, TA(I).solve(I['q']).load)) == 0: continue
            for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
                rt = tls(I, phi); B = rt['evals']; pt = dict(TUNED[on]['tabu'])
                if pt['tenure'] == 'sqrtH': pt['tenure'] = max(1, round(I['m'] ** .5))
                runs = [('TLS', rt, ref), ('TLS-T', tls_t(I, phi), ref), ('Greedy', greedy(I, phi, seed), ref),
                        ('ILS (10x evals)', ils(I, phi, 10 * B, seed=seed), ref)]
                for k in (1, 10):
                    runs += [(f'SA tuned ({k}x evals)', sa(I, phi, k * B, seed=seed, **TUNED[on]['SA']), ref),
                             (f'Tabu ({k}x evals)', tabu(I, phi, k * B, seed=seed, **pt), tab)]
                for name, r, d in runs:
                    assert d[str(seed), on, name] == (float(r['obj'][0]), float(r['evals'])), (sc, seed, on, name)
                    total += 1
    print(f'5. {total} stored heuristic results of S1-S2 reproduced exactly: ok')
