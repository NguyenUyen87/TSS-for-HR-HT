"""Claim-by-claim verification on admission-model instances (not toy instances).
Every test reports (#checked, #violations). A negative control shows that the checker can fail."""
import random, sys, json, time
from fs import *

def ta_order(I, p, rng):
    """Algorithm 1 with a uniformly random choice of the next eligible hospital (plain lists, no shortcuts)."""
    m = I['m']; ties, rr = I['ties'], I['rrank']
    k = [0] * m; M = [-1] * I['n']; load = [0] * m
    while True:
        elig = [h for h in range(m) if load[h] < p[h] and k[h] < len(ties[h])]
        if not elig: return k, M, load
        h = rng.choice(elig); B = ties[h][k[h]]; k[h] += 1
        for r in B:
            c = M[r]
            if c < 0 or rr[r][h] < rr[r][c]:
                if c >= 0: load[c] -= 1
                M[r] = h; load[h] += 1

R = {}
def rec(name, ok):
    a = R.setdefault(name, [0, 0]); a[0] += 1; a[1] += (not ok)

rng = random.Random(12345)
insts = []
for n in (100, 400, 1600):
    for g in (0.05, 0.25, 1.0):
        for ps in (1, 100):
            for s in range(4):
                insts.append(gen_admission(n, 20000 + s, g=g, pscale=ps))
print('instances:', len(insts), flush=True)

for I in insts:
    m = I['m']; q = I['q']
    for _ in range(5):
        p = [q[h] + rng.randint(0, 4) for h in range(m)]
        st = TA(I).solve(p)
        # Lemma 1: stability for arbitrary p
        rec('L1 stability, random p', strongly_stable(I, st.M, st.qprime()))
        # Theorem 3: order independence (3 random orders)
        for _ in range(3):
            k2, M2, _ = ta_order(I, p, rng)
            rec('T3 order independence', k2 == st.k and M2 == st.M)
        # Theorem 3: monotone in p ; Prop. 4: warm start exact
        p2 = [p[h] + (rng.randint(1, 3) if rng.random() < 0.3 else 0) for h in range(m)]
        st2 = TA(I).solve(p2)
        rec('T3 monotonicity k*(p)<=k*(p\')', all(a <= b for a, b in zip(st.k, st2.k)))
        w = TA(I); w.k, w.M, w.load, w.p = list(st.k), list(st.M), list(st.load), list(p2); w.run(range(m))
        rec('P4 incremental = scratch', w.k == st2.k and w.M == st2.M)
    # Prop. 7: bounds of the MinSum algorithm
    s0 = TA(I).solve(q); a0 = inc(I, s0.load)
    if sum(a0) > 0:
        rec('P7a max increase <= T-1', max(a0) <= I['T'] - 1)
    # negative control: random tie-breaking + DA (weakly stable) must fail strong stability when no SSM exists
    if sum(a0) > 0:
        strict = [[[r] for B in T_ for r in rng.sample(B, len(B))] for T_ in I['ties']]
        J = dict(I, ties=strict); sj = TA(J).solve(q)
        rec('NEG weakly stable matching flagged as not SS', not strongly_stable(I, sj.M, q))

# Theorem 5 on optimal augmentations from the ILP (MinMax and MinSum-Cost), and Prop. 7(b)
for n, seeds in ((100, 15), (400, 15), (1600, 5)):
    for s in range(seeds):
        I = gen_admission(n, 30000 + s); q = I['q']; s0 = TA(I).solve(q)
        if sum(inc(I, s0.load)) == 0: continue
        for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
            res = ilp(I, on, 300)
            if res['status'] != 'Optimal': continue
            ld = [0] * I['m']
            for h in res['M']:
                if h >= 0: ld[h] += 1
            qstar = [max(a, b) for a, b in zip(q, ld)]
            st = TA(I).solve(qstar)
            rec('T5 TA(q*) <= q* for ILP optimum', all(a <= b for a, b in zip(st.qprime(), qstar)))
            rec('T5 TA(q*) attains the optimum', phi(I, st.load)[0] == round(res['obj']))
            if on == 'cost':
                rec('P7b cost(MinSum alg) <= cmax/cmin * OPT', phi_cost(I, s0.load)[0] <= max(I['cost']) / min(I['cost']) * res['obj'] + 1e-9)
        print('T5', n, s, flush=True)

for k, (c, v) in R.items(): print(f'{k:50s} checked={c:6d} violations={v}')
json.dump(R, open('verify_results.json', 'w'), indent=1)
