"""
Checks of the structural results:
 (1) Order independence: TA(G,q,p) returns the same matching for every processing order.
 (2) Monotonicity: p <= p' implies k*(p) <= k*(p') (number of ties proposed per hospital).
 (3) Incremental evaluation: TA(G,q,p') warm-started from the final state of TA(G,q,p) (p <= p')
     returns exactly TA(G,q,p') computed from scratch.
 (4) Lemma 1: every output is strongly stable under q' = max(q, |M|).
HR-HT: residents strict lists, hospitals lists with ties.
"""
import random, time
from collections import deque

def gen(rng, n, m, tie_p=0.6, lmin=2, lmax=4):
    rlist = [rng.sample(range(m), rng.randint(lmin, min(lmax, m))) for _ in range(n)]
    rrank = [{h: i for i, h in enumerate(L)} for L in rlist]
    applicants = [[] for _ in range(m)]
    for r in range(n):
        for h in rlist[r]: applicants[h].append(r)
    ties = []
    for h in range(m):
        a = applicants[h][:]; rng.shuffle(a); T = []
        for r in a:
            if T and rng.random() < tie_p: T[-1].append(r)
            else: T.append([r])
        ties.append(T)
    q = [max(1, rng.randint(1, 3)) for _ in range(m)]
    return dict(n=n, m=m, rrank=rrank, ties=ties, q=q)

def ta(I, p, order='fifo', rng=None, start=None):
    """Threshold algorithm. start=(k, M) warm start (valid if start comes from TA with p_old <= p)."""
    m = I['m']; ties = I['ties']; rr = I['rrank']
    if start is None: k = [0] * m; M = [None] * I['n']
    else: k = start[0][:]; M = start[1][:]
    load = [0] * m
    for r, h in enumerate(M):
        if h is not None: load[h] += 1
    active = [h for h in range(m) if load[h] < p[h] and k[h] < len(ties[h])]
    while active:
        if order == 'fifo': h = active.pop(0)
        else: h = active.pop(rng.randrange(len(active)))
        if not (load[h] < p[h] and k[h] < len(ties[h])): continue
        B = ties[h][k[h]]; k[h] += 1
        for r in B:
            cur = M[r]
            if cur is None or rr[r][h] < rr[r][cur]:
                if cur is not None:
                    load[cur] -= 1
                    if load[cur] < p[cur] and k[cur] < len(ties[cur]) and cur not in active: active.append(cur)
                M[r] = h; load[h] += 1
        if load[h] < p[h] and k[h] < len(ties[h]) and h not in active: active.append(h)
    return k, M

def strongly_stable(I, M, qq):
    load = [0] * I['m']
    for h in M:
        if h is not None: load[h] += 1
    if any(load[h] > qq[h] for h in range(I['m'])): return False
    tie_of = [{} for _ in range(I['m'])]
    for h in range(I['m']):
        for t, B in enumerate(I['ties'][h]):
            for r in B: tie_of[h][r] = t
    worst = [max((tie_of[h][r] for r in range(I['n']) if M[r] == h), default=-1) for h in range(I['m'])]
    for r in range(I['n']):
        for h, rk in I['rrank'][r].items():
            if M[r] is not None and rk >= I['rrank'][r][M[r]]: continue
            if load[h] < qq[h] or tie_of[h][r] <= worst[h]: return False
    return True

def quotas(I, M):
    load = [0] * I['m']
    for h in M:
        if h is not None: load[h] += 1
    return [max(I['q'][h], load[h]) for h in range(I['m'])]

rng = random.Random(0)
viol = {'order': 0, 'mono': 0, 'incr': 0, 'stable': 0}; trials = 0
for t in range(3000):
    I = gen(rng, rng.randint(5, 25), rng.randint(2, 8))
    p = [I['q'][h] + rng.randint(0, 3) for h in range(I['m'])]
    k0, M0 = ta(I, p)
    for _ in range(4):
        k1, M1 = ta(I, p, 'random', rng)
        if M1 != M0 or k1 != k0: viol['order'] += 1
    if not strongly_stable(I, M0, quotas(I, M0)): viol['stable'] += 1
    p2 = [p[h] + (rng.randint(0, 2) if rng.random() < 0.4 else 0) for h in range(I['m'])]
    k2, M2 = ta(I, p2)
    if any(a > b for a, b in zip(k0, k2)): viol['mono'] += 1
    k3, M3 = ta(I, p2, start=(k0, M0))
    if M3 != M2 or k3 != k2: viol['incr'] += 1
    trials += 1
print('trials', trials, 'violations', viol)

# speed of incremental evaluation inside a TLS-like neighbourhood scan
for n in [1600, 6400]:
    m = n // 20; I = gen(rng, n, m, 0.7, 3, 6)
    p = I['q'][:]; base = ta(I, p)
    hs = rng.sample(range(m), 40)
    t0 = time.time()
    for h in hs:
        pp = p[:]; pp[h] += 1; ta(I, pp)
    t_scratch = time.time() - t0
    t0 = time.time()
    for h in hs:
        pp = p[:]; pp[h] += 1; ta(I, pp, start=base)
    t_inc = time.time() - t0
    ok = all(ta(I, [p[x] + (x == h) for x in range(m)]) == ta(I, [p[x] + (x == h) for x in range(m)], start=base) for h in hs[:10])
    print(f'n={n}: 40 neighbour evaluations, scratch {t_scratch:.3f}s, incremental {t_inc:.3f}s, speed-up x{t_scratch / t_inc:.1f}, identical={ok}')
