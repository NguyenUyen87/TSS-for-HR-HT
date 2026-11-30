"""Core of Threshold Space Search for HR-HT (Hospitals/Residents with ties on the hospital side).

Correspondence with the article:
  gen_admission ........ instance generator (Sect. 5.1)
  TA.run / TA.solve .... Algorithm 1, threshold algorithm with a worklist of hospitals
  eval_raise ........... Algorithm 3, EvalRaise: incremental evaluation with an undo log (Prop. 4, Remark 4)
  tls .................. Algorithm 4, threshold local search (TLS); TLS-T is meta.tls_t
  phi_max, phi_cost .... lexicographic objectives phi_max and phi_cost (Sect. 4)
  ilp .................. integer program (1)-(3), model as written; ext2.Model has the other forms
  transfer_ilp ......... capacity transfer (4)-(8), two stages, optional delta bound
  strongly_stable ...... independent checker of Definition 1 (Sect. 5.2)
test_algorithms.py checks these functions against the article and against the stored raw results."""
import math, random, time
import numpy as np

# ---------------------------------------------------------------- generator
def gen_admission(n, seed, g=0.25, H=None, lmin=3, lmax=6, spread=3.2, pscale=1.0, ncomb=5, cost_model='u15'):
    rng = np.random.default_rng(seed)
    H = H or max(1, n // 20)
    a = rng.normal(size=n)
    combo = rng.integers(0, 5, size=H) % ncomb             # ncomb < 5: fewer subject combinations, same market (Online Resource 1, Sect. S2)
    eps = rng.normal(size=(n, 5))
    bonus = rng.choice([0, .25, .5, .75], p=[.7, .15, .1, .05], size=n)
    raw = 21 + spread * (0.8 * a[:, None] + 0.6 * eps) + bonus[:, None]
    score = np.clip(raw, 0, 30)
    score = np.round(score / g) * g                       # granularity
    prest = pscale * rng.uniform(0, 1, size=H)                   # ASSUMPTION: pi_h ~ U(0,1)
    rlist = []
    for i in range(n):
        L = min(H, int(rng.integers(lmin, lmax + 1)))
        u = (1 + 0.5 * a[i]) * np.sqrt(prest) + rng.gumbel(size=H)
        rlist.append([int(h) for h in np.argsort(-u)[:L]])
    app = [[] for _ in range(H)]
    for i, L in enumerate(rlist):
        for h in L: app[h].append(i)
    ties = []
    for h in range(H):
        s = {}
        for i in app[h]: s.setdefault(score[i, combo[h]], []).append(i)
        ties.append([s[k] for k in sorted(s, reverse=True)])
    # capacity 0.8n split in proportion to (#applicants+1), floor, >=1, capped at #applicants
    w = np.array([len(x) + 1 for x in app], float)
    q = np.floor(0.8 * n * w / w.sum()).astype(int)
    q = [int(max(1, min(q[h], max(1, len(app[h]))))) for h in range(H)]
    cost = [int(c) for c in rng.integers(1, 6, size=H)]
    if cost_model == '01':          # 0/1 costs (no approximation guarantee); same draws, c = 1 for odd values
        cost = [c % 2 for c in cost]
    elif cost_model == 'prestige':  # cost grows with prestige, c in {1..5}
        cost = [1 + int(round(4 * prest[h] / pscale)) for h in range(H)]
    return make_inst(rlist, ties, q, cost)

def make_inst(rlist, ties, q, cost=None):
    n, m = len(rlist), len(ties)
    rrank = [{h: k for k, h in enumerate(L)} for L in rlist]
    tie_of = [{} for _ in range(m)]
    for h in range(m):
        for t, B in enumerate(ties[h]):
            for r in B: tie_of[h][r] = t
    return dict(n=n, m=m, rlist=rlist, rrank=rrank, ties=ties, tie_of=tie_of, q=list(q),
                cost=cost or [1] * m, T=max((len(B) for T_ in ties for B in T_), default=0))

# ---------------------------------------------------------------- Algorithm 1: TA with state + undo log
class TA:
    """State S = (p, k, M, n) of Algorithm 1: thresholds p, proposal depths k, matching M (-1 = unmatched)
    and loads n (= `load`). If `log` is a list, every change of k and M is recorded for undo()."""
    def __init__(self, I):
        self.I = I; m = I['m']
        self.k = [0] * m; self.M = [-1] * I['n']; self.load = [0] * m
        self.p = list(I['q'])
        self.log = None

    def run(self, active):
        """Lines 3-14 of Algorithm 1 with worklist Q = `active` (a stack; the order is immaterial, Theorem 3).
        A hospital that loses a resident re-enters Q (line 9) only if it can still propose; this skips
        entries for which the inner loop (line 5) would not run, and does not change the result."""
        I = self.I; ties, rr, k, M, load, p = I['ties'], I['rrank'], self.k, self.M, self.load, self.p
        log = self.log; inq = set(active); stack = list(active)
        while stack:                                                  # line 3
            h = stack.pop(); inq.discard(h)                           # line 4
            Th = ties[h]
            while load[h] < p[h] and k[h] < len(Th):                  # line 5
                B = Th[k[h]]
                if log is not None: log.append((0, h, k[h]))
                k[h] += 1                                             # line 6
                rh = rr
                for r in B:                                           # line 7: rank of h in r's list is O(1)
                    cur = M[r]
                    if cur < 0 or rh[r][h] < rh[r][cur]:
                        if log is not None: log.append((1, r, cur))
                        M[r] = h; load[h] += 1                        # line 11
                        if cur >= 0:                                  # lines 8-9
                            load[cur] -= 1
                            if load[cur] < p[cur] and k[cur] < len(ties[cur]) and cur not in inq:
                                inq.add(cur); stack.append(cur)

    def solve(self, p):
        """Algorithm 1 from the empty state (lines 1-2): Q = all hospitals."""
        self.k = [0] * self.I['m']; self.M = [-1] * self.I['n']; self.load = [0] * self.I['m']
        self.p = list(p); self.run(range(self.I['m'])); return self

    def undo(self):
        """Revert the changes recorded in the log, in reverse order (Algorithm 3, line 4)."""
        k, M, load = self.k, self.M, self.load
        for typ, a, b in reversed(self.log):
            if typ == 0: k[a] = b
            else:
                h = M[a]; load[h] -= 1; M[a] = b
                if b >= 0: load[b] += 1
        self.log = None

    def qprime(self):
        q = self.I['q']; return [max(q[h], self.load[h]) for h in range(self.I['m'])]

# objectives on increases a = q' - q
def inc(I, load): return [max(0, load[h] - I['q'][h]) for h in range(I['m'])]
def phi_max(I, load):
    a = inc(I, load); mx = max(a); return (mx, a.count(mx), sum(a))
def phi_cost(I, load):
    a = inc(I, load); return (sum(c * x for c, x in zip(I['cost'], a)), sum(a))

def ta_scratch(I, p):
    return TA(I).solve(p)

# ---------------------------------------------------------------- Algorithm 3: EvalRaise
def eval_raise(I, st, h, s, phi):
    """phi of TA(G, q, p + s e_h), evaluated by resuming the final state `st` of TA(G, q, p) (Proposition 4).
    All hospitals other than h are stopped, so the resumed run starts with Q = {h}. Cost: O(1 + |E_Delta|)
    for the resumed run and its undo, plus O(|H|) for phi, which is recomputed from the loads (Remark 4).
    `st` is unchanged on return."""
    st.log = []; old = st.p[h]; st.p[h] = old + s              # line 1
    st.run([h])                                                # line 2
    v = phi(I, st.load)                                        # line 3
    st.undo(); st.p[h] = old                                   # line 4
    return v

# ---------------------------------------------------------------- Algorithm 4: TLS
def tls(I, phi, incremental=True, steps=(1, 2, 3), time_limit=float('inf')):
    """Threshold local search (Algorithm 4). Start p = q (the MinSum algorithm); best-improvement moves
    p(h) += s, s in `steps`, over the active hospitals (k(h) < L_h). Moves are scanned by hospital index and
    then by s, and only a strictly better value replaces the incumbent, so ties are broken by the smaller
    index and then by the smaller step. The chosen move is committed by resuming the run (Proposition 4).
    If the time limit is reached, an improving move found in the current iteration is still applied before
    returning. incremental=False evaluates every move from scratch and returns the same result."""
    t_end = time.time() + time_limit   # optional wall-clock limit (E4: 3600 s); default = no limit
    st = TA(I).solve(I['q']); p = list(I['q']); cur = phi(I, st.load); evals = 1
    while True:
        best = None
        for h in range(I['m']):
            if st.k[h] >= len(I['ties'][h]):   # h has nothing left to propose: move is a no-op
                continue
            for s in steps:
                pp = p[h] + s
                if incremental:
                    v = eval_raise(I, st, h, s, phi)                       # Algorithm 3
                else:
                    p2 = p[:]; p2[h] = pp; v = phi(I, ta_scratch(I, p2).load)
                evals += 1
                if best is None or v < best[0]: best = (v, h, pp)
        if best is None or not best[0] < cur or time.time() > t_end:
            if best is not None and best[0] < cur and time.time() > t_end:   # time is up: keep the improving move
                cur, h, pp = best; p[h] = pp; st.log = None; st.p[h] = pp; st.run([h])
            return dict(p=p, load=list(st.load), M=list(st.M), obj=cur, evals=evals)
        cur, h, pp = best; p[h] = pp
        st.log = None; st.p[h] = pp; st.run([h])   # commit (Prop. 6)

# ---------------------------------------------------------------- independent checker
def strongly_stable(I, M, qq):
    m = I['m']; load = [0] * m
    for h in M:
        if h >= 0: load[h] += 1
    if any(load[h] > qq[h] for h in range(m)): return False
    worst = [-1] * m
    for r, h in enumerate(M):
        if h >= 0: worst[h] = max(worst[h], I['tie_of'][h][r])
    for r in range(I['n']):
        for h in I['rlist'][r]:
            if M[r] == h: break                      # only strictly preferred hospitals
            if load[h] < qq[h] or I['tie_of'][h][r] <= worst[h]: return False
    return True

# ---------------------------------------------------------------- compact ILP (HiGHS)
def ilp(I, objective, time_limit=60, warm=None):
    import highspy
    h_ = highspy.Highs(); h_.setOptionValue('output_flag', False)
    h_.setOptionValue('time_limit', float(time_limit)); h_.setOptionValue('threads', 1)
    m, n = I['m'], I['n']
    E = [(r, h) for r in range(n) for h in I['rlist'][r]]
    xi = {e: i for i, e in enumerate(E)}; nv = len(E)
    ai = list(range(nv, nv + m)); nv += m
    yi = {}
    for h in range(m):
        for t in range(len(I['ties'][h])): yi[h, t] = nv; nv += 1
    zi = nv; nv += 1
    lb = [0.0] * nv; ub = [1.0] * nv; integ = [1] * nv
    for j in ai: ub[j] = float(highspy.kHighsInf)
    ub[zi] = float(highspy.kHighsInf)
    c = [0.0] * nv
    if objective == 'minmax': c[zi] = 1.0
    elif objective == 'cost':
        for h in range(m): c[ai[h]] = I['cost'][h]
    else:
        for h in range(m): c[ai[h]] = 1.0
    inf = highspy.kHighsInf
    h_.addVars(nv, np.array(lb), np.array(ub))
    h_.changeColsIntegrality(nv, np.arange(nv, dtype=np.int32), np.array(integ, dtype=np.uint8))
    h_.changeColsCost(nv, np.arange(nv, dtype=np.int32), np.array(c))
    rows = []
    for r in range(n): rows.append(([xi[r, h] for h in I['rlist'][r]], [1.0] * len(I['rlist'][r]), -inf, 1))
    byh = [[] for _ in range(m)]
    for (r, h) in E: byh[h].append(xi[r, h])
    for h in range(m):
        rows.append((byh[h] + [ai[h]], [1.0] * len(byh[h]) + [-1.0], -inf, I['q'][h]))
        if objective == 'minmax': rows.append(([zi, ai[h]], [1.0, -1.0], 0, inf))
        for t in range(len(I['ties'][h]) - 1): rows.append(([yi[h, t + 1], yi[h, t]], [1.0, -1.0], -inf, 0))
    for (r, h) in E:
        t = I['tie_of'][h][r]
        B = [xi[r, h2] for h2 in I['rlist'][r][:I['rrank'][r][h] + 1]]
        rows.append(([xi[r, h], yi[h, t]], [1.0, -1.0], -inf, 0))          # x <= y
        rows.append(([yi[h, t]] + B, [1.0] + [-1.0] * len(B), -inf, 0))   # y <= B
        rows.append((byh[h] + B, [1.0] * len(byh[h]) + [float(I['q'][h])] * len(B), I['q'][h], inf))  # (3)
    for idx, val, lo, hi in rows:
        agg = {}
        for j, v in zip(idx, val): agg[j] = agg.get(j, 0.0) + v
        st_ = h_.addRow(lo, hi, len(agg), np.array(list(agg), dtype=np.int32), np.array(list(agg.values()), dtype=float))
        assert st_ == highspy.HighsStatus.kOk
    if warm is not None:
        sol = np.zeros(nv); load = [0] * m
        for r, h in enumerate(warm):
            if h >= 0: sol[xi[r, h]] = 1; load[h] += 1
        for h in range(m):
            sol[ai[h]] = max(0, load[h] - I['q'][h])
            mx = max([I['tie_of'][h][r] for r, hh in enumerate(warm) if hh == h], default=-1)
            for t in range(len(I['ties'][h])): sol[yi[h, t]] = 1.0 if t <= mx else 0.0
        sol[zi] = max(sol[ai[h]] for h in range(m))
        hs = highspy.HighsSolution(); hs.col_value = list(sol); h_.setSolution(hs)
    t0 = time.time(); h_.run(); dt = time.time() - t0
    info = h_.getInfo(); st = h_.modelStatusToString(h_.getModelStatus())
    x = h_.getSolution().col_value
    M = [-1] * n
    for (r, h), j in xi.items():
        if x[j] > 0.5: M[r] = h
    return dict(status=st, obj=info.objective_function_value, bound=info.mip_dual_bound, M=M, time=dt)

# ---------------------------------------------------------------- capacity transfer (two-stage ILP), delta-bounded
def transfer_ilp(I, delta=None, time_limit=60, form='compact'):
    """form='cutoff': one fullness row per program, n_h >= q'_h - deg(h) * y_{h,L_h} (Proposition 10), instead of one per pair."""
    import highspy
    m, n = I['m'], I['n']; inf = highspy.kHighsInf
    E = [(r, h) for r in range(n) for h in I['rlist'][r]]
    xi = {e: i for i, e in enumerate(E)}; nv = len(E)
    deg = [0] * m
    for (r, h) in E: deg[h] += 1
    qi = list(range(nv, nv + m)); nv += m
    di = list(range(nv, nv + m)); nv += m
    yi = {}
    for h in range(m):
        for t in range(len(I['ties'][h])): yi[h, t] = nv; nv += 1
    lb = [0.0] * nv; ub = [1.0] * nv; integ = [1] * nv
    for h in range(m):
        ub[qi[h]] = float(deg[h]); ub[di[h]] = inf; integ[di[h]] = 0
        if delta is not None:
            lb[qi[h]] = float(max(0, I['q'][h] - delta)); ub[qi[h]] = float(min(deg[h], I['q'][h] + delta))
            if lb[qi[h]] > ub[qi[h]]: return dict(status='Infeasible')
    byh = [[] for _ in range(m)]
    for (r, h) in E: byh[h].append(xi[r, h])
    rows = []
    for r in range(n): rows.append(([xi[r, h] for h in I['rlist'][r]], [1.0] * len(I['rlist'][r]), -inf, 1))
    for h in range(m):
        rows.append((byh[h] + [qi[h]], [1.0] * len(byh[h]) + [-1.0], -inf, 0))
        rows.append(([di[h], qi[h]], [1.0, -1.0], -I['q'][h], inf))
        rows.append(([di[h], qi[h]], [1.0, 1.0], I['q'][h], inf))
        for t in range(len(I['ties'][h]) - 1): rows.append(([yi[h, t + 1], yi[h, t]], [1.0, -1.0], -inf, 0))
    rows.append((qi, [1.0] * m, -inf, sum(I['q'])))
    for (r, h) in E:
        t = I['tie_of'][h][r]; B = [xi[r, h2] for h2 in I['rlist'][r][:I['rrank'][r][h] + 1]]
        rows.append(([xi[r, h], yi[h, t]], [1.0, -1.0], -inf, 0))
        rows.append(([yi[h, t]] + B, [1.0] + [-1.0] * len(B), -inf, 0))
        if form != 'cutoff':
            rows.append((byh[h] + [qi[h]] + B, [1.0] * len(byh[h]) + [-1.0] + [float(deg[h])] * len(B), 0, inf))
    if form == 'cutoff':
        for h in range(m):
            if I['ties'][h]:
                rows.append((byh[h] + [qi[h], yi[h, len(I['ties'][h]) - 1]], [1.0] * len(byh[h]) + [-1.0, float(deg[h])], 0, inf))
    def build(cost, extra=None):
        hs = highspy.Highs(); hs.setOptionValue('output_flag', False)
        hs.setOptionValue('time_limit', float(time_limit)); hs.setOptionValue('threads', 1)
        hs.addVars(nv, np.array(lb), np.array(ub))
        hs.changeColsIntegrality(nv, np.arange(nv, dtype=np.int32), np.array(integ, dtype=np.uint8))
        hs.changeColsCost(nv, np.arange(nv, dtype=np.int32), np.array(cost))
        for idx, val, lo, hi in rows + ([extra] if extra else []):
            agg = {}
            for j, v in zip(idx, val): agg[j] = agg.get(j, 0.0) + v
            assert hs.addRow(lo, hi, len(agg), np.array(list(agg), dtype=np.int32), np.array(list(agg.values()), dtype=float)) == highspy.HighsStatus.kOk
        hs.run(); return hs
    c1 = [0.0] * nv
    for j in range(len(E)): c1[j] = -1.0
    h1 = build(c1); st1 = h1.modelStatusToString(h1.getModelStatus())
    if h1.getInfo().primal_solution_status != 2: return dict(status='Infeasible' if 'nfeas' in st1 else st1)
    matched = round(-h1.getInfo().objective_function_value)
    c2 = [0.0] * nv
    for h in range(m): c2[di[h]] = 1.0
    h2 = build(c2, (list(range(len(E))), [1.0] * len(E), matched, inf)); st2 = h2.modelStatusToString(h2.getModelStatus())
    if h2.getInfo().primal_solution_status != 2: return dict(status='stage2:' + st2)
    x = h2.getSolution().col_value
    M = [-1] * n
    for (r, h), j in xi.items():
        if x[j] > 0.5: M[r] = h
    qp = [int(round(x[qi[h]])) for h in range(m)]
    return dict(status=f'{st1}/{st2}', M=M, qp=qp, matched=sum(h >= 0 for h in M))

def complaints_orig(I, M):
    """residents who prefer a program that would still have a free seat under the original quotas"""
    load = [0] * I['m']
    for h in M:
        if h >= 0: load[h] += 1
    c = 0
    for r in range(I['n']):
        for h in I['rlist'][r]:
            if M[r] == h: break
            if load[h] < I['q'][h]: c += 1; break
    return c
