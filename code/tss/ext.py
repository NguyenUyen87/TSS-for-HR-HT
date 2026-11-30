"""Quota-space searches, marginal greedy, fewest-unfair integer program and further baselines.
  E10 / B2  qsearch        : LS, SA, tabu over the QUOTA space q' with an exact SSM-existence oracle
  E11 / B3  greedy_marginal: add one seat at a time where the marginal gain per cost is largest (Bobbio et al. style)
  E11 / B7  ilp (cold start, fs.ilp with warm=None) and cpsat (same model in OR-Tools CP-SAT)
  F3 / E14  min_unfair_ilp : weakly stable matching with at most B extra seats minimising the number of unfairly
                             rejected applicants (B = 0: best possible with fixed quotas)
  F1        sic            : STB + stable improvement cycles (Erdil & Ergin 2008)
  F4 / B1   hybrid_rule    : student-proposing; a program admits its whole boundary tie if it overflows by <= delta,
                             otherwise breaks it by the 2026 Vietnamese criteria; delta = inf is the Chilean flexible quota.
"""
import math, random, time
import numpy as np
from fs import TA, inc, phi_max, phi_cost, strongly_stable

INF = float('inf')

# =============================================================== E10 / B2: quota-space search
def ssm_oracle(I, qq):
    """Exact test whether (G, qq) admits an SSM: the MinSum algorithm of Ranjan et al. run on (G, qq) adds no seat
    iff an SSM exists (their optimality theorem). It is one TA run, i.e. as cheap as a threshold evaluation from scratch."""
    st = TA(I).solve(qq)
    return all(st.load[h] <= qq[h] for h in range(I['m'])), st

class QSearch:
    """State: a feasible quota vector qq >= q. Objective phi evaluated on qq itself (pure quota-space search).
    Moves: decrease q'(h) by s in {1,2,3} (keeping qq >= q), or shift one seat h -> h2. Infeasible neighbours are rejected."""
    def __init__(self, I, phi, budget, time_limit=INF):
        self.I, self.phi, self.budget, self.t_end = I, phi, budget, time.time() + time_limit
        self.qq = TA(I).solve(I['q']).qprime()          # same start as TLS: the MinSum solution (feasible)
        self.cur = phi(I, self.qq); self.evals = 1; self.feas = 0; self.tried = 0
        self.best = (self.cur, list(self.qq))
    def left(self): return self.evals < self.budget and time.time() < self.t_end
    def all_moves(self):
        I, qq, q = self.I, self.qq, self.I['q']; out = []
        slack = [h for h in range(I['m']) if qq[h] > q[h]]
        for h in slack:
            for s in (1, 2, 3):
                if qq[h] - s >= q[h]: out.append(((h, -s),))
            for h2 in range(I['m']):
                if h2 != h: out.append(((h, -1), (h2, +1)))
        return out
    def rand_move(self, rng):
        I, qq, q = self.I, self.qq, self.I['q']
        slack = [h for h in range(I['m']) if qq[h] > q[h]]
        if not slack: return None
        h = rng.choice(slack)
        if rng.random() < 0.5:
            return ((h, -rng.randint(1, min(3, qq[h] - q[h]))),)
        h2 = rng.randrange(I['m'] - 1); h2 += h2 >= h
        return ((h, -1), (h2, +1))
    def evaluate(self, mv):
        q2 = list(self.qq)
        for h, d in mv: q2[h] += d
        self.evals += 1; self.tried += 1
        ok, _ = ssm_oracle(self.I, q2)
        if not ok: return None, q2
        self.feas += 1; return self.phi(self.I, q2), q2
    def accept(self, v, q2):
        self.qq, self.cur = q2, v
        if v < self.best[0]: self.best = (v, list(q2))
    def result(self):
        qq = self.best[1]; ok, st = ssm_oracle(self.I, qq); assert ok
        assert strongly_stable(self.I, st.M, qq)
        low = self.phi(self.I, st.load)                  # Remark 1: lower unused quotas to max(q, n_M)
        return dict(obj=self.best[0], obj_lowered=low, qq=qq, evals=self.evals,
                    feasible_frac=self.feas / max(1, self.tried))

def scal(v): return v[0] + sum(x * 1e-4 ** (i + 1) for i, x in enumerate(v[1:]))

def qsearch(I, phi, budget, method='ls', seed=0, accept0=0.5, alpha=0.99, tenure=10, sample=1.0, time_limit=INF):
    rng = random.Random(seed); S = QSearch(I, phi, budget, time_limit)
    if method == 'ls':                                   # best improvement, like TLS
        while S.left():
            best = None
            for mv in S.all_moves():
                if not S.left(): break
                v, q2 = S.evaluate(mv)
                if v is not None and (best is None or v < best[0]): best = (v, q2)
            if best and best[0] < S.cur: S.accept(*best)
            else: break
    elif method == 'sa':
        ups = []
        for _ in range(min(50, max(1, budget // 10))):
            mv = S.rand_move(rng)
            if not mv: break
            v, _ = S.evaluate(mv)
            if v is not None and scal(v) > scal(S.cur): ups.append(scal(v) - scal(S.cur))
        T = (sum(ups) / len(ups) if ups else 1.0) / -math.log(accept0); per_T = max(10, I['m'])
        while S.left():
            for _ in range(per_T):
                if not S.left(): break
                mv = S.rand_move(rng)
                if not mv: return S.result()
                v, q2 = S.evaluate(mv)
                if v is None: continue
                d = scal(v) - scal(S.cur)
                if d <= 0 or rng.random() < math.exp(-d / max(T, 1e-12)): S.accept(v, q2)
            T *= alpha
    elif method == 'tabu':
        it = 0; tabu_until = {}
        while S.left():
            it += 1; mv = S.all_moves()
            if not mv: break
            if sample < 1: mv = rng.sample(mv, max(1, int(sample * len(mv))))
            best = None
            for m_ in mv:
                if not S.left(): break
                v, q2 = S.evaluate(m_)
                if v is None: continue
                is_tabu = any(tabu_until.get((h, 1 if d > 0 else -1), 0) > it for h, d in m_)
                if is_tabu and not v < S.best[0]: continue
                if best is None or v < best[0]: best = (v, q2, m_)
            if best is None: continue
            S.accept(best[0], best[1])
            for h, d in best[2]: tabu_until[(h, -1 if d > 0 else 1)] = it + tenure
    return S.result()

# =============================================================== E11 / B3: marginal greedy
def greedy_marginal(I, phi, time_limit=INF):
    """Start at q (no SSM). Repeatedly add one seat to the program with the largest reduction of the deficit
    D(q') = seats the MinSum algorithm still has to add on (G,q'), per unit of cost (MinSum-Cost) or, for MinMax,
    with the smallest resulting increase. Stops when D = 0; returns the lowered augmentation."""
    q = I['q']; m = I['m']; qq = list(q); t_end = time.time() + time_limit; evals = 0
    deficit = lambda st, qq: sum(max(0, st.load[h] - qq[h]) for h in range(m))
    st = TA(I).solve(qq); D = deficit(st, qq); evals += 1
    while D > 0 and time.time() < t_end:
        cand = []
        for h in range(m):
            qq[h] += 1; s2 = TA(I).solve(qq); qq[h] -= 1; evals += 1
            gain = D - deficit(s2, [x + (1 if j == h else 0) for j, x in enumerate(qq)])
            inc_h = qq[h] + 1 - q[h]
            key = (-(gain / I['cost'][h]), I['cost'][h]) if phi is phi_cost else (inc_h if gain > 0 else INF, -gain)
            cand.append((gain > 0, key, h))
        pos = [c for c in cand if c[0]]
        if pos: h = min(pos, key=lambda c: c[1])[2]
        else:                                             # no single seat helps: add where the overflow is largest
            h = max(range(m), key=lambda j: (st.load[j] - qq[j], -I['cost'][j]))
        qq[h] += 1; st = TA(I).solve(qq); D = deficit(st, qq); evals += 1
    ok, st = ssm_oracle(I, qq)
    if not ok: return dict(obj=None, evals=evals, done=False)
    assert strongly_stable(I, st.M, qq)
    return dict(obj=phi(I, st.load), evals=evals, done=True)

# =============================================================== E11 / B7: CP-SAT on the compact model
def cpsat(I, objective, time_limit=60, workers=1):
    from ortools.sat.python import cp_model
    m, n = I['m'], I['n']; md = cp_model.CpModel()
    E = [(r, h) for r in range(n) for h in I['rlist'][r]]
    x = {e: md.NewBoolVar('') for e in E}
    deg = [0] * m
    for (r, h) in E: deg[h] += 1
    a = [md.NewIntVar(0, deg[h], '') for h in range(m)]
    y = {(h, t): md.NewBoolVar('') for h in range(m) for t in range(len(I['ties'][h]))}
    byh = [[] for _ in range(m)]
    for (r, h) in E: byh[h].append(x[r, h])
    for r in range(n): md.Add(sum(x[r, h] for h in I['rlist'][r]) <= 1)
    for h in range(m):
        md.Add(sum(byh[h]) - a[h] <= I['q'][h])
        for t in range(len(I['ties'][h]) - 1): md.Add(y[h, t + 1] <= y[h, t])
    for (r, h) in E:
        t = I['tie_of'][h][r]; B = [x[r, h2] for h2 in I['rlist'][r][:I['rrank'][r][h] + 1]]
        md.Add(x[r, h] <= y[h, t]); md.Add(y[h, t] <= sum(B))
        md.Add(sum(byh[h]) + I['q'][h] * sum(B) >= I['q'][h])
    if objective == 'minmax':
        z = md.NewIntVar(0, max(deg), '')
        for h in range(m): md.Add(z >= a[h])
        md.Minimize(z)
    else:
        md.Minimize(sum(I['cost'][h] * a[h] for h in range(m)))
    sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = float(time_limit); sv.parameters.num_workers = workers
    t0 = time.time(); stt = sv.Solve(md); dt = time.time() - t0
    name = sv.StatusName(stt)
    if stt not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return dict(status=name, obj=None, bound=sv.BestObjectiveBound(), time=dt, M=None)
    M = [-1] * n
    for (r, h), v in x.items():
        if sv.Value(v): M[r] = h
    return dict(status=name, obj=sv.ObjectiveValue(), bound=sv.BestObjectiveBound(), time=dt, M=M)

# =============================================================== F3 / E14: min-unfair weakly stable matching with budget B
def min_unfair_ilp(I, B=0, time_limit=60, warm=None):
    """Weakly stable (w.r.t. the score ties) matching under quotas q + a, sum(a) <= B, minimising the number of
    applicants rejected by a preferred program that admits an applicant with the same score; ties in that number are
    broken by more matched applicants. B = 0 is F3."""
    import highspy
    m, n = I['m'], I['n']; inf = highspy.kHighsInf
    E = [(r, h) for r in range(n) for h in I['rlist'][r]]
    xi = {e: i for i, e in enumerate(E)}; nv = len(E)
    ai = list(range(nv, nv + m)); nv += m
    yi = {}
    for h in range(m):
        for t in range(len(I['ties'][h])): yi[h, t] = nv; nv += 1
    ui = list(range(nv, nv + n)); nv += n
    lb = [0.0] * nv; ub = [1.0] * nv
    for h in range(m): ub[ai[h]] = float(B)
    c = [0.0] * nv
    for r in range(n): c[ui[r]] = float(n + 1)
    for e in E: c[xi[e]] = -1.0
    rows = []
    byh = [[] for _ in range(m)]
    for (r, h) in E: byh[h].append(xi[r, h])
    for r in range(n): rows.append(([xi[r, h] for h in I['rlist'][r]], [1.0] * len(I['rlist'][r]), -inf, 1))
    rows.append((ai, [1.0] * m, -inf, B))
    for h in range(m):
        rows.append((byh[h] + [ai[h]], [1.0] * len(byh[h]) + [-1.0], -inf, I['q'][h]))
        for t in range(len(I['ties'][h]) - 1): rows.append(([yi[h, t + 1], yi[h, t]], [1.0, -1.0], -inf, 0))
    for (r, h) in E:
        t = I['tie_of'][h][r]; Bv = [xi[r, h2] for h2 in I['rlist'][r][:I['rrank'][r][h] + 1]]
        rows.append(([xi[r, h], yi[h, t]], [1.0, -1.0], -inf, 0))                      # x <= y
        if t + 1 < len(I['ties'][h]):                                                    # weak stability: nobody strictly
            rows.append(([yi[h, t + 1]] + Bv, [1.0] + [-1.0] * len(Bv), -inf, 0))      # below r unless r gets h or better
        cap = I['q'][h] + B                                                              # full (under q+a) if r is rejected
        rows.append((byh[h] + [ai[h]] + Bv, [1.0] * len(byh[h]) + [-1.0] + [float(cap)] * len(Bv), I['q'][h], inf))
        rows.append(([ui[r], yi[h, t]] + Bv, [1.0, -1.0] + [1.0] * len(Bv), 0, inf))   # u_r >= y_{h,t(r)} - B_rh
    hs = highspy.Highs(); hs.setOptionValue('output_flag', False)
    hs.setOptionValue('time_limit', float(time_limit)); hs.setOptionValue('threads', 1)
    hs.addVars(nv, np.array(lb), np.array(ub))
    integ = np.ones(nv, dtype=np.uint8)
    hs.changeColsIntegrality(nv, np.arange(nv, dtype=np.int32), integ)
    hs.changeColsCost(nv, np.arange(nv, dtype=np.int32), np.array(c))
    for idx, val, lo, hi in rows:
        agg = {}
        for j, v in zip(idx, val): agg[j] = agg.get(j, 0.0) + v
        hs.addRow(lo, hi, len(agg), np.array(list(agg), dtype=np.int32), np.array(list(agg.values()), dtype=float))
    if warm is not None:                                  # warm start from a weakly stable matching with <= B extra seats
        sol = np.zeros(nv); ld = [0] * m; worst = [-1] * m
        for r, h in enumerate(warm):
            if h >= 0: sol[xi[r, h]] = 1; ld[h] += 1; worst[h] = max(worst[h], I['tie_of'][h][r])
        for h in range(m):
            sol[ai[h]] = max(0, ld[h] - I['q'][h])
            for t in range(len(I['ties'][h])): sol[yi[h, t]] = 1.0 if t <= worst[h] else 0.0
        for r in range(n):
            for h in I['rlist'][r]:
                if warm[r] == h: break
                if I['tie_of'][h][r] <= worst[h]: sol[ui[r]] = 1.0; break
        ws = highspy.HighsSolution(); ws.col_value = list(sol); hs.setSolution(ws)
    t0 = time.time(); hs.run(); dt = time.time() - t0
    st = hs.modelStatusToString(hs.getModelStatus()); info = hs.getInfo()
    if info.primal_solution_status != 2: return dict(status=st, M=None, time=dt)
    xv = hs.getSolution().col_value
    M = [-1] * n
    for (r, h), j in xi.items():
        if xv[j] > 0.5: M[r] = h
    # objective = (n+1)*U - X with 0 <= X <= n, so U >= dual_bound / (n+1)
    bound_unfair = math.ceil(info.mip_dual_bound / (n + 1) - 1e-9) if math.isfinite(info.mip_dual_bound) else None
    return dict(status=st, M=M, time=dt, unfair_lb=max(0, bound_unfair) if bound_unfair is not None else None)

def is_weakly_stable(I, M, qq):
    load = [0] * I['m']
    for h in M:
        if h >= 0: load[h] += 1
    if any(load[h] > qq[h] for h in range(I['m'])): return False
    worst = [-1] * I['m']
    for r, h in enumerate(M):
        if h >= 0: worst[h] = max(worst[h], I['tie_of'][h][r])
    for r in range(I['n']):
        for h in I['rlist'][r]:
            if M[r] == h: break
            if load[h] < qq[h] or I['tie_of'][h][r] < worst[h]: return False
    return True

def unfair_count(I, M):
    worst = [-1] * I['m']
    for r, h in enumerate(M):
        if h >= 0: worst[h] = max(worst[h], I['tie_of'][h][r])
    u = 0
    for r in range(I['n']):
        for h in I['rlist'][r]:
            if M[r] == h: break
            if I['tie_of'][h][r] <= worst[h]: u += 1; break
    return u

# =============================================================== F1: STB + stable improvement cycles
def sic(I, M0):
    """Erdil & Ergin (2008): repeatedly find a cycle of students i1 -> i2 -> ... where i_k wants the school of
    i_{k+1} and has the highest priority (score tie) among all students who want that school; rotate. Terminates in a
    student-optimal stable matching among those weakly stable for the given ties."""
    M = list(M0); n, m = I['n'], I['m']; rr = I['rrank']; cycles = 0
    while True:
        load = [0] * m
        for h in M:
            if h >= 0: load[h] += 1
        # D_s: students who prefer s to their assignment; top tie among them
        best_t = [INF] * m; want = [[] for _ in range(m)]
        for r in range(n):
            for h in I['rlist'][r]:
                if M[r] == h: break
                want[h].append(r); best_t[h] = min(best_t[h], I['tie_of'][h][r])
        holders = [[] for _ in range(m)]
        for r, h in enumerate(M):
            if h >= 0: holders[h].append(r)
        # edges i -> j : j holds s, i in top tie of D_s. Find a cycle by walking (functional choice + DFS on schools).
        succ = {}
        for s in range(m):
            if not want[s] or not holders[s]: continue
            for i in want[s]:
                if I['tie_of'][s][i] == best_t[s]:
                    succ.setdefault(i, []).append(s)
        # DFS over students: from i go to any holder of any s in succ[i]
        cyc = None; color = {}; parent = {}
        def nxt(i):
            for s in succ.get(i, []):
                for j in holders[s]: yield j, s
        for start in list(succ):
            if cyc or color.get(start): continue
            stack = [(start, nxt(start))]; color[start] = 1
            while stack and not cyc:
                i, it = stack[-1]
                for j, s in it:
                    if color.get(j) == 1:                  # back edge: cycle j -> ... -> i -> j
                        path = [i]; k = i
                        while k != j: k = parent[k][0]; path.append(k)
                        path.reverse(); cyc = (path, s); break
                    if not color.get(j) and j in succ:
                        color[j] = 1; parent[j] = (i, s); stack.append((j, nxt(j))); break
                else:
                    color[i] = 2; stack.pop()
        if not cyc: return M, cycles
        path, s_last = cyc                                  # path = [j, ..., i], i -> j via s_last
        newh = {}
        for a_, b_ in zip(path, path[1:]): newh[a_] = parent[b_][1]   # a_ gets the school held by b_
        newh[path[-1]] = s_last
        for r, h in newh.items(): M[r] = h
        cycles += 1

# =============================================================== F4 / B1: hybrid delta rule
def hybrid_rule(I, delta, rng):
    """Student-proposing DA. A program holds its q best applicants (score, then the 2026 criteria: higher preference
    rank, then lottery); if the boundary score group fits within q + delta it holds the whole group instead.
    delta = 0 is the 2026 Vietnamese rule, delta = inf the Chilean flexible quota."""
    lot = [rng.random() for _ in range(I['n'])]
    nxt = [0] * I['n']; held = [[] for _ in range(I['m'])]; free = list(range(I['n']))
    while free:
        r = free.pop()
        if nxt[r] >= len(I['rlist'][r]): continue
        h = I['rlist'][r][nxt[r]]; nxt[r] += 1
        held[h].append(r); q = I['q'][h]
        if len(held[h]) > q:
            held[h].sort(key=lambda x: (I['tie_of'][h][x], I['rrank'][x][h], lot[x]))
            tq = I['tie_of'][h][held[h][q - 1]]
            grp_end = q
            while grp_end < len(held[h]) and I['tie_of'][h][held[h][grp_end]] == tq: grp_end += 1
            keep = grp_end if grp_end - q <= delta else q
            for x in held[h][keep:]: free.append(x)
            held[h] = held[h][:keep]
    M = [-1] * I['n']
    for h in range(I['m']):
        for r in held[h]: M[r] = h
    return M
