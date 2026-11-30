"""Integer-program formulations, LNS-ILP, multi-start TLS, LP bounds and the lexicographic welfare program.
  Model      : one builder for the compact ILP (form='compact', as in fs.ilp) or the aggregated big-M form (B8)
  B4         : LP relaxation (bound) and LP rounding -> TA -> TLS repair
  B6         : multi-start TLS from random thresholds (same total budget as 10 x TLS)
  E12        : LNS-ILP (fix the cut-off variables y of all programs outside a cluster of linked programs, re-solve)
  E15        : lexicographic ILP: minimum cost, then minimum total preference rank of the applicants
  F3 (E6)    : warm start for the min-unfair ILP (ext.min_unfair_ilp with a weakly stable start)
  anytime    : best-so-far trajectories (time, objective)"""
import math, random, time
import numpy as np
from fs import TA, inc, phi_max, phi_cost, strongly_stable

INF = float('inf')

# ======================================================================= model builder
class Model:
    """Compact model (1)-(3) of the paper, or the aggregated big-M variant (B8) without y variables:
    sum_{r' in W_rh} x_{r'h} <= |W_rh| * B_rh, W_rh = applicants h ranks not above r."""
    def __init__(self, I, objective, form='compact'):
        import highspy
        self.hp = highspy; self.I = I; self.objective = objective; self.form = form
        m, n = I['m'], I['n']; inf = highspy.kHighsInf
        E = [(r, h) for r in range(n) for h in I['rlist'][r]]
        self.E = E; self.xi = {e: i for i, e in enumerate(E)}; nv = len(E)
        self.ai = list(range(nv, nv + m)); nv += m
        self.yi = {}
        if form in ('compact', 'chain', 'cutoff'):
            for h in range(m):
                for t in range(len(I['ties'][h])): self.yi[h, t] = nv; nv += 1
        self.zi = nv; nv += 1
        if form == 'chain':                                   # auxiliary n_h = sum_r x_rh and B_rh along r's list
            self.ni = list(range(nv, nv + m)); nv += m
            self.bi = {e: nv + i for i, e in enumerate(E)}; nv += len(E)
        self.nv = nv
        lb = np.zeros(nv); ub = np.ones(nv)
        if form == 'chain':
            for j in self.ni: ub[j] = inf
        for j in self.ai: ub[j] = inf
        ub[self.zi] = inf
        c = np.zeros(nv)
        if objective == 'minmax': c[self.zi] = 1.0
        elif objective == 'cost':
            for h in range(m): c[self.ai[h]] = I['cost'][h]
        else:
            for h in range(m): c[self.ai[h]] = 1.0
        self.lb, self.ub, self.c = lb, ub, c
        rows = []
        byh = [[] for _ in range(m)]
        for (r, h) in E: byh[h].append(self.xi[r, h])
        self.byh = byh
        if form == 'chain':
            for r in range(n):
                L = I['rlist'][r]
                for k_, h in enumerate(L):                   # B_{r,h_k} = B_{r,h_{k-1}} + x_{r,h_k}
                    prev = [self.bi[r, L[k_ - 1]]] if k_ else []
                    rows.append(([self.bi[r, h], self.xi[r, h]] + prev, [1.0, -1.0] + [-1.0] * len(prev), 0, 0))
                if L: rows.append(([self.bi[r, L[-1]]], [1.0], -inf, 1))
            for h in range(m):
                rows.append(([self.ni[h]] + byh[h], [1.0] + [-1.0] * len(byh[h]), 0, 0))
                rows.append(([self.ni[h], self.ai[h]], [1.0, -1.0], -inf, I['q'][h]))
        else:
            for r in range(n): rows.append(([self.xi[r, h] for h in I['rlist'][r]], [1.0] * len(I['rlist'][r]), -inf, 1))
            for h in range(m): rows.append((byh[h] + [self.ai[h]], [1.0] * len(byh[h]) + [-1.0], -inf, I['q'][h]))
        for h in range(m):
            if objective == 'minmax': rows.append(([self.zi, self.ai[h]], [1.0, -1.0], 0, inf))
            if form in ('compact', 'chain', 'cutoff'):
                for t in range(len(I['ties'][h]) - 1): rows.append(([self.yi[h, t + 1], self.yi[h, t]], [1.0, -1.0], -inf, 0))
            if form == 'cutoff' and I['ties'][h]:            # one fullness row per program: full unless the cut-off includes the last tie
                rows.append((byh[h] + [self.yi[h, len(I['ties'][h]) - 1]], [1.0] * len(byh[h]) + [float(I['q'][h])], I['q'][h], inf))
        if form == 'bigM':
            members = [[[] for _ in I['ties'][h]] for h in range(m)]
            for (r, h) in E: members[h][I['tie_of'][h][r]].append(self.xi[r, h])
            suffix = []
            for h in range(m):
                acc = []; suf = [None] * len(I['ties'][h])
                for t in range(len(I['ties'][h]) - 1, -1, -1): acc = members[h][t] + acc; suf[t] = acc
                suffix.append(suf)
        for (r, h) in E:
            t = I['tie_of'][h][r]; B = [self.xi[r, h2] for h2 in I['rlist'][r][:I['rrank'][r][h] + 1]]
            if form == 'chain':
                rows.append(([self.xi[r, h], self.yi[h, t]], [1.0, -1.0], -inf, 0))
                rows.append(([self.yi[h, t], self.bi[r, h]], [1.0, -1.0], -inf, 0))
                rows.append(([self.ni[h], self.bi[r, h]], [1.0, float(I['q'][h])], I['q'][h], inf))
                continue
            if form == 'cutoff':
                rows.append(([self.xi[r, h], self.yi[h, t]], [1.0, -1.0], -inf, 0))
                rows.append(([self.yi[h, t]] + B, [1.0] + [-1.0] * len(B), -inf, 0))
                continue
            if form == 'compact':
                rows.append(([self.xi[r, h], self.yi[h, t]], [1.0, -1.0], -inf, 0))
                rows.append(([self.yi[h, t]] + B, [1.0] + [-1.0] * len(B), -inf, 0))
            else:
                W = suffix[h][t]
                rows.append((W + B, [1.0] * len(W) + [-float(len(W))] * len(B), -inf, 0))
            rows.append((byh[h] + B, [1.0] * len(byh[h]) + [float(I['q'][h])] * len(B), I['q'][h], inf))
        self.rows = rows
        self.nnz = sum(len(set(r[0])) for r in rows)

    def highs(self, relax=False, time_limit=60, extra_rows=(), cost=None):
        hp = self.hp; hs = hp.Highs(); hs.setOptionValue('output_flag', False)
        hs.setOptionValue('time_limit', float(time_limit)); hs.setOptionValue('threads', 1)
        hs.addVars(self.nv, self.lb, self.ub)
        if not relax:
            hs.changeColsIntegrality(self.nv, np.arange(self.nv, dtype=np.int32), np.ones(self.nv, dtype=np.uint8))
        hs.changeColsCost(self.nv, np.arange(self.nv, dtype=np.int32), self.c if cost is None else cost)
        for idx, val, lo, hi in list(self.rows) + list(extra_rows):
            agg = {}
            for j, v in zip(idx, val): agg[j] = agg.get(j, 0.0) + v
            hs.addRow(lo, hi, len(agg), np.array(list(agg), dtype=np.int32), np.array(list(agg.values()), dtype=float))
        return hs

    def warm_vector(self, M):
        I = self.I; sol = np.zeros(self.nv); load = [0] * I['m']
        for r, h in enumerate(M):
            if h >= 0: sol[self.xi[r, h]] = 1; load[h] += 1
        if self.form == 'chain':
            for h in range(I['m']): sol[self.ni[h]] = load[h]
            for r in range(I['n']):
                acc = 0.0
                for h in I['rlist'][r]:
                    acc += 1.0 if M[r] == h else 0.0; sol[self.bi[r, h]] = acc
        for h in range(I['m']):
            sol[self.ai[h]] = max(0, load[h] - I['q'][h])
            if self.form in ('compact', 'chain', 'cutoff'):
                mx = max([I['tie_of'][h][r] for r, hh in enumerate(M) if hh == h], default=-1)
                if self.form == 'cutoff' and load[h] < I['q'][h]: mx = len(I['ties'][h]) - 1   # undersubscribed: cut-off below all ties
                for t in range(len(I['ties'][h])): sol[self.yi[h, t]] = 1.0 if t <= mx else 0.0
        sol[self.zi] = max(sol[self.ai[h]] for h in range(I['m']))
        return sol

    def solve(self, hs, warm=None):
        if warm is not None:
            s = self.hp.HighsSolution(); s.col_value = list(self.warm_vector(warm)); hs.setSolution(s)
        t0 = time.time(); hs.run(); dt = time.time() - t0
        info = hs.getInfo(); st = hs.modelStatusToString(hs.getModelStatus())
        M = None
        if info.primal_solution_status == 2:
            x = hs.getSolution().col_value; M = [-1] * self.I['n']
            for (r, h), j in self.xi.items():
                if x[j] > 0.5: M[r] = h
        return dict(status=st, obj=info.objective_function_value if M is not None else None,
                    bound=info.mip_dual_bound, time=dt, M=M, col=hs.getSolution().col_value if M is not None else None)

def loads(I, M):
    ld = [0] * I['m']
    for h in M:
        if h >= 0: ld[h] += 1
    return ld

# ======================================================================= B8 / B4: LP bounds, formulation comparison
def lp_bound(I, objective, form='compact', time_limit=3600):
    t0 = time.time(); md = Model(I, objective, form); tb = time.time() - t0
    hs = md.highs(relax=True, time_limit=time_limit)
    t0 = time.time(); hs.run(); dt = time.time() - t0
    st = hs.modelStatusToString(hs.getModelStatus())
    val = hs.getInfo().objective_function_value if st == 'Optimal' else None
    return dict(status=st, lp=val, time=dt, build=tb, nnz=md.nnz, model=md, hs=hs)

def lp_rounding(I, phi, objective, time_limit=3600):
    """B4: thresholds p(h) = q(h) + ceil(a_h^LP - 1e-6), run TA (always feasible), then TLS from that p."""
    r = lp_bound(I, objective, 'compact', time_limit)
    if r['lp'] is None: return dict(lp=None, rounded=None, repaired=None)
    col = r['hs'].getSolution().col_value; md = r['model']
    p = [I['q'][h] + int(math.ceil(col[md.ai[h]] - 1e-6)) for h in range(I['m'])]
    st = TA(I).solve(p); v0 = phi(I, st.load)
    t = tls_from(I, phi, p)
    return dict(lp=r['lp'], lp_time=r['time'], rounded=v0[0], repaired=t['obj'][0], evals=t['evals'])

# ======================================================================= B6: TLS from any start, multi-start
def tls_from(I, phi, p0, time_limit=INF, trace=None, t0=None):
    t0 = t0 or time.time(); t_end = time.time() + time_limit
    st = TA(I).solve(p0); p = list(p0); cur = phi(I, st.load); evals = 1
    if trace is not None: trace.append((time.time() - t0, cur[0]))
    while time.time() < t_end:
        best = None
        for h in range(I['m']):
            if st.k[h] >= len(I['ties'][h]): continue
            for s in (1, 2, 3):
                st.log = []; old = st.p[h]; st.p[h] = p[h] + s; st.run([h]); v = phi(I, st.load); st.undo(); st.p[h] = old
                evals += 1
                if best is None or v < best[0]: best = (v, h, p[h] + s)
        if best is None or not best[0] < cur: break
        cur, h, pp = best; p[h] = pp; st.log = None; st.p[h] = pp; st.run([h])
        if trace is not None: trace.append((time.time() - t0, cur[0]))
    return dict(p=p, obj=cur, evals=evals, load=list(st.load), M=list(st.M))

def multistart_tls(I, phi, budget, seed=0, spread=2, time_limit=INF, trace=None):
    """B6: first start p = q (= TLS), then random starts p(h) = q(h) + U{0..spread}, until the evaluation budget is used."""
    rng = random.Random(seed); t0 = time.time(); t_end = t0 + time_limit; used = 0; best = None; starts = 0
    while used < budget and time.time() < t_end:
        p0 = list(I['q']) if starts == 0 else [I['q'][h] + rng.randint(0, spread) for h in range(I['m'])]
        r = tls_from(I, phi, p0, time_limit=max(0, t_end - time.time())); used += r['evals']; starts += 1
        if best is None or r['obj'] < best['obj']:
            best = r
            if trace is not None: trace.append((time.time() - t0, r['obj'][0]))
    best = dict(best); best['evals'] = used; best['starts'] = starts
    return best

# ======================================================================= E12: LNS-ILP
def lns_ilp(I, phi, objective, start_p, time_budget=900, cluster=20, sub_limit=30, seed=0, trace=None, form='compact'):
    """LNS-ILP (article, Algorithm 5). Each iteration: pick an overflowing program h0 with probability proportional
    to c(h0) * (n(h0) - q(h0)) for MinSum-Cost and to (n(h0) - q(h0))^2 for MinMax; grow the cluster K breadth-first
    from h0 by adding, in random order, the programs listed by the residents of the ties t-1, t, t+1 of each program
    in K (t = its last admitted tie) until |K| = cluster; fix y_{h,t} = [t <= last admitted tie] for h outside K;
    re-solve for at most sub_limit seconds, warm-started from M; accept the solution only if it is strongly stable
    and strictly better, so the result is never worse than the start.
    Note: in the cut-off form, the warm start is feasible for the restricted model unless a program outside K is
    undersubscribed and has residents in later ties (they hold better programs); this held for no program at the
    TLS starts of the S3, S4 and 2026-rule instances."""
    rng = random.Random(seed); t0 = time.time()
    md = Model(I, objective, form); base = md.highs(relax=False, time_limit=sub_limit); lp = base.getModel(); del base
    st = TA(I).solve(start_p); M = list(st.M); cur = phi(I, st.load); it = 0; improved = 0
    if trace is not None: trace.append((time.time() - t0, cur[0]))
    yidx = {h: [md.yi[h, t] for t in range(len(I['ties'][h]))] for h in range(I['m'])}
    while time.time() - t0 < time_budget:
        it += 1; ld = loads(I, M)
        over = [h for h in range(I['m']) if ld[h] > I['q'][h]]
        if not over: break
        w = [I['cost'][h] * (ld[h] - I['q'][h]) if objective == 'cost' else (ld[h] - I['q'][h]) ** 2 for h in over]
        h0 = rng.choices(over, weights=w)[0]; C = [h0]; seen = {h0}; i = 0
        worst = [max([I['tie_of'][h][r] for r, hh in enumerate(M) if hh == h], default=-1) for h in range(I['m'])]
        while i < len(C) and len(C) < cluster:
            h = C[i]; i += 1
            t = worst[h]; cand = []
            for tt in range(max(0, t - 1), min(len(I['ties'][h]), t + 2)):
                for r in I['ties'][h][tt]:
                    cand += [h2 for h2 in I['rlist'][r] if h2 not in seen]
            rng.shuffle(cand)
            for h2 in cand:
                if h2 not in seen and len(C) < cluster: seen.add(h2); C.append(h2)
        # fix y of programs outside the cluster at the current cut-offs, free those inside
        idx, lo, hi = [], [], []
        for h in range(I['m']):
            for t, j in enumerate(yidx[h]):
                idx.append(j)
                if h in seen: lo.append(0.0); hi.append(1.0)
                else: v = 1.0 if t <= worst[h] else 0.0; lo.append(v); hi.append(v)
        hs = md.hp.Highs(); hs.setOptionValue('output_flag', False); hs.setOptionValue('threads', 1)
        hs.setOptionValue('time_limit', float(min(sub_limit, max(1, time_budget - (time.time() - t0)))))
        hs.passModel(lp)                                  # fresh solver each iteration: per-iteration time limit
        hs.changeColsBounds(len(idx), np.array(idx, dtype=np.int32), np.array(lo), np.array(hi))
        res = md.solve(hs, warm=M)
        if res['M'] is not None:
            v = phi(I, loads(I, res['M']))
            if v < cur and strongly_stable(I, res['M'], [max(a, b) for a, b in zip(I['q'], loads(I, res['M']))]):
                M, cur = res['M'], v; improved += 1
                if trace is not None: trace.append((time.time() - t0, cur[0]))
        del hs
    return dict(obj=cur, M=M, iterations=it, improved=improved)

# ======================================================================= E15: lexicographic welfare
def lex_welfare(I, time_limit=300, warm=None):
    """1) minimum cost; 2) among those, minimum total preference rank (rank 1 = first choice; unmatched = list length + 1)."""
    md = Model(I, 'cost', 'compact')
    hs = md.highs(time_limit=time_limit); r1 = md.solve(hs, warm=warm)
    if r1['M'] is None: return None
    Copt = round(r1['obj']); status1 = r1['status']
    cost2 = np.zeros(md.nv)
    for (r, h), j in md.xi.items(): cost2[j] = (I['rrank'][r][h] + 1) - (len(I['rlist'][r]) + 1)   # rank - unmatched penalty
    extra = [([md.ai[h] for h in range(I['m'])], [float(I['cost'][h]) for h in range(I['m'])], -md.hp.kHighsInf, Copt)]
    hs2 = md.highs(time_limit=time_limit, extra_rows=extra, cost=cost2); r2 = md.solve(hs2, warm=r1['M'])
    M2 = r2['M'] or r1['M']
    return dict(cost=Copt, status1=status1, status2=r2['status'], M_cost=r1['M'], M_lex=M2)

def rank_stats(I, M):
    ranks = [I['rrank'][r][h] + 1 for r, h in enumerate(M) if h >= 0]
    return dict(matched=len(ranks), mean_rank=float(np.mean(ranks)), first=float(np.mean([x == 1 for x in ranks])),
                total=sum(ranks) + sum(len(I['rlist'][r]) + 1 for r, h in enumerate(M) if h < 0))
