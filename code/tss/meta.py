"""Methods of Threshold Space Search (article, Algorithm 2 and Table 2), all sharing one evaluator with an
evaluation counter: TLS-T (targeted), simulated annealing, tabu search, ILS and threshold greedy.
Raising moves are evaluated incrementally (Algorithm 3, Proposition 4), lowering moves from scratch.

  method   neighbourhood N(p)                       acceptance A                              evaluation
  greedy   p + s e_h, s in {1,2,3}, random order     first improving move                      incremental
  TLS-T    as TLS, targeted set H_T(S) first         best improving move                       incremental
  SA       one random move p +- s e_h, s in {1,2,3}  Metropolis on scal(phi); T0 from accept0,  raises incremental,
                                                     T *= alpha every max(10, |H|) moves        lowers from scratch
  tabu     all moves p +- s e_h, s in {1,2,3}, a     best non-tabu move (aspiration: better     raises incremental,
           random fraction `sample` of them          than the best found); reversing a move on  lowers from scratch
                                                     h is tabu for `tenure` iterations
  ILS      descend as TLS; perturb the best p by     restart every perturbation from the best   raises incremental,
           raising up to k = 5 thresholds in H_P(S)  solution found                             perturbation from scratch
(TLS itself is fs.tls, Algorithm 4.) Lowering moves keep p >= q; raising moves need k(h) < L_h."""
import math, random, time
from fs import TA, inc, phi_max, phi_cost, eval_raise

def scal(v):  # lexicographic tuple -> scalar in primary units (for SA acceptance)
    return v[0] + sum(x * 1e-4 ** (i + 1) for i, x in enumerate(v[1:]))

class Searcher:
    """State of Algorithm 2: the TA state of the current p, the best solution found and the evaluation budget.
    Evaluates moves (h, s) with s in {+-1,+-2,+-3}: raises by resumption (lines 4-5), lowers from scratch
    (lines 6-7). No move is checked for stability or feasibility: every state is TA(G, q, p) (Lemma 1)."""
    def __init__(self, I, phi, budget, time_limit=float('inf')):
        self.I, self.phi, self.budget = I, phi, budget
        self.t_end = time.time() + time_limit
        self.st = TA(I).solve(I['q']); self.p = list(I['q'])
        self.cur = phi(I, self.st.load); self.evals = 1
        self.best = (self.cur, list(self.p), list(self.st.load))

    def left(self): return self.evals < self.budget and time.time() < self.t_end

    def moves(self):
        I = self.I
        out = []
        for h in range(I['m']):
            for s in (1, 2, 3):
                if self.st.k[h] < len(I['ties'][h]): out.append((h, s))
                if self.p[h] - s >= I['q'][h]: out.append((h, -s))
        return out

    def evaluate(self, h, s):
        self.evals += 1
        if s > 0:
            return eval_raise(self.I, self.st, h, s, self.phi)          # Algorithm 3
        p2 = list(self.p); p2[h] += s
        return self.phi(self.I, TA(self.I).solve(p2).load)

    def apply(self, h, s, v=None):
        self.p[h] += s
        if s > 0:
            self.st.log = None; self.st.p[h] = self.p[h]; self.st.run([h])
        else:
            self.st = TA(self.I).solve(self.p)
        self.cur = v if v is not None else self.phi(self.I, self.st.load)
        if self.cur < self.best[0]: self.best = (self.cur, list(self.p), list(self.st.load))

    def result(self): return dict(obj=self.best[0], p=self.best[1], load=self.best[2], evals=self.evals)

# ------------------------------------------------------------------ TLS-T (targeted, then full neighbourhood)
def targeted_hospitals(I, st):
    """H_T(S): hospitals h2 that a resident r prefers to its hospital h, where h is overflowing
    (n(h) > q(h)) and r is matched to h from its overflowing tie, tie k(h)."""
    tgt = set()
    for h in range(I['m']):
        if st.load[h] > I['q'][h] and st.k[h] > 0:
            for r in I['ties'][h][st.k[h] - 1]:
                if st.M[r] == h:
                    for h2 in I['rlist'][r]:
                        if h2 == h: break
                        tgt.add(h2)
    return tgt

def tls_t(I, phi, time_limit=float('inf')):
    """TLS-T (Algorithm 4 with C = H_T(S)): scan the active hospitals of H_T(S) first and fall back to all
    active hospitals only if no targeted move improves. H_T(S) is scanned in the iteration order of a Python
    set of ints, which is deterministic; ties between equally good moves go to the first one scanned."""
    S = Searcher(I, phi, float('inf'), time_limit)
    while True:
        improved = False
        for scope in ('targeted', 'full'):
            hs = targeted_hospitals(I, S.st) if scope == 'targeted' else range(I['m'])
            best = None
            for h in hs:
                if S.st.k[h] >= len(I['ties'][h]): continue
                for s in (1, 2, 3):
                    v = S.evaluate(h, s)
                    if best is None or v < best[0]: best = (v, h, s)
            if best and best[0] < S.cur:
                S.apply(best[1], best[2], best[0]); improved = True; break
        if not improved or not S.left(): return S.result()

# ------------------------------------------------------------------ simulated annealing
def sa(I, phi, budget, accept0=0.5, alpha=0.99, seed=0, time_limit=float('inf')):
    """Simulated annealing over thresholds; tuned: (accept0, alpha) = (0.5, 0.99) MinMax, (0.2, 0.95) cost."""
    rng = random.Random(seed); S = Searcher(I, phi, budget, time_limit)
    # T0 from the mean worsening of up to 50 random moves (counted in the budget)
    ups = []
    for _ in range(min(50, max(1, budget // 10))):
        mv = S.moves()
        if not mv: break
        h, s = rng.choice(mv); d = scal(S.evaluate(h, s)) - scal(S.cur)
        if d > 0: ups.append(d)
    T = (sum(ups) / len(ups) if ups else 1.0) / -math.log(accept0)
    per_T = max(10, I['m'])
    while S.left():
        for _ in range(per_T):
            if not S.left(): break
            mv = S.moves()
            if not mv: return S.result()
            h, s = rng.choice(mv); v = S.evaluate(h, s); d = scal(v) - scal(S.cur)
            if d <= 0 or rng.random() < math.exp(-d / max(T, 1e-12)): S.apply(h, s, v)
        T *= alpha
    return S.result()

# ------------------------------------------------------------------ tabu search
def tabu(I, phi, budget, tenure=10, sample=1.0, seed=0, time_limit=float('inf')):
    """Tabu search over thresholds; tuned: tenure 20 and sample 0.25 (MinMax), tenure round(sqrt|H|) and
    sample 0.25 (MinSum-Cost). The current solution follows the best admissible move even if it is worse."""
    rng = random.Random(seed); S = Searcher(I, phi, budget, time_limit); tabu_until = {}; it = 0
    while S.left():
        it += 1; mv = S.moves()
        if not mv: break
        if sample < 1: mv = rng.sample(mv, max(1, int(sample * len(mv))))
        best = None
        for h, s in mv:
            if not S.left(): break
            v = S.evaluate(h, s)
            is_tabu = tabu_until.get((h, 1 if s > 0 else -1), 0) > it
            if is_tabu and not v < S.best[0]: continue          # aspiration
            if best is None or v < best[0]: best = (v, h, s)
        if best is None: continue
        _, h, s = best; S.apply(h, s, best[0])
        tabu_until[(h, -1 if s > 0 else 1)] = it + tenure        # forbid reversing the move on h
    return S.result()

# ------------------------------------------------------------------ iterated local search (TLS + perturbation)
def ils(I, phi, budget, k=5, seed=0, time_limit=float('inf')):
    """Iterated local search. Perturbation set H_P(S): hospitals that a resident of the last proposed tie of
    an overflowing hospital h prefers to h (all residents of that tie, matched to h or not; all hospitals if
    the set is empty). Up to k of them are raised by a random s in {1,2,3}; then TLS-like descent."""
    rng = random.Random(seed); S = Searcher(I, phi, budget, time_limit)
    def descend():
        while S.left():
            best = None
            for h in range(I['m']):
                if S.st.k[h] >= len(I['ties'][h]): continue
                for s in (1, 2, 3):
                    if not S.left(): break
                    v = S.evaluate(h, s)
                    if best is None or v < best[0]: best = (v, h, s)
            if best and best[0] < S.cur: S.apply(best[1], best[2], best[0])
            else: return
    descend()
    while S.left():
        base_p = list(S.best[1])
        S.p = list(base_p); S.st = TA(I).solve(S.p); S.cur = phi(I, S.st.load); S.evals += 1
        over = [h for h in range(I['m']) if S.st.load[h] > I['q'][h]]
        cand = list({h2 for h in over for r in I['ties'][h][max(0, S.st.k[h] - 1)] for h2 in I['rlist'][r][:I['rrank'][r][h]]} or range(I['m']))
        for h in rng.sample(cand, min(k, len(cand))):
            if S.st.k[h] < len(I['ties'][h]): S.apply(h, rng.randint(1, 3))
        descend()
    return S.result()

# ------------------------------------------------------------------ first-improvement greedy (increases only)
def greedy(I, phi, seed=0):
    """Threshold greedy: apply the first improving raising move in a random order until none improves."""
    rng = random.Random(seed); S = Searcher(I, phi, float('inf'))
    while True:
        mv = [(h, s) for h in range(I['m']) for s in (1, 2, 3) if S.st.k[h] < len(I['ties'][h])]
        rng.shuffle(mv)
        for h, s in mv:
            v = S.evaluate(h, s)
            if v < S.cur: S.apply(h, s, v); break
        else: return S.result()
