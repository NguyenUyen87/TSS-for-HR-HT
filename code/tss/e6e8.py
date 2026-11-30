"""Admission rules with fixed quotas (Sect. 5.7 of the article): student-proposing deferred acceptance with
single tie-breaking (STB), the Vietnamese tie-breaking rule and the Hungarian rule, and the metrics of Table 11.
usage: python e6e8.py e8 <S1|S2> <nseeds>"""
import sys, csv, random
from fs import *

# ------------------------------------------------------------------ admission rules with fixed quotas
def da_strict(I, key):
    """student-proposing DA; key(r, h) smaller = higher priority at h"""
    nxt = [0] * I['n']; held = [[] for _ in range(I['m'])]; free = list(range(I['n']))
    while free:
        r = free.pop()
        if nxt[r] >= len(I['rlist'][r]): continue
        h = I['rlist'][r][nxt[r]]; nxt[r] += 1
        held[h].append(r)
        if len(held[h]) > I['q'][h]:
            held[h].sort(key=lambda x: key(x, h)); free.append(held[h].pop())
    M = [-1] * I['n']
    for h in range(I['m']):
        for r in held[h]: M[r] = h
    return M

def rule_stb(I, rng):
    lot = [rng.random() for _ in range(I['n'])]
    return da_strict(I, lambda r, h: (I['tie_of'][h][r], lot[r]))

def rule_vn2026(I, rng):
    """Vietnamese rule (Circular 06/2026, Art. 15(3)(c), as amended from 2027): equal score -> higher preference rank
    -> lottery; the 2026 criterion of lower bonus points does not apply, as the instances have no bonus points"""
    lot = [rng.random() for _ in range(I['n'])]
    return da_strict(I, lambda r, h: (I['tie_of'][h][r], I['rrank'][r][h], lot[r]))

def rule_hungarian(I):
    """student-proposing; a program keeps the longest prefix of whole score groups that fits its quota"""
    nxt = [0] * I['n']; held = [set() for _ in range(I['m'])]; free = list(range(I['n']))
    limit = [10 ** 9] * I['m']                      # first rejected score group: the score-limit only rises
    while free:
        r = free.pop()
        if nxt[r] >= len(I['rlist'][r]): continue
        h = I['rlist'][r][nxt[r]]; nxt[r] += 1
        if I['tie_of'][h][r] >= limit[h]: free.append(r); continue
        held[h].add(r)
        grp = {}
        for x in held[h]: grp.setdefault(I['tie_of'][h][x], []).append(x)
        keep = 0; ok = set()
        for t in sorted(grp):
            if keep + len(grp[t]) <= I['q'][h]: keep += len(grp[t]); ok.update(grp[t])
            else: limit[h] = min(limit[h], t); break
        for x in held[h] - ok: free.append(x)
        held[h] = ok
    M = [-1] * I['n']
    for h in range(I['m']):
        for r in held[h]: M[r] = h
    return M

def metrics(I, M):
    load = [0] * I['m']; worst = [-1] * I['m']
    for r, h in enumerate(M):
        if h >= 0: load[h] += 1; worst[h] = max(worst[h], I['tie_of'][h][r])
    unfair = empty = 0
    for r in range(I['n']):
        u = e = False
        for h in I['rlist'][r]:
            if M[r] == h: break
            if I['tie_of'][h][r] <= worst[h]: u = True          # rejected while an equal-or-lower score is admitted
            if load[h] < I['q'][h]: e = True
        unfair += u; empty += e
    m = sum(h >= 0 for h in M)
    return dict(matched=m, filled=100 * m / sum(I['q']), unfair=unfair, empty_seat=empty)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'e8':
        sc = sys.argv[2]; ns = int(sys.argv[3])
        w = csv.writer(open(f'E8_rules_{sc}.csv', 'w', newline=''))
        w.writerow(['scenario', 'seed', 'rule', 'capacity', 'matched', 'filled_pct', 'unfair', 'empty_seat', 'extra_seats'])
        for seed in range(7000, 7000 + ns):
            I = gen_admission({'S1': 100, 'S2': 400}[sc], seed)
            rng = random.Random(seed)
            for name, M in (('STB lottery', rule_stb(I, rng)), ('Vietnamese 2026 rule', rule_vn2026(I, rng)), ('Hungarian rule', rule_hungarian(I))):
                mt = metrics(I, M); w.writerow([sc, seed, name, sum(I['q']), mt['matched'], mt['filled'], mt['unfair'], mt['empty_seat'], 0])
            s0 = TA(I).solve(I['q'])                                   # strong stability with extra seats (MinSum alg.)
            mt = metrics(dict(I, q=s0.qprime()), s0.M)
            w.writerow([sc, seed, 'Strong stability + MinSum seats', sum(I['q']), mt['matched'], 100 * mt['matched'] / sum(I['q']), mt['unfair'], mt['empty_seat'], sum(inc(I, s0.load))])
            print('E8', sc, seed, 'done', flush=True)
