import random, itertools
from fs import *
# Example 2 of the article (0-indexed: r1..r5 -> 0..4, h1..h8 -> 0..7)
rl = [[1,2],[0,7],[0,3],[3,5],[3,6,4]]
ties = [[[1],[2]],[[0]],[[0]],[[4,2,3]],[[4]],[[3]],[[4]],[[1]]]
I = make_inst(rl, ties, [1]*8)
s = TA(I).solve(I['q']); print('p=q  q\'-q =', inc(I, s.load), 'phi_max', phi_max(I, s.load))
r = tls(I, phi_max); print('TLS  q\'-q =', inc(I, r['load']), 'phi_max', r['obj'], 'M', r['M'], 'SS', strongly_stable(I, r['M'], [max(a,b) for a,b in zip(I['q'], r['load'])]))
# brute-force MinMax optimum on example (all q' in [q, q+3])
best = min(max(a) for a in itertools.product(range(3), repeat=8)
           if any(True for _ in [0]) and (lambda qq: (lambda st: strongly_stable(I, st.M, qq) and all(st.load[h]<=qq[h] for h in range(8)))(TA(I).solve(qq)))([1+x for x in a]))
print('brute-force MinMax OPT =', best)
# incremental == scratch on admission instances; TLS solutions strongly stable
bad = 0
for seed in range(20):
    I = gen_admission(400, seed)
    a = tls(I, phi_cost, incremental=True); b = tls(I, phi_cost, incremental=False)
    if a['p'] != b['p'] or a['M'] != b['M']: bad += 1
    for res in (a, tls(I, phi_max)):
        assert strongly_stable(I, res['M'], [max(x,y) for x,y in zip(I['q'], res['load'])])
print('incremental vs scratch TLS mismatches:', bad, '/ 20; all TLS outputs strongly stable')
