import random, time, json
from fs import *
from ext import *
from e6e8 import rule_stb, rule_vn2026, metrics
tuned = json.load(open('../../results/rerun_2026-11-04/tune_fix/tuned.json'))
bad = []; OPT = {}
for n in (100, 400):
    for seed in range(7000, 7006):
        I = gen_admission(n, seed); s0 = TA(I).solve(I['q']); k = sum(inc(I, s0.load))
        if k == 0: continue
        for on, phi in (('minmax', phi_max), ('cost', phi_cost)):
            opt = ilp(I, on, 60); OPT[f'{n},{seed},{on}'] = round(opt['obj'])
            B = tls(I, phi)['evals']
            for meth in ('ls', 'sa', 'tabu'):
                prm = tuned[on]['SA'] if meth == 'sa' else (dict(tuned[on]['tabu']) if meth == 'tabu' else {})
                if prm.get('tenure') == 'sqrtH': prm['tenure'] = max(1, round(I['m'] ** .5))
                r = qsearch(I, phi, 10 * B, meth, seed, **prm)
                if r['obj_lowered'][0] < round(opt['obj']): bad.append(('qsearch below OPT', meth))
            g = greedy_marginal(I, phi)
            if not g['done'] or g['obj'][0] < round(opt['obj']): bad.append(('greedy', n, seed, on))
        # F3 / E14
        rng = random.Random(seed); Mstb = rule_stb(I, rng); Mvn = rule_vn2026(I, random.Random(seed))
        for Bud in (0, k):
            r = min_unfair_ilp(I, Bud, 60)
            ld = [0]*I['m']
            for h in r['M']:
                if h >= 0: ld[h] += 1
            qq = [max(a, b) for a, b in zip(I['q'], ld)]
            if sum(qq) - sum(I['q']) > Bud or not is_weakly_stable(I, r['M'], qq): bad.append(('F3 ws', n, seed, Bud))
            u = unfair_count(I, r['M'])
            if Bud == 0 and u > unfair_count(I, Mstb): bad.append(('F3 > STB', n, seed))
            if Bud == k and u != 0: bad.append(('F3 B=k not 0', n, seed, u))
        Ms, cyc = sic(I, Mstb)
        if not is_weakly_stable(I, Ms, I['q']) or any(Ms[r] != Mstb[r] and Mstb[r] >= 0 and (Ms[r] < 0 or I['rrank'][r][Ms[r]] > I['rrank'][r][Mstb[r]]) for r in range(I['n'])):
            bad.append(('SIC', n, seed))
        if hybrid_rule(I, 0, random.Random(seed + 1)) != rule_vn2026(I, random.Random(seed + 1)): bad.append(('hybrid0 != VN', n, seed))
        Mf = hybrid_rule(I, float('inf'), random.Random(seed))
        ld = [0]*I['m']
        for h in Mf:
            if h >= 0: ld[h] += 1
        if not strongly_stable(I, Mf, [max(a,b) for a,b in zip(I['q'], ld)]): bad.append(('flexible not SS', n, seed))
        print(n, seed, 'k', k, 'unfair STB/SIC/F3:', unfair_count(I, Mstb), unfair_count(I, Ms), unfair_count(I, min_unfair_ilp(I, 0, 60)['M']), 'cycles', cyc, flush=True)
print('PROBLEMS:', bad)
