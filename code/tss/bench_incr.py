import time, random
from fs import *
print('n, H, T, ms/eval scratch, ms/eval incr (undo log), speed-up, identical')
for n in [400, 1600, 6400, 25600, 100000]:
    t0=time.time(); I = gen_admission(n, 9000); tg=time.time()-t0
    st = TA(I).solve(I['q']); rng = random.Random(0)
    moves = [(h, rng.choice([1,2,3])) for h in rng.sample(range(I['m']), min(100, I['m']))]
    t0=time.time(); res_s=[]
    for h,s in moves:
        p=list(I['q']); p[h]+=s; res_s.append(phi_cost(I, TA(I).solve(p).load))
    ts=(time.time()-t0)/len(moves)
    t0=time.time(); res_i=[]
    for h,s in moves:
        st.log=[]; old=st.p[h]; st.p[h]=old+s; st.run([h]); res_i.append(phi_cost(I, st.load)); st.undo(); st.p[h]=old
    ti=(time.time()-t0)/len(moves)
    print(n, I['m'], I['T'], f'{ts*1e3:.2f}', f'{ti*1e3:.3f}', f'x{ts/ti:.0f}', res_s==res_i, f'(gen {tg:.1f}s)', flush=True)
