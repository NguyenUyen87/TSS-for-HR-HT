import pandas as pd, json
t = pd.read_csv('E3_tuning.csv'); out = {}
for on in ('minmax', 'cost'):
    out[on] = {}
    for m in ('SA', 'tabu'):
        g = t[(t.objective == on) & (t.method == m)].groupby('params').rel_obj.mean().sort_values()
        print(on, m, '\n', g.head(4).to_string())
        p = json.loads(g.index[0])
        if m == 'tabu' and p['tenure'] != 'sqrtH': p['tenure'] = int(p['tenure'])
        out[on][m] = p
json.dump(out, open('tuned.json', 'w'), indent=1); print(out)
