"""lab fasteval label_diffs.py: the judge 2026-12-21 15:20:54's print beside the read. Rebuilds one diverse-painter stream with probe.py's own build and lists, per arm, every batch that is not within the read's own check

"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe as Q, numpy as np, json, time, multiprocessing as mp
def one(k):
    X, Y = z.at(k); r = []
    for a, (s, _) in arms.items():
        if logs[a] is None: continue
        L = logs[a][k]; x, y = np.ascontiguousarray(X[s]), np.ascontiguousarray(Y[s]); ex, ey = Q.md5b(x) == L['x_md5'], Q.md5b(y) == L['y_md5']; g = float(x.astype(np.float64).sum()) - L['x_sum']; rel = abs(g) / max(1., np.abs(x).astype(np.float64).sum())
        r.append(dict(arm=a, k=k, word='equal' if ex and ey else 'near' if rel <= 1e-6 else 'OTHER', labels_equal=ey, label_sum_diff=abs(float(y.astype(np.float64).sum()) - L['y_sum']), image_gap_rel=rel))
    return r
if __name__ == '__main__':
    st, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; st in ('DVA8', 'DVA4', 'DVB4') or Q.stop('a diverse-painter stream'); t = time.time(); R2, px, a2, torch = Q.frozen(); Q.pins(); arms = Q.STREAMS[st][1]
    logs = {a: json.load(open(q.replace('SEED', str(seed))))['batches'] if q else None for a, (_, q) in arms.items()}; z = Q.build(st, seed, px, a2, R2)
    with mp.get_context('fork').Pool(4) as p: R = [q for r in p.imap(one, range(Q.N), 5) for q in r]
    J = {}
    for a in arms:
        q = [r for r in R if r['arm'] == a]
        if not q: continue
        c = [sum(r['word'] == w for r in q) for w in ('equal', 'near', 'OTHER')]; f = f'{Q.BIG}/M_{a}_{seed}.npz'; m = np.load(f)['match'].tolist() if os.path.exists(f) else None; d = [r for r in q if r['word'] == 'OTHER' or not r['labels_equal']]; J[a] = dict(counts=c, stored_counts=m, same_as_stored=m is None or m == c, differing=d, above_5000=[r['k'] for r in d if r['label_sum_diff'] > 5000])
        print(f'{a} s{seed}: equal, near, OTHER {c}; the stored batch file says {m}'); [print(f'  batch {r["k"]}: label-sum difference {r["label_sum_diff"]:.0f}{" ABOVE 5 000" if r["label_sum_diff"] > 5000 else ""}, image sum off by {r["image_gap_rel"]:.1e}, {r["word"]}') for r in d]
    json.dump(dict(stream=st, seed=seed, arms=J, code=Q.md5f(os.path.abspath(__file__))), open(out, 'w'), indent=1); print(f'LABEL DIFFS DONE {st} {seed} {time.time() - t:.0f} s')
