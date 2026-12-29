"""lab learned4 list139.py: the 0139 windows a painter may learn from, with WHOLE PIECES held out (the judge 22 Dec 07:51:55). Pieces that share a place stay on one side. Four groups of pieces, each held out once. Writes out/LIST_S139.json"""
import numpy as np, json, hashlib; H = 'LABS/'; f = f'{H}/ink139/big/META.npz'; M = np.load(f); w, p = M['win'].astype(str), M['place'].astype(str); pc = np.array([v.split('_')[2] for v in w]); P = sorted(set(pc)); par = {q: q for q in P}
def top(q):
    while par[q] != q: q = par[q]
    return q
for k in sorted(set(p)):
    s = sorted(set(pc[p == k])); [par.__setitem__(top(q), top(s[0])) for q in s[1:]]
G = {}; [G.setdefault(top(q), []).append(q) for q in P]; r = np.random.default_rng(972212); ks = [sorted(G)[i] for i in r.permutation(len(G))]; ks.sort(key=lambda k: -int(np.isin(pc, G[k]).sum())); F = [[] for _ in range(4)]; n = [0] * 4
for k in ks: i = int(np.argmin(n)); F[i] += [str(q) for q in G[k]]; n[i] += int(np.isin(pc, G[k]).sum())          # biggest first into the emptiest group
fold = np.array([next(i for i in range(4) if q in F[i]) for q in pc]); assert all(not set(p[fold == i]) & set(p[fold != i]) for i in range(4))
d = dict(source=f, source_md5=hashlib.md5(open(f, 'rb').read()).hexdigest(), rule='four groups of whole pieces; each group is held out once, the painter then learns from the other three only', groups=F, windows=[dict(win=str(v), piece=str(v.split('_')[2]), places=[str(q) for q in sorted(set(p[w == v]))], crops=int((w == v).sum()), group=int(fold[w == v][0])) for v in sorted(set(w))]); json.dump(d, open(f'{H}/learned4/out/LIST_S139.json', 'w'), indent=1); print(len(P), 'pieces', len(set(w)), 'windows', len(w), 'crops;', [(g, m, len(set(p[fold == i]))) for i, (g, m) in enumerate(zip(F, n))], '(pieces, crops, places)')
