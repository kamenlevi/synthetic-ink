"""(a) our 240 TRAIN windows vs DEV / TEST / reserve surfaces (whole segments, geometry only; roles from READERWORK8 SPLIT.json + LIST_b0c.json + DEVSEGS in d1_fetch.py); (b) surface components of the 240 windows at several thresholds."""
import sys, json, re, ast, collections, numpy as np; sys.argv = ['x', 'LABS/TUNERS/data', '/dev/null']; sys.path.insert(0, 'LABS/first_painters/code'); import winclean as w
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
A = 'LABS/READERWORK/ds'; spl = {s['seg']: s['split'] for s in json.load(open(f'{A}/SPLIT.json'))['segments']}; RES = {s for v in json.load(open(f'{A}/LIST_b0c.json'))['reserved'].values() for s in v}
DEV = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{A}/d1_fetch.py').read(), re.S).group(1))); TEST = {s for s, v in spl.items() if v == 'TEST'}; print('DEV', len(DEV), 'TEST', len(TEST), 'reserve', len(RES))
def vs(win, segs):
    h = w.H[w.key(win)]; i = w.cid[win]; q = h['hits'][h['st'][i]:h['st'][i + 1]]; return len(np.unique(q[np.isin(h['seg'][q[:, 2]], list(segs)), 1])) / max(int(h['npt'][i]), 1) if len(q) else 0.
N = [n for n in w.W if n not in w.miss]; R = {r: {n for n in N if vs(n, s) >= .01} for r, s in (('DEV', DEV), ('TEST', TEST), ('reserve', RES))}; bad = set().union(*R.values())
import os; I = json.load(open(json.load(open(f'{w.S}/code/proxy/cfg_tp_NULL.json'))['bank'] + '/INDEX.json'))['items']; cnt = lambda T: {b: sum(q['strength'] == b and q['win'] in T for q in I) for b in ('faint', 'mid', 'strong')}
print('windows overlapping', {r: len(v) for r, v in R.items()}, 'any', len(bad), '| kept', len(N) - len(bad), 'letters kept', cnt(set(N) - bad), 'of', cnt(set(N)))
keep = [n for n in N if n not in bad]
for nm, L in (('all 240', N), ('without DEV / TEST / reserve overlap', keep)):
    ix = {n: i for i, n in enumerate(L)}; sid = collections.defaultdict(list); [sid[w.W[n]['seg']].append(n) for n in L]
    for th in (.01, .05, .30):
        e = [(i, i2) for seg in sid for a in sid[seg] for i, i2 in [(ix[a], ix[sid[seg][0]])]]
        for n in L:
            h = w.H[w.key(n)]; i = w.cid[n]; q = h['hits'][h['st'][i]:h['st'][i + 1]]
            for m in L:
                if m != n and w.key(m) == w.key(n) and len(q) and (q[:, 2] == w.cid[m]).any() and len(np.unique(q[q[:, 2] == w.cid[m], 1])) / h['npt'][i] >= th: e.append((ix[n], ix[m]))
        r, c = zip(*e); k, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), (len(L),) * 2), directed=False); sz = sorted(collections.Counter(lab).values(), reverse=True); print(nm, f'components at >= {th}: {k}, largest {sz[:6]} windows')
