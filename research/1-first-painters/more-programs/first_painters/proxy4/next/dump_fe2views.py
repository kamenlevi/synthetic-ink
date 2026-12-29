"""FE2 VIEW DUMP for lab difftable ((196)(A)) and lab readereye ((196)(B)); training side only, the gate's own draws (rng([seed, 8686, k, 0]), k < N) on the frozen train3arms12.
Per pair k (arrays stacked over pairs): B bare host block (17,160,160) uint8; ua / ub painted blocks (view a / view b, before crop placement and normalisation) uint8; Ka / Kb / Sa / Sb (160,160) bool
(label K and own paint support); box the window label block uint8 (binary: 1 ink, 0 bare, 255 unknown); s / sb surface layers (mr_s); w window id; i donor id; NBK neighbour K masks and NBD their drawn d (ragged: NBP = pair of each).
Plus every fe2() call's inputs: S = mean over the donor mask of the donor's MX strength summed over layers (k = F_FE2 x S / KREF_H), s_, |K|, role (a, b, neighbour).
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms12 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); os.path.exists(a.out) and sys.exit('exists')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
F0, CALLS = Q.fe2, []
def fe2w(B, E, m, s_, K): CALLS.append((float(np.asarray(E, np.float64)[:, np.asarray(m, bool)].sum(0).mean()) if np.asarray(m, bool).any() else np.nan, int(s_), int(np.asarray(K, bool).sum()))); return F0(B, E, m, s_, K)
Q.fe2 = fe2w; Q.MODE, Q.LOG = 'FE2', []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); role = []
for k in range(n):
    c0 = len(CALLS); pl.duo(np.random.default_rng([seed, 8686, k, 0])); nn = len(CALLS) - c0; role += [(k, 'a'), (k, 'b')] + [(k, 'n')] * (nn - 2)
L = Q.LOG; len(L) == n or sys.exit('log length')
st = lambda key, dt: np.stack([np.asarray(e[key], dt) for e in L])
NBK = [np.asarray(K_, bool) for e in L for K_, _ in e['NB']]; NBD = [float(d_) for e in L for _, d_ in e['NB']]; NBP = [k for k, e in enumerate(L) for _ in e['NB']]
np.savez_compressed(a.out, B=st('B', np.uint8), ua=st('ua', np.uint8), ub=st('ub', np.uint8), Ka=st('Ka', bool), Kb=st('Kb', bool), Sa=st('Sa', bool), Sb=st('Sb', bool), box=st('box', np.uint8),
    s=np.array([e['s'] for e in L]), sb=np.array([e['sb'] for e in L]), w=np.array([str(e['w']) for e in L]), i=np.array([int(e['i']) for e in L]),
    NBK=np.stack(NBK) if NBK else np.zeros((0, 160, 160), bool), NBD=np.array(NBD), NBP=np.array(NBP, int),
    call_S=np.array([c[0] for c in CALLS]), call_s=np.array([c[1] for c in CALLS]), call_K=np.array([c[2] for c in CALLS]), call_pair=np.array([r_[0] for r_ in role]), call_role=np.array([r_[1] for r_ in role]),
    code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__)), seed=s, F_FE2=Q.F_FE2, KREF_H=Q.KREF_H)
print('DUMPED', n, 'pairs,', len(CALLS), 'fe2 calls, faint S median', float(np.nanmedian([c[0] for c in CALLS])), flush=True)
