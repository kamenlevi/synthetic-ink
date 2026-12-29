"""The critic: can a small classifier tell a real letter from a painted one with the SAME outline? (the lead 4a / 4d, for our 'practically indistinguishable'.) Public TRAIN, training halves of A only, fit_dials.py's letter cache; no reader, no score, V2 / the 33 windows / 0211 not opened. Diagnosis, never a result.
A PAIR = the real crop at its own place and the painted letter (same outline, same mask) on its bare spot. Each view shows a critic only one part, with the same px for both members, so the letter's shape gives nothing away:
 ground   papyrus outside the halo, away from all ink: THE CONTROL. If this beats .5, the two SPOTS differ, and the other views may owe that much to the spot
 depth    17 numbers: mean of each layer inside the outline minus nearby blank                        (logistic)
 layers   how the layers move together inside the outline, 136 correlations, minus the same nearby     (logistic): ink against the papyrus's own structure
 inside   texture inside the outline, every layer's mean taken away                                   (small CNN)
 edge     from 3 px inside to 14 px outside the outline, away from other ink, means taken away         (small CNN)
 letter   outline + halo, away from other ink, nothing taken away but the nearby blank's mean          (small CNN)
 crop     the whole crop with its neighbours: LAYOUT, not ink                                          (small CNN)
SCORE: share of pairs in which the critic gives the real one the higher value; .5 = can't tell. Three folds cut by PLACE, counting BOTH places of a pair, the real letter's and the bare spot's: a training pair that shares either place with any test pair is left out (the checker's catch, 16:54: cut by the letter's place alone, 20 % of test pairs had their spot's place in training). Range: 95 %, places redrawn. One fixed recipe, no tuning, nothing picked.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np; from multiprocessing import get_context
VIEWS = ('ground', 'depth', 'layers', 'inside', 'edge', 'letter', 'crop'); NUM = ('depth', 'layers'); FOLDS = 3; C = slice(16, 144); IU = np.triu_indices(17, 1)
def pair(d, x, kind, V, q0):
    z = dict(np.load(f"{d}/{x['f']}")); K, M, st = z['K'], z['M'], z['st']
    if kind == 'USED' and V.get('module') == 'dials2': import dials2 as L
    else: import dials as L
    if kind == 'RAW': P = L.crop(z['B'], M, z['D'] / 128.)
    elif kind == 'USED': P = L.crop(z['B'], M, L.ink(z['D'] / 128., M, K, z['B'], st[1][1], q0, L.draw(V, f"{x['m']} {x['sc']}", x['sc'], x['cls'], np.random.default_rng([1513, x['id']]))))
    R = (z['V'].astype(np.float32) - np.float32(st[0][0])) / np.float32(st[0][1])
    if kind == 'NULL': P, N2 = R, z['N']
    else: P, N2 = (P.astype(np.float32) - np.float32(st[1][0])) / np.float32(st[1][1]), z['Nh']
    return np.clip(R, -8, 8), np.clip(P, -8, 8), K, M, z['N'], N2, z['free']
def view(v, X, K, M, N, free, sd):
    """one crop, one view -> float16 (17,64,64) for the CNN (128 px, 2 x 2 averaged) or a vector"""
    if v == 'depth': return (X[:, K].mean(1) - X[:, N].mean(1)).astype(np.float32)
    if v == 'layers': return (np.corrcoef(X[:, K])[IU] - np.corrcoef(X[:, N])[IU]).astype(np.float32)
    S = dict(ground=free & ~M & (sd > 14), inside=K, edge=free & (sd > -3) & (sd <= 14), letter=K | (M & free), crop=np.ones(K.shape, bool))[v]; m = X[:, S].mean(1) if v in ('inside', 'edge', 'ground') and S.any() else X[:, N].mean(1); Y = np.where(S, X - m[:, None, None], 0.)[:, C, C]; return Y.reshape(17, 64, 2, 64, 2).mean((2, 4)).astype(np.float16)
def build(d, J, kind, v, V, q0):
    A, B = [], []
    for x in J: R, P, K, M, N, N2, free = pair(d, x, kind, V, q0); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); A.append(view(v, R, K, M, N, free, sd)); B.append(view(v, P, K, M, N2, free, sd))
    return np.stack(A), np.stack(B)
def clean(J, hosts, te):
    """training pairs that share neither place with the test pairs"""
    a = np.array([x['place'] for x in J]); b = np.array([hosts[x['id']] for x in J]); T = set(a[te]) | set(b[te]); return np.array([i for i in range(len(J)) if a[i] not in T and b[i] not in T])
def folds(J):
    """places dealt to three folds, per scroll"""
    r = np.random.default_rng(1616); o = {}
    for s in sorted({x['sc'] for x in J}): p = sorted({x['place'] for x in J if x['sc'] == s}); o |= {p[j]: i % FOLDS for i, j in enumerate(r.permutation(len(p)))}
    return np.array([o[x['place']] for x in J])
def logistic(A, B, tr, te):
    import torch; D = np.concatenate([A[tr], B[tr]]); m, s = D.mean(0), D.std(0) + 1e-6; X = torch.tensor((D - m) / s, dtype=torch.float64); y = torch.cat([torch.ones(len(tr)), torch.zeros(len(tr))]).double(); w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True); o = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn='strong_wolfe')
    def f(): o.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + .01 * (w ** 2).sum(); l.backward(); return l
    o.step(f); w = w.detach().numpy(); return ((A[te] - m) / s) @ w, ((B[te] - m) / s) @ w
def cnn(A, B, tr, te, seed, epochs):
    import torch, torch.nn as nn; torch.manual_seed(seed); r = np.random.default_rng(seed); c = lambda a, b, s=1: [nn.Conv2d(a, b, 3, padding=1, stride=s, bias=False), nn.BatchNorm2d(b), nn.ReLU()]; net = nn.Sequential(*c(17, 24), *c(24, 32, 2), *c(32, 48, 2), *c(48, 64, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(64, 1)); o = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2); n = len(tr); T = epochs * (n // 32); sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=T + 1); k = 0
    for e in range(epochs):
        for b in np.array_split(r.permutation(tr), n // 32):                        # both members of a pair in the same step, turned the same way
            X = torch.from_numpy(np.concatenate([A[b], B[b]]).astype(np.float32)); t, g = int(r.integers(4)), r.random() < .5; X = torch.rot90(X, t, (2, 3)); X = X.flip(3) if g else X; y = torch.cat([torch.ones(len(b)), torch.zeros(len(b))]); l = nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], y); o.zero_grad(set_to_none=True); l.backward(); o.step(); sch.step(); k += 1
    net.eval(); f = lambda Z: np.concatenate([sum(net(torch.rot90(torch.from_numpy(Z[i:i + 64].astype(np.float32)), t, (2, 3)))[:, 0] for t in range(4)).numpy() for i in range(0, len(Z), 64)])
    with torch.no_grad(): return f(A[te]), f(B[te])
def job(a):
    d, J, kind, v, V, q0, epochs, hosts = a; import torch; torch.set_num_threads(2); cv2.setNumThreads(1); t = time.time(); A, B = build(d, J, kind, v, V, q0); F = folds(J)
    if kind == 'NULL': s = np.random.default_rng(99).random(len(J)) < .5; s = s.reshape((-1,) + (1,) * (A.ndim - 1)); r = np.random.default_rng(98).permutation(len(J)); B = A[r]; A, B = np.where(s, A, B), np.where(s, B, A)
    a_, b_ = np.zeros(len(J)), np.zeros(len(J))
    size = []
    for f in range(FOLDS): te = np.flatnonzero(F == f); tr = clean(J, hosts, te); size.append(len(tr)); a_[te], b_[te] = logistic(A, B, tr, te) if v in NUM else cnn(A, B, tr, te, 100 * f + VIEWS.index(v), epochs)
    return kind, v, ((a_ > b_) + .5 * (a_ == b_)), time.time() - t, size
def rng(w, J, ok=None, n=2000):
    """share of pairs won, places redrawn"""
    ok = np.ones(len(w), bool) if ok is None else ok; g = np.unique([x['place'] for x in J], return_inverse=True)[1][ok]; k = np.unique(g, return_inverse=True)[1]; h = np.bincount(k).astype(float); s = np.bincount(k, w[ok]); r = np.random.default_rng(5); i = r.integers(len(h), size=(n, len(h))); z = s[i].sum(1) / h[i].sum(1); return [float(s.sum() / h.sum()), *map(float, np.percentile(z, [2.5, 97.5])), int(ok.sum()), len(h)]
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('cache', 'out', 'kinds')]; p.add_argument('--views', default=','.join(VIEWS)); p.add_argument('--version'); p.add_argument('--procs', type=int, default=5); p.add_argument('--limit', type=int); p.add_argument('--epochs', type=int, default=12); a = p.parse_args(); import diag_ct as Q1, hashlib; J = json.load(open(f'{a.cache}/LETTERS.json'))['letters']; V = json.load(open(a.version)) if a.version else None; assert 'USED' not in a.kinds or V, 'REFUSED: USED needs --version'
    if V: J = [x for x in J if x['id'] not in set(V['made']['ids'])]                # letters the dials were fitted on are left out
    if a.limit: J = [J[i] for i in sorted(np.random.default_rng(3).permutation(len(J))[:a.limit])]
    hosts = {int(k): v[0] for k, v in json.load(open(f'{a.cache}/HOSTS.json')).items()} if os.path.exists(f'{a.cache}/HOSTS.json') else {x['id']: x['place'] for x in J}; q0 = Q1.lean(np.load(f'{a.cache}/unit.npy'))[0]; T = [(a.cache, J, k, v, V, q0, a.epochs, hosts) for q in a.kinds.split(',') for k, s in [(q.split(':') + [''])[:2]] for v in a.views.split(',') if not s or v in s.split('+')]; O = {}; print(f'{len(J)} pairs, {len({x["place"] for x in J})} places. Diagnosis only. .5 = the critic cannot tell real from painted.', flush=True); cl, sc, m = (np.array([x[k] for x in J]) for k in ('cls', 'sc', 'm'))
    with get_context('spawn').Pool(a.procs) as P:
        for k, v, w, t, size in P.imap_unordered(job, T):
            o = O[f'{k} {v}'] = dict(all=rng(w, J), cls={str(c): rng(w, J, cl == c) for c in range(3)}, scroll={s: rng(w, J, sc == s) for s in sorted(set(sc))}, painter={str(q): rng(w, J, m == q) for q in sorted(set(m))}, won=[[x['id'], float(z)] for x, z in zip(J, w)], training_pairs=size); f = lambda z: f'{z[0]:.3f} [{z[1]:.3f}, {z[2]:.3f}]'; print(f'{k:5s} {v:7s} {f(o["all"])}   faint / mid / strong ' + ' / '.join(f'{o["cls"][c][0]:.2f}' for c in '012') + '   ' + '  '.join(f'{s} {z[0]:.2f}' for s, z in o['scroll'].items()) + '   ' + '  '.join(f'painter {s} {z[0]:.2f}' for s, z in o['painter'].items()) + f'   training pairs {size}, {t:.0f} s', flush=True); json.dump(dict(R=O, pairs=len(J), version=V and V.get('made'), code=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()), open(a.out, 'w'))
if __name__ == '__main__': main()
