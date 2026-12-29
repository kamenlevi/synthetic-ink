"""yard.py (lab ownink): SEEN and TWIN, by the First Letters winner's public net.
  yard.py windows SIDE WAY PAIRS SEED STROKES     -> T9 OWNINK/look/NAME.npz, v uint8 (N, 16, 128, 128): made stroke, twin, ground untouched, for every pair, then the bank's strokes at home; NAME_m.npz masks and where every px came from
  yard.py word NAME                               NAME_a.npz (lab ane's guest.py 1fc00f62; chances, inner 96 px or 128 px) -> the two numbers with their errors (by pairs, 95 %)
SEEN = mean chance on the stroke's px, made over at home (all px in one mean). TWIN = mean chance over the px the piece covers, twin less the untouched ground; and twin less the same bare px in their own place (lab breakit 17:17: a patch the net rates low could hide a seam that adds)."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; import own as O; from own import T, inner
D = 'DISK/Prizes/OWNINK/look'
def windows(side, way, n, seed, strokes):
    """first the crops, three a pair (made, twin, the ground untouched); then the strokes of the bank at home: windows whose inner fields cover every ink px used"""
    import maker as M; os.makedirs(D, exist_ok=True); t = time.time(); S = M.Side(json.load(open(f'{O.H}/sides.json'))[side], strokes, seed); X, K, C, U, B = [], [], [], [], []; i = 10 ** 6
    while len(K) < n:
        q = M.make(S, way, i, seed); i += 1
        if inner(q['K']).sum() < 150: continue
        X += [q[v][:16] for v in ('ink', 'twin', 'ground')]; K.append(inner(q['K'])); C.append(inner(q['a'] >= 1)); U.append(inner(q['src'])); B.append(inner(q['srct']))
    K, C, U, B = (np.stack(v) for v in (K, C, U, B)); W2 = O.W ** 2; left = np.zeros((len(S.bank), O.W, O.W), bool); left.reshape(-1)[U[K]] = True; left.reshape(-1)[B[C]] = True; H = []
    for w in range(len(left)):
        for y in range(0, O.W, 96):
            for x in range(0, O.W, 96):
                a, b = (int(np.clip(v - 16, 0, O.W - T)) for v in (y, x))
                if left[w, a + 16:a + 112, b + 16:b + 112].any(): H.append((w, a, b)); X.append(S.bank[w].cut(a, b)[:16])
    f = f'{D}/{side}_{way}_{strokes}_{seed}'; np.savez(f + '.npz', v=np.stack(X), scroll='PHerc 0139'); np.savez(f + '_m.npz', K=K, C=C, U=U, B=B, H=np.array(H), bank=len(S.bank)); print(os.path.basename(f), len(X), 'windows, of them', len(H), 'at home;', len(np.unique(U[K])), 'different px of ink,', f'{time.time() - t:.0f} s')
def word(name):
    A = np.load(f'{D}/{name}_a.npz')['p']; z = np.load(f'{D}/{name}_m.npz'); K, C, U, B = z['K'], z['C'], z['U'], z['B']; n = len(K); assert np.isfinite(A).all(), 'windows without an answer'; home = np.full((int(z['bank']), O.W, O.W), np.nan, np.float32)
    for (w, y, x), a in zip(z['H'], A[3 * n:]): home[w, y + 16:y + 112, x + 16:x + 112] = a
    A = A[:3 * n].reshape(n, 3, 96, 96); h = np.where(K, home.reshape(-1)[np.maximum(U, 0)], 0); ok = ~np.isnan(h); K &= ok; h = np.where(K, h, 0); t = np.where(C, home.reshape(-1)[np.maximum(B, 0)], 0); okt = C & ~np.isnan(t); t = np.where(okt, t, 0); at_home = lambda i: ((A[i, 1] * okt[i]).sum() - t[i].sum()) / okt[i].sum(); s = lambda k, m: (A[:, k] * m).sum((1, 2)); a, b, c, d = s(0, K), h.sum((1, 2)), s(1, C), s(2, C); u = C.sum((1, 2)); r = np.random.default_rng(0); b_ = [r.integers(0, n, n) for _ in range(2000)]
    seen, twin = a.sum() / b.sum(), (c - d).sum() / u.sum(); p = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]; R = dict(name=name, pairs=n, seen=round(float(seen), 3), seen_95=p([a[i].sum() / b[i].sum() for i in b_]), home=round(float(b.sum() / K.sum()), 3), seen_above_floor=round(float((a.sum() / K.sum() - d.sum() / u.sum()) / (b.sum() / K.sum() - d.sum() / u.sum())), 3), quarters_made_and_home=[[round(float(v), 3) for v in np.percentile(q / np.maximum(K.sum((1, 2)), 1), [25, 50, 75])] for q in (a, b)], twin=round(float(twin), 4), twin_95=p([(c - d)[i].sum() / u[i].sum() for i in b_]), ground=round(float(d.sum() / u.sum()), 4), twin_less_itself_at_home=round(float(at_home(np.arange(n))), 4), at_home_95=p([at_home(i) for i in b_[:500]]), note='the net has learned PHerc 0139'); json.dump(R, open(f'{O.H}/out/word_{name}.json', 'w')); print(R)
if __name__ == '__main__':
    a = sys.argv; windows(a[2], a[3], int(a[4]), int(a[5]), int(a[6])) if a[1] == 'windows' else word(a[2])
