"""PLAN3_INCONCLUSIVE.md 3a: main4.py 0fdf2ce5 with ONLY the arms SO (8 painted + 8 blank) and NO (the same 8, scrambled, + 8 blank), no real ink in the batch. Everything else is main4.py's.
A3 main comparison, step 1 (PROPOSAL_A3_v3.md 4, A3_V3_ADDENDUM2.md). 3D-stem reader of width S, trained from scratch on real ink, painted ink or both; scored once on the REAL test half of its cell. Loss, optimiser, schedule, real crops, augmentation, inference and scorer are the frozen ones (a2.py, px.py, run.py), as in real3.py.

INK = folder with ITEMS3_<cell>.npz, A3_<cell>/ (paint4.py's output), LAWS.json, UNIT.npz, INK.json (md5s of all of them).
Batches   R: 8 real + 8 blank | R25: the same, real ink only from the first quarter of the windows | S, S25: real crops 1-4 of R, R25 + 4 painted | N, N25: the same 4 crops, scrambled | R2: 16 real | ADD, ADDN: 8 real + 8 painted / scrambled; always 8 blank crops, the same in every arm of a seed.
Painted crop = uselaw.py at every use: X = clip(B + f * shift_k(D)) inside the halo. Bin .45 / .35 / .20, then item, then ink px. First shift k0 and target strength drawn afresh; a shift too weak for FLOOR is redrawn (at most 50 times), else class and item are drawn again. Scrambled: the same f * shift_k(D), its values shuffled over halo and layers together.
Labels of a painted crop: 1 = the painted letter, 0 = teacher-blank papyrus >= 8 px from it, the rest (also real ink elsewhere in the crop) is ignored.
"""
import argparse, io, json, os, sys, time, zipfile, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, stem3, uselaw as U
ARMS = {'R': (8, 0, None, 100), 'R25': (8, 0, None, 25), 'S': (4, 4, 'ink', 100), 'N': (4, 4, 'mix', 100), 'S25': (4, 4, 'ink', 25), 'N25': (4, 4, 'mix', 25), 'R2': (16, 0, None, 100), 'ADD': (8, 8, 'ink', 100), 'ADDN': (8, 8, 'mix', 100)}; ARMS = {'SO': (0, 8, 'ink', 100), 'NO': (0, 8, 'mix', 100)}                      # real crops, painted crops, kind, % of the windows whose real ink is used
LAWS_MD5 = 'fe30d6a4ce5b68ffb905a63b9f6b32ef'                     # LAWS_V2d.json, the laws of the V2 read
SEEDS, NET, NI = (1, 2, 3), 'HS', 5120; ts = lambda c, s: 1000 * s + zlib.crc32(c.encode()) % 997; FILES = ('main4so.py', 'uselaw.py', 'stem3.py', 'a3data.py', 'items3.py')
def code(): return {f: A.md5f(f'{HERE}/{f}') for f in FILES} | A.PIN | {'unitscore.py': A.US_MD5}
def mv(d, k):
    """dial.mv: integer shift along the layers, zeros in the vacated ones"""
    o = np.zeros_like(d); n = len(d)
    if k == 0: return d.copy()
    if abs(k) < n: o[max(k, 0):n + min(k, 0)] = d[max(-k, 0):n - max(k, 0)]
    return o
class Ink:
    """the painted crops of one cell, ready for use"""
    def __init__(s, d, c, data, D, split_md5, dry):
        import items3; from scipy import ndimage as ndi
        J = json.load(open(f'{d}/INK.json')); PJ = json.load(open(f'{d}/A3_{c}/PAINT_A3_{c}.json')); n = PJ['items']; f = int(c[0]); s.m = 1 - f; assert (dry or not J['dry'] and not PJ['dry'] and n == NI) and PJ['complete'] and (PJ['tag'], PJ['model'], PJ['fold'], PJ['steps']) == (f'A3_{c}', s.m, f, PJ['steps'] if dry else 16) and J['split_md5'] == split_md5 and all(A.md5f(f'{d}/{q}') == h for q, h in J['files'].items()) and J['files'][f'ITEMS3_{c}.npz'] == PJ['items_md5'] and PJ['ckpt_md5'] == J['ckpt'][str(s.m)] and J['laws_uselaw'] == A.md5f(U.__file__), 'REFUSED: painted crops, items, painter or laws differ from INK.json'
        assert A.md5f(f'{d}/LAWS.json') == LAWS_MD5, 'REFUSED: not the laws the gate was read with'
        s.L = json.load(open(f'{d}/LAWS.json')); assert s.L['redraw']['code'] == A.md5f(U.__file__); s.tags = J['tags']; z = np.load(f'{d}/ITEMS3_{c}.npz'); s.I = I = z['items']; q = np.load(f'{d}/UNIT.npz'); P = items3.cg5.Pack(data, f, 'train'); assert P.names == D.names; s.w = [P.names[i] for i in I[:, 6]]; s.sc = [P.w[i]['sample'] for i in I[:, 3]]; assert all(P.segs[a] == P.segs[b] for a, b in I[:, [3, 6]]) and set(s.sc) <= {'PHerc0139', 'PHerc0814'}, 'REFUSED: not painted by the rule the gate tested'
        s.D, s.M, s.lab, s.t = [], [], np.full((n, 160, 160), 255, np.uint8), np.zeros((n, 19)); u = lambda p: p @ q['real'] / (q['ink'] @ q['real'])
        for a in range(0, n, 8 if PJ['dry'] else 128):
            b = f'D_A3_{c}_{a:05d}.npz'; assert A.md5f(f'{d}/A3_{c}/{b}') == PJ['files'][b], 'REFUSED: painted file changed'; y = np.load(f'{d}/A3_{c}/{b}'); dd, of = y['d'], y['off']; assert int(y['first']) == a and dd.dtype == np.int16
            for j in range(len(of) - 1):
                i = a + j; r = I[i]; K, M, T = items3.outline(P, r); h = (slice(r[7], r[7] + 160), slice(r[8], r[8] + 160)); x = dd[:, of[j]:of[j + 1]].copy(); assert x.shape == (17, M.sum()) and K.sum() == r[9]; p = (x / 128.)[:, K[M]].mean(1); s.t[i] = [u(mv(p, k)) for k in range(-9, 10)]
                s.D.append(x); s.M.append(np.packbits(M)); l = s.lab[i]; l[s.allow(D, r[6], P)[h] & (ndi.distance_transform_edt(T < 64) >= 8)] = 0; l[T >= 128] = 1
        assert len(s.D) == n and (s.lab == 1).any((1, 2)).all(); s.by = [np.flatnonzero(I[:, 0] == b) for b in range(3)]; s.al = None; s.n = np.zeros(4, int)
    al = None
    def allow(s, D, h, P):
        s.al = s.al or {}
        if h not in s.al: s.al[h] = A.frozen()[1].allow_of(D.T(P.names[h]), D.P(P.names[h]))
        return s.al[h]
    def use(s, r, mix, cm):
        """one use: -> item index, its crop's voxels inside the halo to add (float), or scrambled ones. r gives every draw; the scrambled arm makes the same draws and shuffles last"""
        for _ in range(100):
            L = s.by[int(np.searchsorted(cm, r.random(), 'right'))]; i = int(L[int(r.random() * len(L))]); k0 = U.shift(r, s.L['depth'][f'{s.m} {s.sc[i]}']); _, _, k, f, red = U.draw(s.L, s.m, s.sc[i], s.t[i], k0, int(r.integers(2 ** 62))); sh = int(r.integers(2 ** 62)); s.n += (1, red > 0, k is None, 0)
            if k is None: continue
            e = f * mv(s.D[i] / 128., k)
            if mix: e = np.random.default_rng(sh).permutation(e.ravel()).reshape(e.shape)
            return i, e, k, f
        raise AssertionError('100 items in a row could not be painted')
    def crop(s, B, i, e):
        """gate's deliver(): B + e inside the halo, rounded and clipped to 8 bit"""
        M = np.unpackbits(s.M[i]).reshape(160, 160).astype(bool); X = np.array(B); X[:, M] = np.clip(np.rint(X[:, M].astype(np.float64) + e), 0, 255).astype(np.uint8); return X
def pool_of(a2, px, D, TU, W, arm, seed, ink):
    nr, ns, kind, pct = ARMS[arm]; st = {w: px.norm_stats(D, [w])[0] for w in set(ink.w)} if ns else None; z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
    class Pool(a2.Pool):
        k = 0
        def painted(s, k):
            X, Y = np.empty((ns, px.NL, px.TR, px.TR), np.float32), np.empty((ns, px.TR, px.TR), np.uint8)
            for j in range(ns):
                r = np.random.default_rng([seed, 7373, k, j]); i, e, _, _ = ink.use(r, kind == 'mix', px.CMIX); u = r.random(5); g, o, tl = r.standard_normal(3) * .1; h = ink.I[i]; C = ink.crop(D.V(ink.w[i])[:, h[7]:h[7] + 160, h[8]:h[8] + 160], i, e); l = ink.lab[i]; p = np.flatnonzero(l == 1); a = int(p[int(u[0] * len(p))]); y, x = (int(np.clip(c - px.TR // 2 + int(q * 33) - 16, 0, px.CR - px.TR)) for c, q in zip(divmod(a, px.CR), u[1:3])); m = st[ink.w[i]]
                v = (C[:, y:y + px.TR, x:x + px.TR].astype(np.float32) - m[0]) / m[1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; b = l[y:y + px.TR, x:x + px.TR]; q = int(u[3] * 4); v = np.rot90(v, q, axes=(1, 2)); b = np.rot90(b, q); X[j] = v[..., ::-1] if u[4] < .5 else v; Y[j] = b[..., ::-1] if u[4] < .5 else b
            return X, Y
        def batch(s, rng):
            X, Y = super().batch(rng); k = s.k; s.k += 1; o = [(X, Y)]
            if nr == 16: x, y = super().batch(np.random.default_rng([seed, 7474, k])); o.append((x[:8], y[:8]))
            if ns: p = s.painted(k)
            if ns == 4: X[4:8], Y[4:8] = p
            if ns == 8 and nr == 0: X[:8], Y[:8] = p                                          # the real crops are drawn as in R, then replaced: the blanks stay R's
            elif ns == 8: o.append(p)
            return tuple(np.concatenate(q) for q in zip(*o)) if len(o) > 1 else (X, Y)
    pool = Pool(D, TU, W)
    if pct < 100: I = set(a2.part(W, pct)); ok = {i for i, n in enumerate(W) if n in I}; pool.ink = [[q for q in L if q[0] in ok] for L in pool.ink]; assert all(pool.ink)
    return pool
def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['prep', 'run']); p.add_argument('data'); p.add_argument('split'); p.add_argument('x', nargs='+'); p.add_argument('--steps', type=int); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); print('precision', stem3.full_precision()); SP = json.load(open(a.split))
    if a.cmd == 'prep': D = A.Data(a.data, int(a.x[0])); A.units(px, D, D.names, f'{a.data}/units_{a.x[0]}.pkl'); print('letters listed,', len(D.names), 'windows'); return
    inkd, out, todo = a.x; assert a.steps and (a.dry or a.steps == 19200 and a.limit is None); assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; import torch; torch.set_num_threads(2); os.makedirs(f'{out}/weights', exist_ok=True); last = ink = None
    for q in todo.split(','):
        arm, c, s = q.split(':'); s = int(s); assert arm in ARMS and c in A.CELLS and s in SEEDS, f'REFUSED: {q}'; nm = f'A3__{arm}__{c}__s{s}'; fp = f'{out}/{nm}.zip'
        if os.path.exists(fp): print('done already', nm); continue
        w = SP['cells'][c]; f = int(c[0])
        if last != c: D = A.Data(a.data, f); TU = A.units(px, D, D.names, f'{a.data}/units_{f}.pkl'); last, ink = c, None
        if ARMS[arm][1] and ink is None: ink = Ink(inkd, c, a.data, D, A.md5f(a.split), a.dry); assert set(ink.w) | {D.names[i] for i in ink.I[:, 3]} <= set(w['train']), 'REFUSED: a painted crop from outside the training half'
        ctr, cte = ({D.seg[n] for n in w[k]} for k in ('train', 'test')); assert not ctr & cte and not set(w['train']) & set(w['test']); W = a2.order(D, TU, ctr, s); assert set(W) == set(w['train']); px.GROUP.clear(); px.GROUP.update({g: g for g in D.seg.values()})
        if ink: ink.n[:] = 0
        t = time.time(); pool = pool_of(a2, px, D, TU, W, arm, ts(c, s), ink); m, loss = a2.train(pool, NET, ts(c, s), a.steps, a.device); dt = stem3.dtypes(m); t1 = time.time(); R = a2.score(a2.Reader(D, m, a.device), c, dict(split=dict(cells={c: dict(test_segs=sorted(cte))})), D, TU, limit=a.limit); R = dict(R, w_win=np.arange(len(R['wins']))); assert set(map(str, R['wins'])) <= set(w['test'])
        meta = dict(reader='A3 3a', net=NET, precision=stem3.precision() | dict(params=dt), arm=arm, cell=c, seed=s, steps=a.steps, dry=a.dry, split=A.md5f(a.split), code=code(), ink=A.md5f(f'{inkd}/INK.json') if ARMS[arm][1] else None, tags=ink.tags if ARMS[arm][1] else [], painted_uses=dict(zip(('drawn', 'redrawn', 'not painted'), ink.n.tolist())) if ARMS[arm][1] else None, train_loss=loss, device=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=[torch.__version__, torch.version.cuda], sec=[t1 - t, time.time() - t1]); b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(meta), **R)
        torch.save(m.state_dict(), f'{out}/weights/{nm}.pt')
        with zipfile.ZipFile(fp + '.tmp', 'w') as z: z.writestr(f'{nm}.npz', b.getvalue())
        os.replace(fp + '.tmp', fp); print(f'RUN {nm}: train {t1 - t:.0f} s, scoring {time.time() - t1:.0f} s, sealed, md5 {A.md5f(fp)}', flush=True)
if __name__ == '__main__': main()
