"""ground.py (lab ink0211, Atra v11): 0211's own papyrus as bare crops, only where the judge's ground map says 1 or 2 (work/ground/GROUND.npz 52624e48, the judge 13:42:23; the checker's PASS 13:43:35).
  ground.py test                processor, made-up pieces
  ground.py make OUT N          writes x.npy y.npy pair.npy src.npy INFO.json
One crop: 17 x 256 x 256 as lab screen0211's maker opens a piece (its own code, render and mask by md5, half layer cured); every px that isn't 1 or 2 in the judge's map (readable papyrus, the strip between, closed), outside the checker's mask or without scan data = 0 in ALL LAYERS and 255 in y.
y: 0 = the judge's 1, likely bare; 255 = the judge's 2, argus3's strongest 5 % with a rim: 0211's own unseen ink may lie there and must not be taught as 'not ink'. Ink may be laid in on both. Nothing is ever called ink. Counts only; no map value, no picture is printed."""
import os, sys, json, hashlib; os.environ.setdefault('OMP_NUM_THREADS', '1'); SC = 'LABS/area0211/screen'; sys.path[:0] = [SC, os.path.dirname(SC)]
import numpy as np; T, SEED = 256, 90211; md5 = lambda f: (lambda h, o: ([h.update(b) for b in iter(lambda: o.read(1 << 22), b'')], h.hexdigest())[1])(hashlib.md5(), open(f, 'rb'))
GD = 'LABS/checks/work/ground'; PINS = {'GROUND.npz': '52624e48f0e8d0cee829454eff58c564', 'ground.py': 'a23709f3966683a8f5ae816fa304d2f8'}
def label(g, vis):
    """g: the judge's map in px of the render, vis: px with scan data inside the checker's mask -> y, open px"""
    o = vis & ((g == 1) | (g == 2)); return np.where(o & (g == 1), 0, 255).astype(np.uint8), o
def corners(y, n, r, tries=60):
    """n corners whose crop is at least 40 % bare, no two closer than 64 px while there is room"""
    H, W = y.shape; o = []
    if min(H, W) < T: return o
    for i in range(n * tries):
        if len(o) == n: break
        p = int(r.integers(H - T + 1)), int(r.integers(W - T + 1)); q = y[p[0]:p[0] + T, p[1]:p[1] + T]
        if (q == 0).mean() >= .4 and all(max(abs(p[0] - a), abs(p[1] - b)) >= (64 if i < n * tries // 2 else 24) for a, b in o): o.append(p)
    return o
def crop(V, vis, y, p): s = np.s_[p[0]:p[0] + T, p[1]:p[1] + T]; x = np.where(vis[s], np.maximum(V[(slice(None), *s)], 1), 0).astype(np.uint8); return x, y[s].copy()
class Stream:
    """a .npy written crop by crop, so that memory holds one piece only; the header is written last, over its own room of 128 bytes"""
    def __init__(s, f): s.f, s.n, s.h = open(f, 'wb'), 0, []; s.f.write(b' ' * 128)
    def append(s, x): assert x.shape == (17, T, T) and x.dtype == np.uint8; s.f.write(np.ascontiguousarray(x).tobytes()); s.n += 1; s.h.append((x == 0).all(0).mean())
    def close(s):
        import io; b = io.BytesIO(); np.lib.format.write_array_header_1_0(b, dict(descr='|u1', fortran_order=False, shape=(s.n, 17, T, T))); assert len(b.getvalue()) == 128; s.f.seek(0); s.f.write(b.getvalue()); s.f.close()
def pad(V, a, vis): h, w = vis.shape; q = ((0, max(T - h, 0)), (0, max(T - w, 0))); return np.pad(V, ((0, 0), *q)), np.pad(a, q), np.pad(vis, q)
def build(L, get, N, say=print, X=None):
    """get(name) -> (17 layers, the judge's map in px, visible px). Crops shared by open area; every piece with room gives at least one"""
    Y, S, tot, B = [], [], 0, {}; X = [] if X is None else X
    for n in sorted(L): B[n] = int(get(n, True))
    t = sum(B.values())
    for i, n in enumerate(sorted(L)):
        V, g, vis = pad(*get(n, False)); y, o = label(g, vis); tot += int((y == 0).sum()); C = corners(y, int(np.ceil(N * B[n] / t)), np.random.default_rng([SEED, i]))
        for p in C: x, q = crop(V, o, y, p); X.append(x); Y.append(q); S.append(f'{n}|{p[0]}|{p[1]}')
    Y = np.stack(Y); say(f'{len(L)} pieces, {tot * 9.362e-4 ** 2:.1f} cm2 bare, {len(Y)} crops on {len({s.split("|")[0] for s in S})} pieces; of a crop {(Y == 0).mean():.0%} bare, {np.mean(X.h if isinstance(X, Stream) else [(x == 0).all(0).mean() for x in X]):.0%} blank'); return X, Y, np.array(S)
def write(out, X, Y, S, name, what, **more):
    if X is not None: os.makedirs(out); np.save(f'{out}/x.npy', X)
    np.save(f'{out}/y.npy', Y); np.save(f'{out}/src.npy', S); np.save(f'{out}/pair.npy', np.full(len(Y), -1, np.int32)); json.dump(dict(name=name, what=what, x_md5=md5(f'{out}/x.npy'), y_md5=md5(f'{out}/y.npy'), code=md5(os.path.abspath(__file__)), **more), open(f'{out}/INFO.json', 'w'), indent=1)
def make(out, N):
    import maker0211 as K, importlib.util as iu; assert all(md5(f'{GD}/{f}') == m for f, m in PINS.items()), "the judge's map changed"; p = iu.spec_from_file_location('extground', f'{GD}/ground.py'); E = iu.module_from_spec(p); p.loader.exec_module(E); Z = np.load(f'{GD}/GROUND.npz'); L = [n for n in Z.files if (Z[n] == 1).any()]
    assert len(L) == 148 and set(L) <= set(K.names()) and not any(t in n for n in L for t in ('PLACE_F', 'PLACE_D', 'PLACE_E', 'PLACE_H')), 'other pieces than the 148'; b, I = K.blanks(), K.checked('first')
    def get(n, only):
        if only: return int((Z[n] == 1).sum())
        V, vis = K.opened(n, 'first', b, I); g = E.px(n, *vis.shape); assert g.shape == vis.shape, (n, g.shape, vis.shape); return V, g, vis
    os.makedirs(out); W = Stream(f'{out}/x.npy'); _, Y, S = build(L, get, int(N), print, W); W.close(); X = np.load(f'{out}/x.npy', mmap_mode='r'); assert len(X) == len(Y) == len(S); assert (Y != 1).all() and all((y[(x == 0).all(0)] == 255).all() for x, y in zip(X, Y))
    for x, y, s in zip(X, Y, S):          # once more from the stored crops, straight against the judge's cells: nothing outside 1 and 2 shows, only 1 is bare
        n, r, c = s.split('|'); r, c = int(r), int(c); g = np.pad(E.px(n, 10 ** 6, 10 ** 6), T)[T + r:2 * T + r, T + c:2 * T + c]; assert not (x != 0).any(0)[~np.isin(g, (1, 2))].any() and (g[y == 0] == 1).all(), (s, 'shows more than the ground')
    write(out, None, Y, S, 'INK0211_ground', "0211's own papyrus, likely bare; possible ink left out", grounds=sorted({s.split('|')[0] for s in S}), donors=[], ground=PINS); import resource; print(f'every crop checked against the map; at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB')
def test():
    r = np.random.default_rng(2); P = {}; ok = []; tell = lambda m, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', m))
    for i in range(4): h, w = [(700, 900), (400, 1200), (300, 200), (1000, 600)][i]; g = np.ones((h, w), np.uint8); g[h // 2:h // 2 + 48, 96:200] = 2; g[-64:] = 4; g[-88:-64] = 3; v = np.ones((h, w), bool); v[:, :48] = False; P[f'p{i}'] = r.integers(0, 220, (17, h, w)).astype(np.uint8), g, v
    get = lambda n, only: int((P[n][1] == 1).sum()) if only else P[n]; X, Y, S = build(sorted(P), get, 40); X = np.stack(X); hid = (X == 0).all(1); good = True; seen = 0
    tell(f'{len(X)} crops, form', len(X) >= 20 and X.shape[1:] == (17, T, T) and X.dtype == Y.dtype == np.uint8 and set(np.unique(Y)) <= {0, 255}); tell('blank px are 0 in all layers and teach nothing; no open px is 0 in any layer', (Y[hid] == 255).all() and not (X == 0).any(1)[~hid].any())
    for x, y, s in zip(X, Y, S):
        n, a, b = s.split('|'); a, b = int(a), int(b); _, g, v = pad(*P[n]); g, v = g[a:a + T, b:b + T], v[a:a + T, b:b + T]; o = v & np.isin(g, (1, 2)); good &= np.array_equal(~(x == 0).all(0), o) and np.array_equal(y == 0, o & (g == 1)); seen += int((g > 2).sum())
    tell(f'the scan shows only 1 and 2, bare is only 1 ({seen} px of 3 and 4 lay in the crops)', good and seen > 0); X2, Y2, _ = build(sorted(P), get, 40, lambda s: 0); tell('the same again', np.array_equal(X, np.stack(X2)) and np.array_equal(Y, Y2)); import tempfile
    with tempfile.TemporaryDirectory() as t: w = Stream(f'{t}/x.npy'); build(sorted(P), get, 40, lambda s: 0, w); w.close(); tell('written crop by crop, the file holds the same', np.array_equal(np.load(f'{t}/x.npy'), X))
    print(sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(test=test, make=make)[sys.argv[1]](*sys.argv[2:])
