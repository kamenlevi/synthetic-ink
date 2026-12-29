"""Window-level shared-surface table (geometry only). For EVERY 1024-px grid window of every 0139 / 0814 / 0500P2 segment in READERWORK8's SPLIT.json: which share of its own surface lies within 4 voxels (9.362 um volume) of each other segment's surface, and in which of that segment's grid windows.
Public tifxyz only; no window folder, image, label or map is read, so DEV / TEST / reserve are covered by geometry alone.
Surface: latest 'tifxyz-transformed' on the scroll's 9.362 um volume; quads with 4 valid corners, bilinear upsample to <= 3 voxels. Canvas px = (grid index + .5) * canvas / grid - .5 (canvas = the surface volume's .zarray shape).
Query: up to 4000 seeded random points per window (se <= .0016 at a share of .01). stage 1: fetch; stage 2: hits -> data/WINHITS_<scroll>.npz (cells, n points, hits = (src cell, point, dst cell, dist)).
"""
import sys, json, os, io, time, zlib, urllib.request, concurrent.futures as cf; sys.dont_write_bytecode = True
import numpy as np, tifffile; from scipy.spatial import cKDTree
SID, VOL = sys.argv[1], sys.argv[2]; R = 'LABS/TUNERS'; GD = f'{R}/data/geom'; os.makedirs(GD, exist_ok=True); HOST = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; WIN, NP_, RAD = 1024, 4000, 4.
D = json.load(open('DISK/prizes_renders/READERWORK8/meta/metadata.json'))['samples'][SID]['segments']; S = [s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['sample'] == SID]
def dl(u):
    for t in range(7):
        try: return urllib.request.urlopen(u, timeout=180).read()
        except Exception:
            if t == 6: raise
            time.sleep(2 * (t + 1))
def fetch(s):
    f = f"{GD}/{SID}_{s['seg']}.npz"
    if os.path.exists(f): return s['seg'], f
    k = [x for x in D if x == s['seg'] or x.startswith(s['seg'])]
    if len(k) != 1: return s['seg'], None
    P = [it['origins'][0]['path'] for it in D[k[0]]['data'] if it['type'] == 'tifxyz-transformed' and (it.get('parameters') or {}).get('target_volume') == VOL]
    if not P: return s['seg'], None
    p = sorted(P, key=lambda q: ('-t2' in q, q))[-1]; X = np.stack([tifffile.imread(io.BytesIO(dl(HOST + p + c + '.tif'))) for c in 'xyz'], -1).astype('f4'); za = json.loads(dl(HOST + s['sv'].rstrip('/') + '/0/.zarray'))['shape']; np.savez(f + '.tmp.npz', X=X, canvas=np.array(za[1:]), path=p); os.rename(f + '.tmp.npz', f); return s['seg'], f
with cf.ThreadPoolExecutor(3) as ex: Q = [q for q in ex.map(fetch, S)]
print(SID, len(S), 'segments, missing', [q[0] for q in Q if q[1] is None], flush=True); Q = [q for q in Q if q[1]]
def dense(f):
    z = np.load(f); X, cv = z['X'], z['canvas']; ok = (X > 0).all(-1); g = np.linalg.norm(np.diff(X, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]]; u = max(1, int(np.ceil(np.median(g) / 3.))); q = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    a, b, c, d = X[:-1, :-1][q], X[:-1, 1:][q], X[1:, :-1][q], X[1:, 1:][q]; iy, ix = np.nonzero(q); P, Y, Z = [], [], []
    for i in range(u):
        for j in range(u): s, t = i / u, j / u; P.append((1 - s) * (1 - t) * a + (1 - s) * t * b + s * (1 - t) * c + s * t * d); Y.append(iy + s); Z.append(ix + t)
    P = np.concatenate(P).astype('f4'); cy = (np.concatenate(Y) + .5) * cv[0] / X.shape[0] - .5; cx = (np.concatenate(Z) + .5) * cv[1] / X.shape[1] - .5; return P, np.clip(cy // WIN, 0, None).astype('i4'), np.clip(cx // WIN, 0, None).astype('i4'), float(np.median(g))
cells = []; cid = {}; SP = []; lo, hi = [], []; npts = []
def cell(s, y, x):
    if (s, y, x) not in cid: cid[(s, y, x)] = len(cells); cells.append((s, y * WIN, x * WIN))
    return cid[(s, y, x)]
for k, (s, f) in enumerate(Q):
    P, y, x, g = dense(f); lo.append(P.min(0)); hi.append(P.max(0)); w = y.astype('i8') * 10000 + x; o = np.argsort(w, kind='stable'); v, st, n = np.unique(w[o], return_index=True, return_counts=True); r = np.random.default_rng(zlib.crc32(f'WIN|{s}'.encode())); row = []
    for a, b, c in zip(v, st, n):
        i = cell(k, int(a // 10000), int(a % 10000)); t = o[b:b + c]; t = r.choice(t, min(NP_, c), replace=False); npts.append((i, c, len(t))); row.append((i, P[t]))
    SP.append(row); print(k, s, 'points', len(P), 'grid step', round(g, 1), 'windows', len(v), flush=True)
H = []
for j, (s, f) in enumerate(Q):
    src = [i for i in range(len(Q)) if i != j and (lo[i] < hi[j] + RAD).all() and (lo[j] < hi[i] + RAD).all()]
    if not src: continue
    P, y, x, _ = dense(f); T = cKDTree(P, balanced_tree=False, compact_nodes=False); lut = {}; nh = 0
    for i in src:
        for c, p in SP[i]:
            d, q = T.query(p, distance_upper_bound=RAD, workers=4); h = np.nonzero(np.isfinite(d))[0]
            if len(h): dc = np.array([cell(j, int(a), int(b)) for a, b in zip(y[q[h]], x[q[h]])], 'i4'); H.append(np.stack([np.full(len(h), c, 'i4'), h.astype('i4'), dc, np.round(d[h] * 100).astype('i4')], 1)); nh += len(h)
    print('target', j, s, 'hits', nh, flush=True); del T, P
H = np.concatenate(H) if H else np.zeros((0, 4), 'i4'); n = np.zeros(len(cells), 'i4'); m = np.zeros(len(cells), 'i4')
for i, c, t in npts: n[i], m[i] = c, t
np.savez_compressed(f'{R}/data/WINHITS_{SID[-4:]}.npz', segs=np.array([q[0] for q in Q]), cells=np.array(cells, 'i4'), surf=n, npt=m, hits=H, meta=json.dumps(dict(win=WIN, rad=RAD, vol=VOL, paths=[str(np.load(q[1])['path']) for q in Q]))); print('saved', SID, len(cells), 'windows', len(H), 'hits')
