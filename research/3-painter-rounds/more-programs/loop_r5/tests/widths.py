"""widths.py SIDE: how thick are the strokes of each round 5 row? Outlines only: no scan, no reader, no score. Share of ink px by distance to the stroke's edge, in the 128 px crop.
row outlines: parent / r5ink / r5blank = the stock's 47 windows through the side's own size, scale, turn and width dials; r5page = page tiles; real = lab fine's clear letters of the side's own training half (outline maps only)."""
import sys, json, importlib.util as iu, numpy as np, cv2; cv2.setNumThreads(1); H = 'LABS/loop_r5'; side = sys.argv[1]; N = 400
def mod(n, p): s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); s.loader.exec_module(m); return m
dv = mod('dv', f'{H}/dv.py'); gen = mod('gen', 'LABS/script0211/code/gen.py'); D = dict(dv.OFF, **json.load(open(f'{H}/dials/DIALS_{side}_r5page.json'))['dials']); r = np.random.default_rng([900, ord(side)])
E = np.array([0, 6, 9, 13, 18, 1e9]); din = lambda K: cv2.distanceTransform(np.asarray(K, np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def show(n, V):          # V = one array of depths a letter or crop
    S = np.array([np.histogram(v, E)[0] for v in V], float); p = S.sum(0) / S.sum(); b = np.array([(lambda q: q.sum(0) / q.sum())(S[r.integers(0, len(S), len(S))]) for _ in range(500)]); lo, hi = np.percentile(b[:, 4], [2.5, 97.5]); m = np.array([v.max() for v in V])
    print(f'{side} {n:34s} ' + '  '.join(f'{x:.3f}' for x in p) + f'   18+: [{lo:.3f}, {hi:.3f}]   thickest place of the stroke, px wide: median {2 * np.median(m):.0f} (10-90 %: {2 * np.percentile(m, 10):.0f}-{2 * np.percentile(m, 90):.0f})   n {len(V)}', flush=True)
print(f'{side} share of ink px at depth (px)    0-6    6-9    9-13   13-18  18+')
z = np.load('LABS/diverse_v3/v5/out/DONORS_A.npz'); lab, I = z['lab'], z['I']; STK = np.isin(I[:, 3], D['St']); lab = lab[STK]; ids = I[STK, 2]; ok = dv.usable(lab, 60); BI, BS = dv.bin_items(lab, ok, D['SP'], ids); V = []; mun = lambda it: cv2.dilate((lab[it] == 1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(bool)
while len(V) < N:
    o = dv.draw_shape(r, D, lab, mun, None, 0, 60, BI[int(r.choice(len(BS), p=BS))])
    if o is not None: K = np.pad(o[1], 2); V.append(din(K)[K])
show("today's outlines (r5ink, r5blank)", V); c = (slice(16, 144),) * 2
for pen in [float(q) for q in sys.argv[2:]] or [1.]:
  V = []
  for _ in range(N): ID = dv.page_tile(r, gen, dict(D['Pg'], pen=pen)); K = ID > 0; d = np.zeros(K.shape, np.float32); [np.maximum(d, din(ID == g), out=d) for g in np.unique(ID[K])]; V.append(d[c][K[c]])
show(f'page, pen x {pen:g}', V)
M = np.load(f'LABS/fine/big/FM_clear{side}.npz'); sd = M['sd']; V = [-s[s <= 0] for s in sd]; V = [v for v in V if len(v)]; show('clear real letters (lab fine)', V)
