"""lab sim2 crop bank: ONE world per cell (the painter lab's dose4.world, training half, one scroll), then crops of every variant through the painter lab's own cutter pool (cutter.make) and Ink
(imported read-only). Variants sharing one letter + spot per index j (same rng [9917, 1, j]; asserted: same unpainted crop and labels):
  L .0678 (D2 arm L) | V10 .10 | V13 .13 | H .1700 (D2 arm H) | M mixed (mix4: half .0678, half .1700) | W A's laws, no rescale (gate4 arm W)
Own letters / spots: B (gate4 arm B: soft edge + letters by size, V2.json strength) rng [9917, 2, j]; R real ink of the same source windows (gate4 arm R) rng [9917, 3, j];
BL ordinary blank crops (the pool's own 8 blanks a batch, as the trainer gets them, augmented) rng [9917, 4, k].
Stored (my folder only): X0 / X_<v> uint8 (n,17,128,128) = the crop before normalisation (asserted exact), Y labels, st (median, IQR of the window), place (surface component), win.
"""
import os, sys, json, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, crops as K
cell, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(OUT, exist_ok=True)
import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
t00 = time.time(); log = lambda *a: print(time.strftime('%H:%M:%S'), f'{time.time() - t00:7.1f}s', *a, flush=True)
pins = K.check(); A, G, T, MX = K.A, K.G, K.T, K.MX
_units = A.units
def units_cached(px, D, names, cache=None): return _units(px, D, names, cache=f'{OUT}/units_{cell}.pkl')
A.units = units_cached
px, a2 = K.frozen(); w = K.world(cell); D, ink = w['D'], w['ink']; V0 = ink.V; plain = ink.plain_by
log('world', cell, len(w['W']), 'windows', len(set(D.seg[n] for n in w['W'])), 'places')
C = G.C
def state(v):
    ink.by = plain; ink.V = V0; ink.__class__ = G.Ink; ink.kind = (1, 0, 0)
    if v in DOSES: d = DOSES[v]; ink.V = dict(V0, S={k: dict(q, t=d, ts=d / 2) for k, q in V0['S'].items()})
    elif v == 'M': ink.__class__ = MX.Mixed
    elif v == 'W': ink.kind = (0, 0, 0)
    else: raise ValueError(v)
DOSES = dict(L=T.DOSE['L'], V10=.10, V13=.13, H=T.DOSE['H']); assert abs(DOSES['L'] - .0678125) < 1e-6 and abs(DOSES['H'] - .16995) < 1e-4
state('L'); p = C.make(a2, px, D, w['TU'], w['W'], 1, ink=ink, power=0)
def raw(pool, name, v):
    k = list(pool.w).index(name); m, q = pool.st[k]; u = np.asarray(v, np.float64) * q + m; r = np.rint(u); assert np.abs(u - r).max() < 2e-3 and r.min() >= 0 and r.max() <= 255, 'not an exact uint8 crop'; return r.astype(np.uint8), (float(m), float(q))
def mm(name, shape, dt): return np.lib.format.open_memmap(f'{OUT}/{name}.npy', mode='w+', dtype=dt, shape=shape)
VAR = ['L', 'V10', 'V13', 'H', 'M', 'W']
X0 = mm('X0', (N, 17, 128, 128), np.uint8); XV = {v: mm(f'X_{v}', (N, 17, 128, 128), np.uint8) for v in VAR}; Y = mm('Y', (N, 128, 128), np.uint8); ST = np.zeros((N, 2)); PL, WN, LET = [], [], []
for j in range(N):
    ref = None
    for v in VAR:
        state(v); x, l, x0, meta = p.one(np.random.default_rng([9917, 1, j])); a, st = raw(p, meta[0], x); a0, _ = raw(p, meta[0], x0)
        if ref is None: ref = (a0, l, meta); X0[j] = a0; Y[j] = l; ST[j] = st; PL.append(D.seg[meta[0]]); WN.append(meta[0]); LET.append(int(meta[1]))
        else: assert np.array_equal(ref[0], a0) and np.array_equal(ref[1], l) and ref[2][:2] == meta[:2], f'REFUSED: variant {v} moved letter or spot at {j}'
        XV[v][j] = a
    if j % 40 == 0: log('group 1', j, '/', N)
for a in [X0, Y, *XV.values()]: a.flush()
np.savez(f'{OUT}/meta1.npz', st=ST, place=np.array(PL), win=np.array(WN), letter=np.array(LET)); log('group 1 done')
# B: soft edge + letters by size (gate4 arm B), V2.json strength
ink.by = plain; ink.V = V0; ink.__class__ = G.Ink; ink.kind = (1, 1, 2); pB = C.make(a2, px, D, w['TU'], w['W'], 1, ink=ink, power=2)
XB0, XB, YB = mm('XB0', (N, 17, 128, 128), np.uint8), mm('X_B', (N, 17, 128, 128), np.uint8), mm('YB', (N, 128, 128), np.uint8); ST, PL, WN = np.zeros((N, 2)), [], []
for j in range(N):
    x, l, x0, meta = pB.one(np.random.default_rng([9917, 2, j])); XB[j], ST[j] = raw(pB, meta[0], x); XB0[j], _ = raw(pB, meta[0], x0); YB[j] = l; PL.append(D.seg[meta[0]]); WN.append(meta[0])
    if j % 80 == 0: log('B', j, '/', N)
for a in (XB0, XB, YB): a.flush()
np.savez(f'{OUT}/metaB.npz', st=ST, place=np.array(PL), win=np.array(WN)); log('B done')
# R: real ink of the same source windows (gate4 arm R)
pR = C.make(a2, px, D, w['TU'], w['W'], 1, src=w['src']); XR, YR = mm('X_R', (N, 17, 128, 128), np.uint8), mm('YR', (N, 128, 128), np.uint8); ST, PL, WN = np.zeros((N, 2)), [], []
for j in range(N):
    x, l, x0, meta = pR.one(np.random.default_rng([9917, 3, j])); XR[j], ST[j] = raw(pR, meta[0], x); YR[j] = l; PL.append(D.seg[meta[0]]); WN.append(meta[0])
    if j % 80 == 0: log('R', j, '/', N)
for a in (XR, YR): a.flush()
np.savez(f'{OUT}/metaR.npz', st=ST, place=np.array(PL), win=np.array(WN)); log('R done')
# BL: ordinary blank crops, exactly as a training batch gets them (a2.Pool.batch's last 8, augmented)
nb = -(-N // 8) * 8; XBL, YBL = mm('X_BL', (nb, 17, 128, 128), np.float16), mm('YBL', (nb, 128, 128), np.uint8)
PL = []
for k in range(nb // 8):
    Xb, Yb = a2.Pool.batch(p, np.random.default_rng([9917, 4, k])); XBL[8 * k:8 * k + 8] = Xb[8:]; YBL[8 * k:8 * k + 8] = Yb[8:]
    r = np.random.default_rng([9917, 4, k])                                                       # replay a2.Pool.batch's draws (7 uniforms + 3 normals a crop) for the blank crops' windows
    for j in range(16):
        u = r.random(7); r.standard_normal(3)
        if j >= 8: PL.append(D.seg[p.w[int(p.spots[int(u[1] * len(p.spots))][0])]])
for a in (XBL, YBL): a.flush()
np.savez(f'{OUT}/metaBL.npz', place=np.array(PL))
log('BL done'); json.dump(dict(cell=cell, N=N, pins=pins, code={f: A.md5f(f'{H}/{f}') for f in ('gen.py', 'crops.py')}, doses=DOSES, sec=time.time() - t00), open(f'{OUT}/DONE.json', 'w'), indent=1); log('ALL DONE')
