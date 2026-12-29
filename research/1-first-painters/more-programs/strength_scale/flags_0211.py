"""lab scale option B only (if the checker asks): per-piece flags 'touches PLACE_H_ROW7 windows' / 'touches LIST_070 papyrus', geometry only, BEFORE any render pixel is read.
A slim copy of chk_0211.py fa5a5d06 (the painter lab, the checker-checked inputs): its dense() / grid(), its piece rule and point location (section 4), its reserve pass for PLACE_D (section 1)

Pieces are numbered exactly as scale.py numbers them (cv2.connectedComponentsWithStats label of the POS mask, same rule), so the flags join on (render, piece).
"""
import csv, hashlib, json, sys, time
from collections import defaultdict
import numpy as np, cv2
from scipy.spatial import cKDTree
cv2.setNumThreads(2); ON = 8; BUF = 267
PZ = 'LABS/'; T9 = 'DISK/prizes_renders'; PX = f'{T9}/SPIRAL/ink/in_ef/px'; CL = f'{PZ}/vesuvius/downloads/aranke_meshes_1202/clipped'
PL = {'PLACE_E': f'{PZ}/vesuvius/firstletters/data/winners/PHerc0211/segments/PLACE-PLACE_E-lines123-v9/mesh/PLACE-on-PLACE-9.362um.tifxyz', 'PLACE_F': f'{CL}/PLACE_F-PLACE-manual-v1', 'PLACE_D': f'{CL}/PLACE_Dm01st3-grown', 'PLACE_Dm': f'{CL}/PLACE_Dm01st3-manual-v3'}
LABW = {'PLACE_E': 'e5e293b3', 'PLACE_F': '52629928', 'PLACE_D': '7d9ed410', 'PLACE_Dm': '919fb783'}
MD = {}
def md(p, want=None):
    h = hashlib.md5(open(p, 'rb').read()).hexdigest(); MD[p] = h; assert want is None or h.startswith(want), (p, h, want); return p
def grid(d, pin=False):
    a = np.stack([cv2.imread(f'{d}/{c}.tif', cv2.IMREAD_UNCHANGED).astype(np.float32) for c in 'xyz'], -1)
    if pin: [md(f'{d}/{c}.tif') for c in 'xyz']
    return a, (a > 0).all(-1)
def dense(a, ok, zr=None, step=5.):
    q = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    if zr is not None: z = a[..., 2]; q &= (z[:-1, :-1] >= zr[0]) & (z[:-1, :-1] <= zr[1])
    i, j = np.nonzero(q)
    if not len(i): return np.zeros((0, 3), np.float32)
    A, B, C, D = a[i, j], a[i, j + 1], a[i + 1, j], a[i + 1, j + 1]; n = int(np.ceil(max(np.percentile(np.linalg.norm(B - A, axis=1), 95), np.percentile(np.linalg.norm(C - A, axis=1), 95)) / step)); n = min(max(n, 1), 12); o = []
    for u in (np.arange(n) + .5) / n:
        for v in (np.arange(n) + .5) / n: o.append(A * (1 - u) * (1 - v) + B * (1 - u) * v + C * u * (1 - v) + D * u * v)
    return np.concatenate(o)
def turnxyz(t, sl): return np.stack([np.load(f'{PX}/{t}_{c}.npy', mmap_mode='r')[sl] for c in 'XYZ'], -1).astype(np.float32)
class Two:
    def __init__(s, a): s.f = cKDTree(a); _, i = np.unique(np.floor(a / 24).astype(np.int64) @ np.array([1, 4096, 4096 ** 2]), return_index=True); s.c = cKDTree(a[i])
    def near(s, p, k=24):
        d = s.c.query(p, eps=.05)[0]; i = np.argsort(d)[:k]; m = d[i[0]]; return float(m) if m > 600 else float(s.f.query(p[i])[0].min())
say = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
G = {k: grid(d, True) for k, d in PL.items()}; DEN = {k: dense(*G[k]) for k in G}; P7 = cKDTree(np.concatenate([DEN['PLACE_D'], DEN['PLACE_Dm']]))
# pieces, numbered as in scale.py, located in 3-D as in chk_0211 section 4
L = f'{PZ}/OTHERWORK/out/b/labels'; md(f'{L}/LABELS_B.json', 'a4f43449'); PC = {}
for n in PL:
    z = np.load(md(f'{L}/A_{n}_lab.npz', LABW[n])); sh = tuple(int(v) for v in z['shape']); m = np.unpackbits(z['pos'])[:sh[0] * sh[1]].reshape(sh); a, ok = G[n]; f = sh[0] / a.shape[0]; assert sh[1] / a.shape[1] == f == 20
    _, lab, st, c = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, len(st)):
        if st[i, 4] < 1000 or not 107 <= st[i, 3] <= 430: continue
        x, y, w_, h_ = st[i, :4]; yy, xx = np.nonzero(lab[y:y + h_:3, x:x + w_:3] == i); yy, xx = yy * 3 + y, xx * 3 + x
        u, v = np.clip(yy / f, 0, a.shape[0] - 1.001), np.clip(xx / f, 0, a.shape[1] - 1.001); i0, j0 = u.astype(int), v.astype(int); du, dv = (u - i0)[:, None], (v - j0)[:, None]; k = ok[i0, j0] & ok[i0 + 1, j0] & ok[i0, j0 + 1] & ok[i0 + 1, j0 + 1]
        p = a[i0, j0] * (1 - du) * (1 - dv) + a[i0, j0 + 1] * (1 - du) * dv + a[i0 + 1, j0] * du * (1 - dv) + a[i0 + 1, j0 + 1] * du * dv; PC[(n, int(i))] = p[k]
    say(n, 'pieces', sum(1 for kk in PC if kk[0] == n))
FL = {k: dict(points=int(len(p))) for k, p in PC.items()}
# reserve (chk_0211 section 1): reserve points near PLACE_D only (papyrus 1 is >= 18.6 vox from reserve: CHK_0211.md)
C = f'{T9}/SPIRAL/census'; X = np.load(md(f'{C}/LIST_e59.npz', '3ee1f7ca')); md(f'{C}/LIST_b87.json', '59b385db'); RP = []
for t in X.files:
    m = X[t]; cm = m[::16, ::16]; q = turnxyz(t, np.s_[::16, ::16]); c = cm & np.isfinite(q).all(-1) & (q > 0).all(-1)
    if not c.any(): continue
    w = c & ((q > P7.data.min(0) - BUF) & (q < P7.data.max(0) + BUF)).all(-1)
    if not w.any(): continue
    D = np.full(c.shape, np.inf); D[w] = P7.query(q[w], distance_upper_bound=BUF)[0]
    if np.isfinite(D).any(): RP.append(q[np.isfinite(D)])
    yy, xx = np.nonzero(D <= 48)
    if len(yy):
        cell = np.zeros(m.shape, bool)
        for y, x in zip(yy, xx): cell[max(0, 16 * y - 16):16 * y + 16, max(0, 16 * x - 16):16 * x + 16] = True
        y, x = np.nonzero((m & cell)[::4, ::4]); fq = turnxyz(t, np.s_[::4, ::4])[y, x]; k = np.isfinite(fq).all(1) & (fq > 0).all(1); fq = fq[k]; d = P7.query(fq, distance_upper_bound=200)[0]; RP.append(fq[d <= 64])
RT = cKDTree(np.concatenate(RP)); say('reserve points near PLACE_D', RT.n)
for k, p in PC.items():
    FL[k]['reserve_vox'] = float(RT.query(p, distance_upper_bound=300)[0].min()) if len(p) and k[0] in ('PLACE_D', 'PLACE_Dm') else None
# PLACE_H windows (chk_0211 section 2, the window rebuild unchanged)
W = list(csv.DictReader(open(md(f'{T9}/ANCHOR/step6/conf7_prereg/PLACE_H_PREREG.tsv', '8d4c9fdd')), delimiter='\t')); R7 = f'{T9}/ANCHOR/step6/runs_dc2/main_z05120/flat_or'; PT = f'{T9}/ANCHOR/step6/runs_dc2/main_z05120/score/pts'; win = []; hh = hashlib.md5()
for n in sorted({w['mesh_name'] for w in W}):
    a, ok = grid(f'{R7}/{n}_flat.tifxyz'); vi, vj = np.nonzero(ok); vt = cKDTree(a[ok]); Lw = [w for w in W if w['mesh_name'] == n]; gap = float(np.median(np.linalg.norm(np.diff(a, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]])); wd = 4800 / 9.362 / gap
    f = f"{PT}/{Lw[0]['idx']}.npy"; hh.update(open(f, 'rb').read()); A = np.load(f)[:, :4]
    c0 = np.median([np.median(vj[vt.query(A[A[:, 0] == int(w['wid'])][:, 1:])[1]]) - (int(w['strip']) + .5) * wd for w in Lw])
    for w in Lw:
        j = slice(max(0, int(np.floor(c0 + int(w['strip']) * wd)) - 1), int(np.ceil(c0 + (int(w['strip']) + 1) * wd)) + 2); z = (float(w['z0']), float(w['z1'])); win.append(dense(a[:, j], ok[:, j], z))
WT = Two(np.concatenate(win)); say('PLACE_H windows', len(W), 'sample files md5 in order', hh.hexdigest(), '(CHK_0211: c3b24d20)')
for k, p in PC.items(): FL[k]['conf7_vox'] = WT.near(p[::max(1, len(p) // 400)]) if len(p) else None
# per-pixel exclusion (stricter than the piece rule, so rings, windows and bare hosts also stay off PLACE_H / reserve papyrus): render px every 4th, <= 8 vox
import os; os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True); EXN = {}
for n in PL:
    z = np.load(f'{L}/A_{n}_lab.npz'); sh = tuple(int(v) for v in z['shape']); a, ok = G[n]; yy, xx = np.meshgrid(np.arange(0, sh[0], 4), np.arange(0, sh[1], 4), indexing='ij')
    u, v = np.clip(yy / 20, 0, a.shape[0] - 1.001), np.clip(xx / 20, 0, a.shape[1] - 1.001); i0, j0 = u.astype(int), v.astype(int); du, dv = (u - i0)[..., None], (v - j0)[..., None]
    k = ok[i0, j0] & ok[i0 + 1, j0] & ok[i0, j0 + 1] & ok[i0 + 1, j0 + 1]; p = a[i0, j0] * (1 - du) * (1 - dv) + a[i0, j0 + 1] * (1 - du) * dv + a[i0 + 1, j0] * du * (1 - dv) + a[i0 + 1, j0 + 1] * du * dv
    ex = np.zeros(k.shape, bool); ex[k] = WT.f.query(p[k], distance_upper_bound=ON + 1e-3)[0] <= ON; nc = int(ex.sum())
    if n in ('PLACE_D', 'PLACE_Dm'): ex[k] |= RT.query(p[k], distance_upper_bound=ON + 1e-3)[0] <= ON
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), f'EXCL_{n}.npz'), ex=np.packbits(ex), shape=np.array(ex.shape), stride=4, render_shape=np.array(sh))
    EXN[n] = dict(px4=int(k.sum()), excluded_px4=int(ex.sum()), conf7_px4=nc); say(n, 'per-pixel exclusion (every 4th px):', EXN[n])
for k, v in FL.items(): v['drop'] = bool((v['reserve_vox'] is not None and v['reserve_vox'] <= ON) or (v['conf7_vox'] is not None and v['conf7_vox'] <= ON) or v['points'] < 20)
out = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), code=hashlib.md5(open(__file__, 'rb').read()).hexdigest(), rule='drop if <= 8 vox from PLACE_H_ROW7 windows or LIST_070 papyrus, or < 20 located points', inputs=MD, conf7_pts_md5=hh.hexdigest(),
           flags={f'{k[0]}|{k[1]}': v for k, v in FL.items()}, pixel_exclusion=EXN)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for n in PL: ks = [k for k in FL if k[0] == n]; say(n, 'pieces', len(ks), 'drop', sum(FL[k]['drop'] for k in ks), '| conf7 <= 8:', sum(1 for k in ks if (FL[k]['conf7_vox'] or 1e9) <= 8), '| reserve <= 8:', sum(1 for k in ks if (FL[k]['reserve_vox'] or 1e9) <= 8))
