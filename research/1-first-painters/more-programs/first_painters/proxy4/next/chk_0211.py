"""
1 reserve: PLACE_D against LIST_070 80 + LIST_74c top-10 (mask 3ee1f7ca; areas in GEOM 59b385db, one unlabelled list). 2 held-out sets against the pieces and the fold-X spots. 3 earlier 0211 crops that touch PLACE_D. 4 piece list + merging of the two traces.
Distances: 3-D, voxels of 9.362 um, to mesh surfaces resampled to <= 5 vox. 'on' = <= 8 vox (same sheet; the 17 layers reach +-8). Sampling error about 3 vox.
"""
import numpy as np, json, cv2, hashlib, csv, glob, os, sys
from collections import Counter, defaultdict
from scipy.spatial import cKDTree
cv2.setNumThreads(1); VX = 9.362e-4; ON = 8; BUF = 267; S = 160
PZ = 'LABS/'; T9 = 'DISK/prizes_renders'; FS = f'{PZ}/first_painters'; PX = f'{T9}/SPIRAL/ink/in_ef/px'; CL = f'{PZ}/vesuvius/downloads/aranke_meshes_1202/clipped'
MD = {}
def md(p, want=None):
    h = hashlib.md5(open(p, 'rb').read()).hexdigest(); MD[p] = h; assert want is None or h.startswith(want), (p, h, want); return p
PL = {'PLACE_E': f'{PZ}/vesuvius/firstletters/data/winners/PHerc0211/segments/PLACE-PLACE_E-lines123-v9/mesh/PLACE-on-PLACE-9.362um.tifxyz', 'PLACE_F': f'{CL}/PLACE_F-PLACE-manual-v1', 'PLACE_D': f'{CL}/PLACE_Dm01st3-grown', 'PLACE_Dm': f'{CL}/PLACE_Dm01st3-manual-v3'}
def grid(d, pin=False):
    a = np.stack([cv2.imread(f'{d}/{c}.tif', cv2.IMREAD_UNCHANGED).astype(np.float32) for c in 'xyz'], -1)
    if pin: [md(f'{d}/{c}.tif') for c in 'xyz']
    return a, (a > 0).all(-1)
def dense(a, ok, zr=None, step=5.):
    """points of the surface, bilinear, only inside fully valid mesh cells"""
    q = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    if zr is not None: z = a[..., 2]; q &= (z[:-1, :-1] >= zr[0]) & (z[:-1, :-1] <= zr[1])
    i, j = np.nonzero(q)
    if not len(i): return np.zeros((0, 3), np.float32)
    A, B, C, D = a[i, j], a[i, j + 1], a[i + 1, j], a[i + 1, j + 1]; n = int(np.ceil(max(np.percentile(np.linalg.norm(B - A, axis=1), 95), np.percentile(np.linalg.norm(C - A, axis=1), 95)) / step)); n = min(max(n, 1), 12); o = []
    for u in (np.arange(n) + .5) / n:
        for v in (np.arange(n) + .5) / n: o.append(A * (1 - u) * (1 - v) + B * (1 - u) * v + C * u * (1 - v) + D * u * v)
    return np.concatenate(o)
G = {k: grid(d, True) for k, d in PL.items()}; DEN = {k: dense(*G[k]) for k in G}; TR = {k: cKDTree(v) for k, v in DEN.items()}
P7 = cKDTree(np.concatenate([DEN['PLACE_D'], DEN['PLACE_Dm']]))
def turnxyz(t, sl): return np.stack([np.load(f'{PX}/{t}_{c}.npy', mmap_mode='r')[sl] for c in 'XYZ'], -1).astype(np.float32)
# ---------- 4 pieces
def pieces():
    print('\n## PIECES: LABELS_B mask (>= 4 of 6 readers), 8-connected, area >= 1000 px, height 107..430 px'); L = f'{PZ}/OTHERWORK/out/b/labels'; md(f'{L}/LABELS_B.json', 'a4f43449'); out = {}
    for n, w in (('PLACE_E', 'e5e293b3'), ('PLACE_F', '52629928'), ('PLACE_D', '7d9ed410'), ('PLACE_Dm', '919fb783')):
        z = np.load(md(f'{L}/A_{n}_lab.npz', w)); sh = tuple(int(v) for v in z['shape']); m = np.unpackbits(z['pos'])[:sh[0] * sh[1]].reshape(sh); a, ok = G[n]; f = sh[0] / a.shape[0]; assert sh[1] / a.shape[1] == f == 20, (sh, a.shape)
        _, lab, st, c = cv2.connectedComponentsWithStats(m, connectivity=8); L_ = []
        for i in range(1, len(st)):
            if st[i, 4] < 1000 or not 107 <= st[i, 3] <= 430: continue
            x, y, w_, h_ = st[i, :4]; yy, xx = np.nonzero(lab[y:y + h_:3, x:x + w_:3] == i); yy, xx = yy * 3 + y, xx * 3 + x
            u, v = np.clip(yy / f, 0, a.shape[0] - 1.001), np.clip(xx / f, 0, a.shape[1] - 1.001); i0, j0 = u.astype(int), v.astype(int); du, dv = (u - i0)[:, None], (v - j0)[:, None]; k = ok[i0, j0] & ok[i0 + 1, j0] & ok[i0, j0 + 1] & ok[i0 + 1, j0 + 1]
            p = a[i0, j0] * (1 - du) * (1 - dv) + a[i0, j0 + 1] * (1 - du) * dv + a[i0 + 1, j0] * du * (1 - dv) + a[i0 + 1, j0 + 1] * du * dv; L_.append(dict(mesh=n, area=int(st[i, 4]), h=int(h_), p=p[k]))
        out[n] = L_; print(n, 'pieces', len(L_), 'with < 20 located points', sum(len(q['p']) < 20 for q in L_))
    def merge(A, B, dist, sh):
        P = A + B; par = list(range(len(P))); fnd = lambda i: i if par[i] == i else fnd(par[i]); T = [cKDTree(q['p']) if len(q['p']) else None for q in P]; links = 0
        for i in range(len(A)):
            for j in range(len(A), len(P)):
                if T[i] is None or T[j] is None: continue
                s, b = (i, j) if len(P[i]['p']) <= len(P[j]['p']) else (j, i)
                if (T[b].query(P[s]['p'], distance_upper_bound=dist + 1e-3)[0] <= dist).mean() >= sh: links += 1; par[fnd(i)] = fnd(j)
        g = defaultdict(list); [g[fnd(i)].append(i) for i in range(len(P))]; return list(g.values()), P, links
    R = {}
    for nm, x, y in (('papyrus 1 (PLACE_E + PLACE_F)', 'PLACE_E', 'PLACE_F'), ('papyrus 2 (PLACE_D + PLACE_Dm)', 'PLACE_D', 'PLACE_Dm')):
        for dist, sh in ((8, .1), (8, .25), (8, .5), (12, .25), (16, .25)):
            g, P, l = merge(out[x], out[y], dist, sh); both = sum(len({P[i]['mesh'] for i in q}) == 2 for q in g); print(nm, f'merge if >= {sh:.2f} of the smaller piece lies within {dist} vox:', len(g), 'distinct;', both, 'seen on both meshes; biggest group', max(map(len, g)))
            if (dist, sh) == (8, .25): R[nm] = [np.concatenate([P[i]['p'] for i in q]) for q in g]
    return out, R
OUT, PC = pieces(); K1, K2 = list(PC); sys.stdout.flush()
# ---------- 1 reserve
print('\n## 1 LIST_070 80 + LIST_74c top-10'); C = f'{T9}/SPIRAL/census'; J = json.load(open(md(f'{C}/LIST_b87.json', '59b385db'))); X = np.load(md(f'{C}/LIST_e59.npz', '3ee1f7ca')); by = defaultdict(list); [by[a['turn']].append(a['area']) for a in J['areas']]
tot = defaultdict(float); dmin = defaultdict(lambda: 1e9); RP = []
def reserve_turn(t, m):
    """coarse pass every 16 px, then every 4 px around the coarse points that lie within 48 vox"""
    cm = m[::16, ::16]; q = turnxyz(t, np.s_[::16, ::16]); c = cm & np.isfinite(q).all(-1) & (q > 0).all(-1)
    if not c.any(): return
    for n, T in (('PLACE_D', P7), ('PLACE_E', TR['PLACE_E']), ('PLACE_F', TR['PLACE_F'])):
        w = c & ((q > T.data.min(0) - BUF) & (q < T.data.max(0) + BUF)).all(-1)
        if not w.any(): continue
        D = np.full(c.shape, np.inf); D[w] = T.query(q[w], distance_upper_bound=BUF)[0]; nr = int(np.isfinite(D).sum()) * 256; mn = float(D.min()); on = 0; note = ''
        if n == 'PLACE_D' and nr: RP.append(q[np.isfinite(D)])
        yy, xx = np.nonzero(D <= 48)
        if len(yy):
            cell = np.zeros(m.shape, bool)
            for y, x in zip(yy, xx): cell[max(0, 16 * y - 16):16 * y + 16, max(0, 16 * x - 16):16 * x + 16] = True
            y, x = np.nonzero((m & cell)[::4, ::4]); fq = turnxyz(t, np.s_[::4, ::4])[y, x]; k = np.isfinite(fq).all(1) & (fq > 0).all(1); fq = fq[k]; d = T.query(fq, distance_upper_bound=200)[0]; mn = min(mn, float(d.min())); on = int((d <= ON).sum()) * 16
            if n == 'PLACE_D': RP.append(fq[d <= 64])
            if on: note = ' z of the overlap %.0f-%.0f' % tuple(np.percentile(fq[d <= ON][:, 2], [0, 100]))
        tot[n] += on; dmin[n] = min(dmin[n], mn)
        if nr: print(t, n, 'reserve px on it', on, '= %.3f cm2,' % (on * .9 * VX ** 2), 'within 267 vox ~%.2f Mpx,' % (nr / 1e6), 'min dist %.1f;' % mn, 'areas on this turn', by[t], note); sys.stdout.flush()
for t in X.files: reserve_turn(t, X[t])
print('TOTAL on', dict(tot), 'min dist', dict(dmin)); RT = cKDTree(np.concatenate(RP))
for n in ('PLACE_D', 'PLACE_Dm'): d = RT.query(DEN[n], distance_upper_bound=300)[0]; print(n, 'share of its surface within 8 vox of reserve papyrus %.4f, within 64 %.3f, within 267 %.3f' % tuple((d <= v).mean() for v in (8, 64, 267)))
d = np.array([RT.query(p, distance_upper_bound=300)[0].min() for p in PC[K2]]); print('PLACE_D pieces', len(d), 'touching reserve (<= 8)', int((d <= 8).sum()), '<= 64', int((d <= 64).sum()), '| touching at <= 4:', int((d <= 4).sum()), '| left at > 8:', int((d > 8).sum()), '| 8 or more vox but <= 12:', int(((d > 8) & (d <= 12)).sum())); sys.stdout.flush()
# ---------- spots
F = np.load(md(f'{T9}/PAINTERS/geom/FOLDX.npz', 'd11c31f5')); SP = []; lost = 0; n0 = 0
for k in sorted([k for k in F.files if not k.endswith(('_x', '_y'))], key=lambda s: int(s[1:])):
    ok = F[k].astype(bool) & ~F[k + '_x'].astype(bool)
    if ok.sum() < S * S: continue
    def grid_best(ok):
        I = np.pad(ok.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); f = (I[S:, S:] - I[:-S, S:] - I[S:, :-S] + I[:-S, :-S]) == S * S; b = (0, 0, 0)
        for oy in range(0, S, 16):
            for ox in range(0, S, 16): b = max(b, (int(f[oy::S, ox::S].sum()), -oy, -ox))
        y, x = np.nonzero(f[-b[1]::S, -b[2]::S]); return [(int(v) * S - b[1], int(u) * S - b[2]) for v, u in zip(y, x)]
    if min(ok.shape) < S: continue
    n0 += len(grid_best(ok)); q = turnxyz(k, np.s_[::8, ::8]); c = ok[::8, ::8] & np.isfinite(q).all(-1); nr = np.zeros(c.shape, bool)
    if c.any(): nr[c] = P7.query(q[c], distance_upper_bound=BUF + 8)[0] <= BUF + 6
    keep = ok & ~np.kron(nr, np.ones((8, 8), bool))[:ok.shape[0], :ok.shape[1]]; lost += int((ok & ~keep).sum())
    for y, x in grid_best(keep): SP.append((k, y, x, turnxyz(k, np.s_[y:y + S:8, x:x + S:8]).reshape(-1, 3)))
print('\n## 2 SPOTS: 160 px windows of fold X:', n0, 'before; after taking out PLACE_D + 267 vox:', len(SP), 'on', len({s[0] for s in SP}), 'turns; fold X lost %.2f Mpx' % (lost / 1e6), dict(Counter(s[0] for s in SP))); sys.stdout.flush()
B = {'spots': [s[3] for s in SP], 'pieces 1': PC[K1], 'pieces 2': PC[K2]}; NEAR = {}
class Two:
    """all points, and the same points thinned to one per 24-vox cell"""
    def __init__(s, a): s.f = cKDTree(a); _, i = np.unique(np.floor(a / 24).astype(np.int64) @ np.array([1, 4096, 4096 ** 2]), return_index=True); s.c = cKDTree(a[i])
    def near(s, p, k=24):
        """smallest distance of a point set: thinned tree first, then the exact one for the k nearest points"""
        d = s.c.query(p, eps=.05)[0]; i = np.argsort(d)[:k]; m = d[i[0]]; return float(m) if m > 600 else float(s.f.query(p[i])[0].min())
def against(name, T):
    for b, L in B.items():
        d = np.array([T.near(p[::max(1, len(p) // 400)]) for p in L]); NEAR[name, b] = d; print(name, '|', b, len(d), '| on (<= 8):', int((d <= 8).sum()), '| <= 64:', int((d <= 64).sum()), '| <= 320:', int((d <= 320).sum()), '| min %.1f' % d.min()); sys.stdout.flush()
H = list(csv.DictReader(open(md(f'{T9}/NUM/atra0211/maproot/PLACE_I.tsv', '11d7c918')), delimiter='\t')); pr = {l.split('\t')[0] for l in open(md(f'{T9}/NUM/atra0211/maproot/HO_PRIMARY.tsv', 'f86f70a3'))}; hp = [dense(*grid(h['mesh'])) for h in H]
HT = Two(np.concatenate(hp)); against('PLACE_I (219)', HT); pp = [p for h, p in zip(H, hp) if h['key'] in pr]; print('primary meshes found', len(pp)); against('HO_PRIMARY (141)', Two(np.concatenate(pp)))
for n in PL: print('  PLACE_I to the whole place', n, 'min %.1f' % HT.near(DEN[n][::20], 200))
del hp, pp
W = list(csv.DictReader(open(md(f'{T9}/ANCHOR/step6/conf7_prereg/PLACE_H_PREREG.tsv', '8d4c9fdd')), delimiter='\t')); R7 = f'{T9}/ANCHOR/step6/runs_dc2/main_z05120/flat_or'; res = []; sup = []; win = []
PT = f'{T9}/ANCHOR/step6/runs_dc2/main_z05120/score/pts'; hh = hashlib.md5(); own = []
for n in sorted({w['mesh_name'] for w in W}):
    """strips of 4.8 mm along the columns (inkpush_win.py); their common start column is fitted per mesh to the saved sample positions (columns 0-3 of the file: window id, x, y, z). A median, because a sample can land on the neighbouring wrap"""
    a, ok = grid(f'{R7}/{n}_flat.tifxyz'); sup.append(dense(a, ok, (6144, 9216))); vi, vj = np.nonzero(ok); vt = cKDTree(a[ok]); L = [w for w in W if w['mesh_name'] == n]; gap = float(np.median(np.linalg.norm(np.diff(a, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]])); wd = 4800 / 9.362 / gap
    f = f"{PT}/{L[0]['idx']}.npy"; hh.update(open(f, 'rb').read()); A = np.load(f)[:, :4]; assert len({w['idx'] for w in L}) == 1
    c0 = np.median([np.median(vj[vt.query(A[A[:, 0] == int(w['wid'])][:, 1:])[1]]) - (int(w['strip']) + .5) * wd for w in L])
    for w in L:
        j = slice(max(0, int(np.floor(c0 + int(w['strip']) * wd)) - 1), int(np.ceil(c0 + (int(w['strip']) + 1) * wd)) + 2); z = (float(w['z0']), float(w['z1'])); m = ok[:, j] & (a[:, j, 2] >= z[0]) & (a[:, j, 2] <= z[1]); assert m.any()
        res.append(float(np.linalg.norm(a[:, j][m].mean(0) - np.array([float(w['cen_' + i]) for i in 'xyz'])))); win.append(dense(a[:, j], ok[:, j], z)); own.append(w['set'])
print('PLACE_H windows', len(W), '(sample files of', len(sup), 'meshes, md5 of all in order', hh.hexdigest() + ')', 'centre misfit vox p50 / p95 / max', np.percentile(res, [50, 95, 100]).round(1)); against('PLACE_H whole meshes, z 6144-9216 (wider than the windows)', Two(np.concatenate(sup))); against('PLACE_H windows', Two(np.concatenate(win))); against('PLACE_H windows called TEXT (43)', Two(np.concatenate([v for v, o in zip(win, own) if o == 'TEXT'])))
U = json.load(open(md(f'{PZ}/vesuvius/firstletters/data/wave1/PHerc0211/representations/umbilicus/PLACE-umbilicus-PLACE.json')))['control_points']; cp = np.array(sorted([[c['z'], c['x'], c['y']] for c in U]), float)
rad = lambda p: np.hypot(p[:, 0] - np.interp(p[:, 2], cp[:, 0], cp[:, 1]), p[:, 1] - np.interp(p[:, 2], cp[:, 0], cp[:, 2]))
EY = {}
for nm, lo, hi in (('M1 / M2 band r 380-540', 380, 540), ('r 250-700', 250, 700), ('any r', 0, 1e9)):
    for b, L in B.items(): h = np.array([bool(((p[:, 2] >= 0) & (p[:, 2] < 0) & (rad(p) >= lo) & (rad(p) <= hi)).any()) for p in L]); EY[nm, b] = h; print('row 8 (z 0-0),', nm, '|', b, 'inside:', int(h.sum()), 'of', len(h))
print('spot radius p0 / p50 / p100', [round(float(v)) for v in np.percentile(np.concatenate([rad(p) for p in B['spots']]), [0, 50, 100])])
ho = NEAR['PLACE_I (219)', 'spots']; cf = NEAR['PLACE_H whole meshes, z 6144-9216 (wider than the windows)', 'spots']; cw = NEAR['PLACE_H windows', 'spots']; e1, e3 = EY['M1 / M2 band r 380-540', 'spots'], EY['any r', 'spots']
ST = cKDTree(np.concatenate(B['spots'])); RS = []
for t in X.files:                                                                            # reserve papyrus near any spot, whatever turn it is drawn on: every 16 px, then every 4 px
    m = X[t]; q = turnxyz(t, np.s_[::16, ::16]); c = m[::16, ::16] & np.isfinite(q).all(-1) & (q > 0).all(-1); D = np.full(c.shape, np.inf)
    if c.any(): D[c] = ST.query(q[c], distance_upper_bound=48)[0]
    cell = np.zeros(m.shape, bool)
    for y, x in zip(*np.nonzero(D <= 48)): cell[max(0, 16 * y - 16):16 * y + 16, max(0, 16 * x - 16):16 * x + 16] = True
    y, x = np.nonzero((m & cell)[::4, ::4])
    if len(y): q = turnxyz(t, np.s_[::4, ::4])[y, x]; RS.append(q[np.isfinite(q).all(1) & (q > 0).all(1)])
RS = cKDTree(np.concatenate(RS)); rd = [RS.query(p, distance_upper_bound=60)[0] for p in B['spots']]; rs = np.array([d.min() for d in rd]); rf = np.array([(d <= 8).mean() for d in rd]); print('spots against reserve papyrus drawn on ANY turn: touching (<= 8 vox)', int((rs <= 8).sum()), '| <= 4 vox', int((rs <= 4).sum()), '| more than 10 % of the spot', int((rf > .1).sum()), '| more than half', int((rf > .5).sum()), '| turns', dict(Counter(SP[i][0] for i in np.nonzero(rs <= 8)[0])))
for v in (8, 64, 320): k = (ho > v) & (cw > v); print(f'SPOTS LEFT with reserve papyrus out too (<= 8 vox), HO / PLACE_H at {v}: HO only', int(((ho > v) & (rs > 8)).sum()), '| HO + PLACE_H', int((k & (rs > 8)).sum()), '| + M1/M2 band', int((k & (rs > 8) & ~e1).sum()), '| + all of row 8', int((k & (rs > 8) & ~e3).sum()))
for v in (8, 64, 320): print(f'SPOTS LEFT, dropping <= {v} vox: HO only', int((ho > v).sum()), '| HO + PLACE_H windows', int(((ho > v) & (cw > v)).sum()), '| + M1/M2 band', int(((ho > v) & (cw > v) & ~e1).sum()), '| + all of row 8', int(((ho > v) & (cw > v) & ~e3).sum()))
sys.stdout.flush()
# ---------- 3 earlier crops
print('\n## 3 EARLIER 0211 CROPS on PLACE_D (<= 8 vox)'); Q = {}; d4 = f'{FS}/data/d4x/s256/0bbe6e9583d8bad85f8bbf2e215d2ddd'
pos = lambda L: [(p['turn'], p['y0'], p['x0']) if isinstance(p, dict) else tuple(p[:3]) for p in L]; jl = lambda p, w=None: json.load(open(md(p, w)))
Q['D4x train'] = (256, pos(jl(f'{d4}/train/MANIFEST.json', '81b0d5fc')['positions'])); Q['D4x zero-ink controls (old 32)'] = (256, pos(jl(f'{d4}/zero/MANIFEST.json', '37cbPLACE_B4')['positions']))
Q['D4_CONTROL_16'] = (256, pos(jl(f'{FS}/data/d4ctl/D4_CONTROL_16.json', '166c9b4e')['positions'])); Q['D4_CONTROL_8'] = (256, pos(jl(f'{FS}/data/d4ctl/D4_CONTROL_8.json')['positions'])); Q['TUNERS D4 kit v2 backgrounds (never trained on)'] = (256, pos(jl(f'{PZ}/TUNERS/data/d4f/kit/CONFIG.json')['positions']))
def crops(o):
    if isinstance(o, dict): return [x for k, v in o.items() for x in (pos(v) if k in ('crops', 'T20_22', 'allfoldX') and isinstance(v, list) and v and isinstance(v[0], dict) and 'turn' in v[0] else crops(v))]
    return []
for p in sorted(glob.glob(f'{T9}/PAINTERS/r3/R3_RESULT*.json') + glob.glob(f'{T9}/PAINTERS/r3v2/*RESULT*.json')): Q['R3 gate backgrounds ' + os.path.basename(p)[:40]] = (384, sorted(set(crops(jl(p)))))
for p, s in ((f'{FS}/logs/r3pub_h0211.json', 384), (f'{FS}/logs/shell_h0211.json', 256), (f'{FS}/logs/shell_h0211_crop512.json', 512), (f'{FS}/data/cgen/d2/dry0211/DRY_0211.json', 256), (f'{FS}/data/cgen/d3/dry0211_PARTIAL_step2000/DRY_0211.json', 256)): Q['diagnostic ' + p.split(FS)[1]] = (s, crops(jl(p)))
for n, (s, L) in Q.items():
    sys.stdout.flush()
    sh = []
    for t, y, x in L: q = turnxyz(t, np.s_[y:y + s:4, x:x + s:4]).reshape(-1, 3); d = P7.query(q, distance_upper_bound=64)[0]; sh.append(((d <= 8).mean(), d.min()))
    sh = np.array(sh).reshape(-1, 2); h = sh[:, 0] > 0; print(n, f'({s} px):', int(h.sum()), 'of', len(L), 'touch PLACE_D; share of the crop: max %.3f' % (sh[:, 0].max() if len(sh) else 0), '; within 64 vox:', int((sh[:, 1] <= 64).sum()), '; turns touched', dict(Counter(L[i][0] for i in np.nonzero(h)[0])))
print('\n## INPUT MD5S'); [print(h, p) for p, h in MD.items()]; print(hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), os.path.abspath(__file__))
