"""lab fe3host (the test rulesf952b17, item 5): LABEL-FREE, TEACHER-FREE host statistics (the lead 12:2x: CT + papyrus mask only). Code that runs unchanged on any 17-layer
surface volume V (17, H, W) uint8 with a papyrus mask M (H, W) bool; no label, no teacher, no reader.
Per window: 64 x 64 px tiles (stride 64) with >= 50 % papyrus and < 1 % zero voxels on papyrus; per tile the mean CT per layer over its papyrus px -> s = efree.surface (TR2's surf rule:
steepest rise of the smoothed profile); r = round(s); tiles with r - 4 < 0 or r + 2 > 16 are skipped. Per tile:
  HG  host grey      = mean CT over the tile's papyrus at layers r+1, r+2 (the dose layers);
  SC  surface step   = log mean CT at r+1..r+2 - log mean CT at r-4..r-3 (signed);
  TX  fine texture   = log rms of (x - G1.2 x) at r+1..r+2 over papyrus - log HG   (basics' FINE band, SIGF 1.2).
Window value = median over its tiles; place value = mean over its windows; a cell's value = mean over places (each place once), per scroll.

       host.py dry0211         (ONE 0211 window, K130_0001: T18 render, r0 0, c0 1696, 448 px; 'released, not blind'; writes out/HOST_DRY0211.json)   CPU, nice >= 15."""
import os, sys, json, time
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
import numpy as np, cv2
from scipy import ndimage as ndi
cv2.setNumThreads(4)
LB = 'LABS/'; HERE = f'{LB}/fe3host'; OUT = f'{HERE}/out'; TILE, SIGF = 64, 1.2
V2IN = os.environ.get('FE3HOST_V2IN') == '1'; SUF = '_v2in' if V2IN else ''          # (P2): lifts ONLY the V2-TEST exclude
def md5f(f): import hashlib; return hashlib.md5(open(f, 'rb').read()).hexdigest()
def surface(prof):
    """"""
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
def stats_window(V, M):
    """V (17, H, W) uint8, M (H, W) bool papyrus -> dict(HG, SC, TX, tiles, s_median) (medians over tiles) or None"""
    V = np.asarray(V); M = np.asarray(M, bool); nz = (V == 0).any(0); T = []
    fine = None
    for y in range(0, V.shape[1] - TILE + 1, TILE):
        for x in range(0, V.shape[2] - TILE + 1, TILE):
            m = M[y:y + TILE, x:x + TILE]
            if m.mean() < .5 or nz[y:y + TILE, x:x + TILE][m].mean() >= .01: continue
            X = V[:, y:y + TILE, x:x + TILE].astype(np.float64); prof = X[:, m].mean(1); s = surface(prof); r = int(round(s))
            if r - 4 < 0 or r + 2 > V.shape[0] - 1: continue
            hg = float(prof[[r + 1, r + 2]].mean()); sc = float(np.log(hg) - np.log(prof[[r - 4, r - 3]].mean()))
            fb = [X[z] - cv2.GaussianBlur(X[z].astype(np.float32), (0, 0), SIGF).astype(np.float64) for z in (r + 1, r + 2)]
            tx = float(.5 * np.log(np.mean([(f[m] ** 2).mean() for f in fb])) - np.log(hg)); T.append((hg, sc, tx, s))
    if not T: return None
    A = np.array(T); return dict(HG=float(np.median(A[:, 0])), SC=float(np.median(A[:, 1])), TX=float(np.median(A[:, 2])), tiles=len(T), s_median=float(np.median(A[:, 3])))
def cells():
    NX = 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
    import tr2 as T2; E, cg5 = T2.E, T2.cg5
    SP = json.load(open(E.SPLIT)); sel = set(json.load(open(E.LIST_ea1))['windows']); v2 = {w['seg'] for w in json.load(open(E.V2S))['windows'] if w['part'] == 'TEST'} if not V2IN else set(); rs = {s for L in json.load(open(E.RES))['reserved'].values() for s in L}
    comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}; R = dict(code=md5f(os.path.abspath(__file__)), v2in=V2IN, cells={})
    for cell in ('0A', '0B', '1A', '1B'):
        fold = int(cell[0]); SH = json.load(open(E.SHARES if fold == 0 else f'{LB}/places/FOLD1_SHARES.json')); keep = {n for n in SH['rows'] if n not in SH['dropped']}; tw = set(SP['cells'][cell]['train']) & keep
        t1b = set(SP['cells']['1B']['train']) if fold == 0 else set(); P = cg5.Pack(E.PACK, fold, 'train'); W = {}; t0 = time.time()
        for w, n in enumerate(P.names):          # the same windows cells.py's letters() opens (train half, kept by shares, minus LIST_ea1 / V2 TEST / reserve; fold 0 also minus 1B train)
            if n not in tw or n in t1b or n in sel or P.segs[w] in v2 or P.segs[w] in rs: continue
            st = stats_window(P.sv[w], P.pap[w])
            if st is not None: W[n] = dict(st, place=comp[n], scroll=P.w[w]['sample'])
        C = {}
        for sc in sorted({v['scroll'] for v in W.values()}):
            pl = {}
            for v in W.values():
                if v['scroll'] == sc: pl.setdefault(v['place'], []).append(v)
            PV = {p: {k: float(np.mean([v[k] for v in L])) for k in ('HG', 'SC', 'TX')} for p, L in pl.items()}
            C[sc] = dict(places=len(PV), windows=sum(len(L) for L in pl.values()), **{k: float(np.mean([pv[k] for pv in PV.values()])) for k in ('HG', 'SC', 'TX')}, by_place=PV)
        R['cells'][cell] = dict(windows=W, scroll=C); print(f'{cell}: {len(W)} windows, {time.time() - t0:.0f} s; ' + '; '.join(f'{sc}: {c["places"]} places / {c["windows"]} windows HG {c["HG"]:.2f} SC {c["SC"]:+.4f} TX {c["TX"]:+.4f}' for sc, c in C.items()), flush=True)
    f = f'{OUT}/HOST_CELLS{SUF}.json'; json.dump(R, open(f, 'w'), indent=1); print(f'{f} {md5f(f)}', flush=True)
def dry0211():
    """ONE 0211 window, K130_0001 (the test rules: T18, r0 0, c0 1696, 448 px; row 5, 'released, not blind'): pilot0211.py's read (render array '0' layers 3-19 = 17 layers, surface layer 11
    in the middle; papyrus mask in_ef/px/T18_mask.npy), CT + papyrus only. No reader, no target, no label, no teacher."""
    import zarr
    Z = 'DISK/prizes_renders/SPIRAL/ink/in_ef/render/T18.zarr'; MK = 'DISK/prizes_renders/SPIRAL/ink/in_ef/px/T18_mask.npy'; r0, c0, S = 0, 1696, 448
    z = zarr.open(Z, mode='r')['0']; z.shape[0] == 23 or sys.exit('not 23 layers'); v = np.asarray(z[3:20, r0:r0 + S, c0:c0 + S]); p = np.asarray(np.load(MK, mmap_mode='r')[r0:r0 + S, c0:c0 + S]).astype(bool)
    v.shape == (17, S, S) and p.shape == (S, S) or sys.exit('window outside the turn'); st = stats_window(v, p)
    R = dict(code=md5f(os.path.abspath(__file__)), window='K130_0001', render=Z, mask=MK, r0=r0, c0=c0, size=S, layers=[3, 19], tag='released, not blind', papyrus_share=float(p.mean()), stats=st)
    f = f'{OUT}/HOST_DRY0211.json'; json.dump(R, open(f, 'w'), indent=1); print(json.dumps(R), flush=True); print(f'{f} {md5f(f)}', flush=True)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('run at nice >= 15')
    {'cells': cells, 'dry0211': dry0211}[sys.argv[1]]()
