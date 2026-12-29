"""facelink.py look|say (lab breakink): is ink's weaker link between the depths at the face real, or made by the face moving under ink? PHerc 0139, windings not on the net's list, every clear mark; the same outline on a clean bare field of the same window. Face A: found on the greys as they are. Face B: found only on papyrus over 6 px outside the outline and carried across it, for ink and bare alike. Papyrus and labels only, no net."""
import os, sys, json, time; os.environ['OMP_NUM_THREADS'] = '1'; sys.path.insert(0, 'LABS/inkphysics/code'); sys.dont_write_bytecode = True
import numpy as np, cv2, ink; cv2.setNumThreads(1); A, L, T = 'DISK/Prizes/atra9', 'DISK/Prizes/OURREADER_W/labels', 'DISK/Prizes/faint'; N = 128; t0 = time.time(); S = json.load(open('LABS/mark/SEGS139.json'))
WIND = {'look': (23, 34, 37, 49, 53), 'say': (24, 36, 38, 47, 51)}[sys.argv[1]]; wind = lambda s: int(S[s].split('-w')[1][:3]) if '-w' in S[s] else 0; g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s); edt = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); U = (-1., 0., 1., 2., 3.)
def faces(V, m):
    f = ink.face(V.astype(np.float32)); ok = np.isfinite(f).astype(np.float32); f = np.where(ok > 0, f, 0).astype(np.float32); w = g(ok, 4.); a = g(f, 4.) / (w + 1e-3); a = np.where(ok > 0, f, a); k = ok * (edt(~m) > 6); b = g(f * k, 9.) / (g(k, 9.) + 1e-4); b2 = g(f * ok, 9.) / (g(ok, 9.) + 1e-4); return a.astype(np.float32), b.astype(np.float32), float((b2 - b)[m].mean()), float(a[m].mean() - b[m].mean())
def relief(V, m):
    """height of the face (layers, up = outwards): lift inside against a ring 8 to 20 px out; roughness of its waves under 8, 8 to 24 px; sheet thickness (layers over 78 grey next to the face); greys at 1 and 4.5 px inside against the ring"""
    f = ink.face(V.astype(np.float32)); ok = np.isfinite(f); d = edt(~m); inn, ring = m & (edt(m) > 2) & ok, (d > 8) & (d < 20) & ok; h = np.where(ok, f, np.median(f[ok])).astype(np.float32); h = cv2.medianBlur(h, 5); a, b = h - g(h, 1.5), g(h, 1.5) - g(h, 5.); S = V > 78; z = np.arange(len(V))[:, None, None]; thick = (S & (z <= h[None] + .5) & (z > h[None] - 8)).sum(0); y, x = np.indices(m.shape); lev = lambda u: V[np.clip(np.rint(h - u).astype(int), 0, 15), y, x].astype(float); med = lambda q: float(np.mean(q[inn]) - np.mean(q[ring])) if ring.sum() > 200 else np.nan
    return [med(h), np.log(a[inn].std() + .02), np.log(b[inn].std() + .02), med(thick), med(lev(1.)), med(lev(4.5)), ok[m].mean()]
NAME = ['lift', 'rough <8 px', 'rough 8-24', 'thickness', 'grey 1 in', 'grey 4.5 in', 'face found']; R = []; W = []; ANS = []; WD = []
PA = {'r1': np.load(f'{T}/r1_a.npz')['p']}; q3 = np.load(f'{T}/r3_a.npz')['p']; n3 = len(np.load(f'{T}/r3_y139b_m.npz')['w']); PA['r3_y139b'], PA['r3_y139c'] = q3[:n3], q3[n3:]
for f, p in (('r1', 'y139a'), ('r3_y139b', 'y139b'), ('r3_y139c', 'y139c')):
    z = np.load(f'{T}/{f}_m.npz'); m, w, y, x, kind = (z[k] for k in 'm w y x kind'.split()); nm = json.load(open(f'{A}/{p}/names.json')); lab = np.load(f'{L}/{p}_b.npy', mmap_mode='r'); v = np.load(f'{A}/{p}/v.npy', mmap_mode='r')
    for n in sorted({int(a) for a in w[kind == 1]}):
        if wind(nm[n]['seg']) not in WIND or (p == 'y139a' and n in (98, 104)): continue
        B, V = np.asarray(lab[n]), np.asarray(v[n][:16]); e = np.arange(0, 897, 16)
        for i in np.flatnonzero((w == n) & (kind == 1)):
            mk = np.zeros((N, N), bool); mk[16:112, 16:112] = m[i] == 1; cy, cx = int(y[i]), int(x[i])
            if not 800 < mk.sum() < 7000: continue
            wide = edt(~mk) <= 12; q = V[:, cy:cy + N, cx:cx + N]
            if (q == 0)[:, wide].any(): continue
            C = sorted(((np.hypot(a - cy, c - cx), a, c) for a in e for c in e))[1:150]; fld = None
            for _, a, c in C:
                if (B[a:a + N, c:c + N][wide] == 0).all() and not (V[:, a:a + N, c:c + N] == 0)[:, wide].any(): fld = V[:, a:a + N, c:c + N]; break
            if fld is None: continue
            z_ = np.clip(PA[f][i], 1e-5, 1 - 1e-5); lo = np.log(z_ / (1 - z_)); s_ = np.s_[16:112, 16:112]; ANS.append(lo[(edt(mk) > 2)[s_]].mean()); R.append([relief(q, mk), relief(fld, mk)]); W.append((p, n)); WD.append(wind(nm[n]['seg']))
R = np.array(R, float); ANS = np.array(ANS); WD = np.array(WD); u = sorted(set(W)); idx = np.array([u.index(a) for a in W]); r = np.random.default_rng(3).integers(0, len(u), (3000, len(u)))
def ci(d): k = np.isfinite(d); a, c = np.bincount(idx[k], d[k], len(u)), np.bincount(idx[k], minlength=len(u)); b = a[r].sum(1) / np.maximum(c[r].sum(1), 1); return f'{d[k].mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]'
from scipy.stats import rankdata
def cor(x, y):
    k = np.isfinite(x) & np.isfinite(y); o = lambda v: v - np.array([v[WD[k] == c].mean() for c in WD[k]]); x, y = o(rankdata(x[k])), o(rankdata(y[k])); S_ = [np.bincount(idx[k], q, len(u)) for q in (x * y, x * x, y * y)]; b = S_[0][r].sum(1) / np.sqrt(S_[1][r].sum(1) * S_[2][r].sum(1)); return f'{(x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()):+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]'
print(sys.argv[1], len(R), 'strokes', len(u), 'windows; stroke against its ring, less the same outline on bare papyrus [95 % by windows] | goes with the answer from stroke to stroke (ranks, winding out)')
for j, n in enumerate(NAME): print(f'  {n:12s} ink {np.nanmean(R[:, 0, j]):+.2f} bare {np.nanmean(R[:, 1, j]):+.2f} | ink less bare {ci(R[:, 0, j] - R[:, 1, j])} | with answer {cor(R[:, 0, j], ANS)}')
np.savez(os.path.dirname(os.path.abspath(__file__)) + f'/relief_{sys.argv[1]}.npz', R=R, ANS=ANS, WD=WD, W=np.array(W)); print('RELIEF DONE')
