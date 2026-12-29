"""fit_pen.py SIDE[:SHIFT] ... (SHIFT = px inside the teacher's outline where lab fine's edge profile says the ink ends, the judge 00:20:04; 0 = the outline itself): the one number 'pen' of dial Pg, per side, from the outlines of lab fine's clear letters of that side's OWN training half. Outline maps only: no scan, no reader, no score.
Real: FM_clear<SIDE>.npz sd = distance to the piece's edge in a 128 px patch round a random ink px of each clear piece (clear2.py one()). Page: the same sampling on pages: every piece of ink (touching letters count as one piece, as in the teacher's map), a random ink px of it, the same two conditions in the middle 64 px box.
Fit: the pen factor on a fixed grid whose depth curve (share of ink px deeper than d) lies closest to real's, largest gap; then 200 redraws of the real PLACES give its spread."""
import sys, json, hashlib, importlib.util as iu, numpy as np, cv2; from scipy import ndimage as ndi; cv2.setNumThreads(1); H = 'LABS/loop_r5'; F = 'LABS/fine/big/FM_clear{}.npz'
MD = dict(A='d0402586bef988a17f5a7a7d2d04e06f', B='24afccd40bf7e388b7552b259fba6571'); GRID = [1., 1.5, 1.75, 2., 2.25, 2.5, 2.75, 3., 3.5]; NP = 24; C = 64; DB = np.arange(0, 60.5, .5)
s = iu.spec_from_file_location('gen', 'LABS/script0211/code/gen.py'); gen = iu.module_from_spec(s); s.loader.exec_module(gen); BX = np.zeros((128, 128), bool); BX[32:96, 32:96] = True
sdist = lambda k: cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5); hist = lambda sd: np.histogram(np.clip(-sd[sd <= 0], 0, 59.9), DB)[0]
def pages(f, n=NP):
    o = []; w = []
    for i in range(n):
        r = np.random.default_rng([901, i]); S = gen.scribe(r, float(r.uniform(400, 620))); S['gap'] += (f - 1) * S['pen'] / S['h']; S['pen'] *= f; M = gen.page(r, S, 960)[0]; lab, k = ndi.label(M); g = np.random.default_rng([902, i])
        for c in range(1, k + 1):
            m = lab == c; q = np.argwhere(m[C:-C + 1, C:-C + 1]) + C
            if m.sum() < 120 or not len(q): continue
            sd = sdist(m)
            for cy, cx in q[g.permutation(len(q))[:6]]:
                p = sd[cy - C:cy + C, cx - C:cx + C]
                if ((p <= 0) & BX).sum() < 200 or ((p > 2) & BX).sum() < 200: continue
                o.append(hist(p)); w.append(2 * -p.min()); break
    return np.array(o, float), np.array(w)
P = {f: pages(f) for f in GRID}; cum = lambda h: 1 - np.cumsum(h.sum(0)) / h.sum(); PC = {f: cum(P[f][0]) for f in GRID}; bands = lambda h: [round(float(v), 3) for v in np.add.reduceat(h.sum(0), [0, 12, 18, 26, 36]) / h.sum()]
for arg in sys.argv[1:]:
    side, _, sh = arg.partition(':'); sh = float(sh or 0); fn = F.format(side); hashlib.md5(open(fn, 'rb').read()).hexdigest() == MD[side] or sys.exit('md5'); z = np.load(fn); SD = [q + sh for q in z['sd']]; keep = np.array([(q <= 0).sum() >= 200 for q in SD]); SD = [q for q, k in zip(SD, keep) if k]; R = np.array([hist(q) for q in SD], float); pl = z['place'].astype(str)[keep]; u, gi = np.unique(pl, return_inverse=True); RC = cum(R); W = [2 * -q.min() for q in SD]
    print(f'{side} (trains on {dict(A="P4B", B="P4A")[side]}) shift {sh:g} px, real: {len(R)} pieces, {len(u)} places, bands 0-6 / 6-9 / 9-13 / 13-18 / 18+: {bands(R)}, widest place median {np.median(W):.0f} px')
    for f in GRID: print(f'{side} pen x {f:<4g} largest gap {np.abs(PC[f] - RC).max():.3f}  bands {bands(P[f][0])}  widest place median {np.median(P[f][1]):.0f} px  pieces {len(P[f][0])}')
    best = lambda c: min(GRID, key=lambda f: np.abs(PC[f] - c).max()); g = np.random.default_rng(903); b = [best(cum(np.concatenate([R[gi == j] for j in g.integers(0, len(u), len(u))]))) for _ in range(200)]
    print(f'{side} FIT pen = {best(RC):g}; redrawn places give {dict(zip(*[v.tolist() for v in np.unique(b, return_counts=True)]))}', flush=True)
