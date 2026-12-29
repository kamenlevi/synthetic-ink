"""lab diverse frame_prep.py: inputs for frame_test.py 384457ba (the test rules / (300b)). COUNT-ONLY: writes per-letter profiles, prints counts and identity checks, never a depth number.
Letters = methodB bcf84ffc's own selection (imported unchanged, one window at a time); only the FILED letters are kept: matched on (window, filed surface E3 to 1e-6), and h_site's E4 must equal the filed E4.
For X in {the letter; its PSEUDO-LETTER = the same outline on bare papyrus at methodB's far site D, 64-160 px away} the SAME steps run:
  sites S1..S3: methodB's NEAR rule around X (its bad mask, < 1 % empty, 8 px apart, <= 64 px) but edge distance >= 21 px instead of 8, so no site touches the 11-20 px ring that E4 reads;
  p(z) = log mean CT under the outline at X minus at S1 (the divisor), 17 absolute layers; E3 = E.surface(mean profile of S2, S3; S2 alone if there are two): S1 never helps pick; E4 = depth.h_site's ring height around X (the painter's surface).
A letter is kept only if both it and its pseudo-letter have >= 2 sites and both surfaces.
Why a pseudo-letter and not 'bare site minus divisor' at the letter's surfaces: the letter sits inside its own ring and among its own sites, a bare site does not, so only a pseudo-letter carries the same geometry; without ink it must read 0.
"""
import os, sys, json, time, hashlib
os.environ['FE3HOST_THREADS'] = '2'; LB = 'LABS/'; FE = f'{LB}/fe3host'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
md5f(f'{FE}/methodB.py').startswith('bcf84ffc') or sys.exit('REFUSED: methodB.py changed'); _a = sys.argv; sys.argv = [_a[0]]; sys.path.insert(0, FE)
import methodB as MB; sys.argv = _a
import numpy as np, cv2, train3arms11 as Q
cv2.setNumThreads(2); E, DP = MB.E, MB.DP; EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); INNER, NMAX = 21.0, 64
FILED = {'P4B': (f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'cd2ef46231bf393febfba976e37e91d3'), 'P4A': (f'{FE}/out/T_P4_VC_P4A.json', '9dc74c58b5737a9f1761fca1f20881a4')}
_g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = _g[np.lexsort((_g[:, 1], _g[:, 0], (_g ** 2).sum(1)))][1:]
def sites(p0, k, bad, vz):
    """<= 3 bare sites around the outline k at p0 (row, col), nearest first by offset"""
    HW, (h, w) = bad.shape, k.shape; m = NMAX + max(h, w) + 2; y0, x0 = max(0, p0[0] - m), max(0, p0[1] - m); y1, x1 = min(HW[0], p0[0] + h + m), min(HW[1], p0[1] + w + m); KW = np.zeros((y1 - y0, x1 - x0), bool); oy, ox = p0[0] - y0, p0[1] - x0; KW[oy:oy + h, ox:ox + w] = k
    b, v = bad[y0:y1, x0:x1], vz[y0:y1, x0:x1]; dk = cv2.distanceTransform((~KW).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); cb = cv2.matchTemplate((b | KW).astype(np.float32), k.astype(np.float32), cv2.TM_CCORR)
    A = OFF + (oy, ox); A = A[(A[:, 0] >= 0) & (A[:, 1] >= 0) & (A[:, 0] < cb.shape[0]) & (A[:, 1] < cb.shape[1])]; A = A[cb[A[:, 0], A[:, 1]] < .5]; kd = cv2.dilate(np.pad(k, 8).astype(np.uint8), EL).astype(bool); out = []
    def apart(p, q):
        da, db = q[0] - p[0], q[1] - p[1]
        if abs(da) >= h + 8 or abs(db) >= w + 8: return True
        o = np.zeros((h + 16 + 2 * abs(da), w + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w] = k; return not (o & z).any()
    for a, c in A:
        a, c = int(a), int(c); s = (slice(a, a + h), slice(c, c + w))
        if b[s][k].any() or v[s][k].mean() >= .01: continue
        d = float(dk[s][k].min())
        if INNER <= d <= NMAX and all(apart(u, (a, c)) for u in out):
            out.append((a, c))
            if len(out) == 3: break
    return [(a + y0, c + x0) for a, c in out]
def one(V, ok, bad, vz, p, k):
    S = sites(p, k, bad, vz)
    if len(S) < 2: return None
    f = lambda q: np.asarray(V[:, q[0]:q[0] + k.shape[0], q[1]:q[1] + k.shape[1]], np.float64)[:, k].mean(1); X, P = f(p), [f(q) for q in S]; e4 = DP.h_site(Q, V, ok, p, k)[1]
    if e4 is None or X.min() <= 0 or P[0].min() <= 0: return None
    return np.log(X) - np.log(P[0]), float(E.surface(np.mean(P[1:], 0))), float(e4), len(S)
def main():
    half, out = sys.argv[1:3]; lim = int(sys.argv[4]) if '--limit' in sys.argv else None; t0 = time.time(); f, m = FILED[half]; md5f(f) == m or sys.exit('REFUSED: filed JSON changed'); FD = json.load(open(f))['depth']; px = E.A.frozen()[1]; W = MB.windows(half); by = {}
    for q, o in enumerate(FD): by.setdefault(int(o['w']), []).append((float(o['E3']), o['E4'], q))
    R, C = [], dict(filed=len(FD), filed_seen=0, matched=0, e4_equal=0, e4_none=0, no_D=0, letter_lt2=0, pseudo_lt2=0, kept=0)
    for wi, w in enumerate(W[:lim]):
        C['filed_seen'] += len(by.get(wi, []))
        if wi not in by: continue
        Vw = MB.View([w], 'VC'); L, _ = MB.letters(px, Vw); V = np.asarray(Vw.sv[0]); lab, pap, t = np.asarray(Vw.lab[0]), Vw.pap[0], np.asarray(Vw.t[0]); vz = (V == 0).mean(0).astype(np.float32); bad = cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), EL).astype(bool) | ~pap; ok = lab == 0
        for l in L:
            s = float(E.surface(np.mean([E.site_feats(V, p, l['k'], 8., 1.)[0] for p in l['near']], 0))); h = [x for x in by[wi] if abs(x[0] - s) < 1e-6]
            if len(h) != 1: continue
            C['matched'] += 1; e4 = DP.h_site(Q, V, ok, l['own'], l['k'])[1]
            if h[0][1] is None: C['e4_none'] += 1; continue
            C['e4_equal'] += abs(e4 - h[0][1]) < 1e-6
            if l['D'] is None: C['no_D'] += 1; continue
            a = one(V, ok, bad, vz, l['own'], l['k'])
            if a is None: C['letter_lt2'] += 1; continue
            b = one(V, ok, bad, vz, l['D'], l['k'])
            if b is None: C['pseudo_lt2'] += 1; continue
            C['kept'] += 1; R.append((a, b, l['place'], h[0][2]))
        if wi % 30 == 0: print(half, wi, 'of', len(W), C, f'{time.time() - t0:.0f} s', flush=True)
    c = lambda i, j: np.array([r[i][j] for r in R]); np.savez(out, p=c(0, 0), E3=c(0, 1), E4=c(0, 2), nsite=c(0, 3), qp=c(1, 0), qE3=c(1, 1), qE4=c(1, 2), qnsite=c(1, 3), place=np.array([r[2] for r in R]), filed_row=np.array([r[3] for r in R]), code=md5f(os.path.abspath(__file__)))
    gate = C['matched'] == C['filed_seen'] and C['e4_equal'] == C['matched'] - C['e4_none']; print(half, C, 'places', len({r[2] for r in R}), '| IDENTITY GATE', 'PASS' if gate else 'FAIL', f'| {out} {md5f(out)} | {time.time() - t0:.0f} s')
if __name__ == '__main__': main()
