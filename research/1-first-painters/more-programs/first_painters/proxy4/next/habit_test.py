"""the checker's cause (a), 22:09: can a labelling habit alone, outlines drawn where the papyrus looks bright at the ink's depth, make depth_test.py's two numbers on BARE papyrus, with no ink? Planted test, bare spots only for the plant; diagnosis.
REDRAWN OUTLINE: same area as the letter's, taken from its surroundings (up to 12 px off the old outline, away from other ink): the px with the highest  g * (brightness map at the ink's depth, smoothed s px, in its own spread) - (signed distance to the old outline) / 4 px.  g = how much the hand follows brightness: 0 = the old outline. For each s, g is set so that the redrawn outlines on bare papyrus are as bright as real letters are ('strength' real - bare).
WHOLE-SPOT CHOICE (second habit): of the letter's 48 bare candidates the one whose 'strength' is nearest to the real letter's own.
Contrast and depth weights exactly as depth_test.py; minus the same bare spot (redrawn) or today's bare spot (choice).
"""
import os, pickle, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import cv2, numpy as np, kit3 as K, depth_test as DT, host3 as HO; from multiprocessing import Pool, get_context; from scipy import ndimage as ndi
GR = (0., .5, 1., 2., 4., 8.); SM = (2., 4.)
def num(X, m): v = X[:, m]; c = v - v.mean(1, keepdims=True); s = np.sqrt((c ** 2).mean(1)); return np.concatenate([(c[1:] * c[:-1]).mean(1) / (s[1:] * s[:-1]), 2 * np.log(s), (c ** 3).mean(1) / s ** 3])
def redraw(a):
    x = a; z = dict(np.load(f"{K._G['d']}/{x['f']}")); k, Nh, w = z['K'], z['Nh'], K._G['q'][0]; t = z['st'][1]; X = (z['B'].astype(np.float32) - np.float32(t[0])) / np.float32(t[1]); m = np.tensordot(w, X, 1).astype(np.float32); sd = cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5); ok = (sd <= 12) & (z['free'] | k); n = int(k.sum()); r = num(X, Nh); o = []
    for s in SM:
        b = cv2.GaussianBlur(m, (0, 0), s); b = (b - b[ok].mean()) / b[ok].std()
        for g in GR: f = np.where(ok, g * b - sd / 4, -np.inf); K2 = np.zeros_like(k); K2.ravel()[np.argpartition(-f.ravel(), n)[:n]] = True; o.append((float(m[K2].mean() - m[k].mean()), num(X, K2) - r, float((K2 & k).sum() / n)))
    return num(X, k) - r, o
def spot(a):
    x, q, d = a; z = dict(np.load(f"{d}/{x['f']}")); D, P = HO.get(x['f'][:2]); h = P.names[q['win']]; cut = lambda a: np.array(a[..., q['y']:q['y'] + 160, q['x']:q['x'] + 160]); t = cut(D.T(h)); sd, _ = K.Q1.region(z['K'], np.ones((160, 160), bool)); N = z['N'] & z['free'] & (ndi.distance_transform_edt(~((t >= 64) & (sd > 6))) >= 20) & ~cut(P.bad[q['win']]); st = HO._W['px'].norm_stats(D, [h])[0]; X = (cut(D.V(h)).astype(np.float32) - np.float32(st[0])) / np.float32(st[1]); return num(X, z['K']) - num(X, N)
if __name__ == '__main__':
    d, hd, pack, split = sys.argv[1:5]; part = sys.argv[5] if len(sys.argv) > 5 else 'TUNE'; J, A, W = DT.run(d, part); T = K.load(d, part); Jt, At, Wt = (J, A, W) if part == 'TUNE' else DT.run(d, 'TUNE'); pr = np.maximum((Wt @ At[4])[0], 0); pr /= pr.sum(); pp = (pr[1:] + pr[:-1]) / 2; pp /= pp.sum()
    def con(y): v = W @ y; return [(lambda t: (t[0], *np.percentile(t[1:], [1.25, 98.75])))(v[:, s] @ q - v[:, s].mean(1)) for s, q in ((slice(33, 50), pr), (slice(0, 16), pp))]
    f = lambda c: f'skew {c[0][0]:+.4f} [{c[0][1]:+.4f}, {c[0][2]:+.4f}] | neighbouring layers {c[1][0]:+.4f} [{c[1][1]:+.4f}, {c[1][2]:+.4f}]'
    target = float((W @ np.array([a['strength'] - b['strength'] for a, b in zip(T['REAL'], T['BLANK'])]))[0]); print(f"{part}, {len(J)} letters. Real letters are {target:+.3f} brighter than bare spots. 97.5 % ranges."); print('REAL INK - bare spot               ', f(con(A[0] - A[1])))
    with Pool(4, K.init, (d, [])) as p: O = p.map(redraw, J, chunksize=8)
    B = np.array([o[0] for o in O])
    for i, s in enumerate(SM):
        br = [float((W @ np.array([o[1][i * len(GR) + j][0] for o in O]))[0]) for j in range(len(GR))]; g = np.interp(target, br, GR) if br[-1] >= target else np.nan; print(f' smoothing {s:.0f} px, brightness gained at g =', ', '.join(f'{a:g}: {b:+.3f}' for a, b in zip(GR, br)), '| g for real brightness:', round(float(g), 2))
        for j in range(1, len(GR)): Y = np.array([o[1][i * len(GR) + j][1] for o in O]); print(f'  REDRAWN on bare papyrus, g {GR[j]:g}, gains {br[j]:+.3f}, overlap {np.mean([o[1][i * len(GR) + j][2] for o in O]):.2f}:', f(con(Y - B)))
    C = pickle.load(open(f'{hd}/HOST3_{part}.pkl', 'rb')); b = [int(np.argmin([abs(q['num']['strength'] - r['strength']) for q in c])) for r, c in zip(T['REAL'], C)]
    with get_context('spawn').Pool(4, HO.world, ((d, pack, split, ''),)) as p: Y = np.array(p.map(spot, [(x, C[k][b[k]], d) for k, x in enumerate(J)], chunksize=8)); Z = np.array(p.map(spot, [(x, C[k][0], d) for k, x in enumerate(J)], chunksize=8))
    print(f"WHOLE SPOT chosen by brightness - first candidate (brighter by {float((W @ np.array([C[k][b[k]]['num']['strength'] - C[k][0]['num']['strength'] for k in range(len(C))]))[0]):+.3f}):", f(con(Y - Z))); print('habit_test', K.md5(os.path.abspath(__file__)))
