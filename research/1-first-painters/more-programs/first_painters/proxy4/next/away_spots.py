"""INK AWAY FROM PLACE, step 1: which real letters of the 33 selection windows can be moved at all? GEOMETRY ONLY: labels and papyrus masks, no CT value, no reader.
Letters: every 0814 / 0139 letter of cg5.Pack(.., 'inner') of one of the three strength classes; its crop by the pack's own rule P.pos (seed [8101, fold, letter]). Outline K = items3.outline, ink margin m = 8 px, Km = K + m.
BARE SPOT: lab place's rule (maskx.py 01f4c268 ok_at, 'any' spots), word for word except that the needed ring pixels are taken as rings of K without its own-place mask: no teacher ink (t >= 64) within 4 px of K, at least the letter's papyrus share under K, rings 2-8 and 16-34 px all papyrus and at least 8 px from any labelled ink. Added: Km is all papyrus without teacher ink. Seed [8102, fold, letter], TRIES tries, up to 8 spots; spots may overlap each other.
"""
import argparse, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import cv2, numpy as np, a3data as A, items3, items4; cg5 = items3.cg5; MPX = 8
sdist = lambda K: cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
far = lambda T, pp, sd: pp & (cv2.distanceTransform((~((T > 64) & (sd > 4))).astype(np.uint8), cv2.DIST_L2, 5) > 8)
def ok_at(T, Pp, y, x, K, sd, need, kp):
    Tc, Pc = T[y:y + 160, x:x + 160], Pp[y:y + 160, x:x + 160]
    if ((Tc >= 64) & (sd <= MPX)).any() or Pc[K].mean() < kp or not Pc[need | (sd <= MPX)].all(): return False
    return bool(far(Tc, Pc, sd)[need].all())
def spots(P, w, K, sd, kp, rng, tries, cap=8):
    T, Pp = np.asarray(P.t[w]), np.asarray(P.pap[w]).astype(bool); Hh, W = T.shape; need = ((sd > 2) & (sd <= 8)) | ((sd >= 16) & (sd <= 34)); got = []
    for _ in range(tries):
        if len(got) == cap: break
        y, x = int(rng.integers(0, Hh - 159)), int(rng.integers(0, W - 159))
        if (y, x) not in got and ok_at(T, Pp, y, x, K, sd, need, kp): got.append((y, x))
    return got
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('pack'); p.add_argument('out'); p.add_argument('--tries', type=int, default=1500); a = p.parse_args(); cv2.setNumThreads(1); R, S, t0 = [], [], time.time(); nopos = 0
    for f in (0, 1):
        P = cg5.Pack(a.pack, f, 'inner')
        for b, bn in enumerate(cg5.BINS):
            for j in map(int, P.by[bn]):
                w = int(P.comps[j, 0]); sc = P.w[w]['sample']
                if sc not in items4.SC: continue
                d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own')
                if d is None: nopos += 1; continue
                K = d['K'].astype(bool); y, x = int(d['y0']), int(d['x0']); sd = sdist(K); kp = float(np.asarray(P.pap[w][y:y + 160, x:x + 160])[K].mean()); rng = np.random.default_rng([8102, f, j]); own = spots(P, w, K, sd, kp, rng, a.tries); oth = []
                if len(own) < 2:
                    for v in rng.permutation([i for i in range(P.N) if i != w and P.segs[i] == P.segs[w]]).tolist():
                        oth += [(v, *q) for q in spots(P, v, K, sd, kp, rng, a.tries)]
                        if len(oth) >= 8: break
                R.append((f, b, j, w, y, x, int(K.sum()), len(own), len(oth))); S.append((own + [(-1, -1)] * 8)[:8])
        print(f'fold {f}: {len(R)} letters so far, {time.time() - t0:.0f} s', flush=True)
    R = np.array(R); P_ = {f: cg5.Pack(a.pack, f, 'inner') for f in (0, 1)}; sc = np.array([P_[r[0]].w[r[3]]['sample'] for r in R]); pl = np.array([str(P_[r[0]].segs[r[3]]) for r in R]); np.savez(a.out, rows=R, spots=np.array(S), sample=sc, place=pl, cols=np.array('fold bin comp win y x n_ink n_own n_other'.split()), code=A.md5f(os.path.abspath(__file__))); print('letters without a crop position:', nopos)
    for s in sorted(set(sc)):
        for b in (None, 0, 1, 2):
            m = (sc == s) & (np.ones(len(R), bool) if b is None else R[:, 1] == b); two = m & (R[:, 7] >= 2); wid = m & ((R[:, 7] >= 2) | (R[:, 8] >= 2)); print(f"{s} {'all' if b is None else ('faint', 'mid', 'strong')[b]:6s}: {m.sum()} letters on {len(set(pl[m]))} places; 2 bare spots in their own window {two.sum()} on {len(set(pl[two]))} places; or in another window of the same piece {wid.sum()} on {len(set(pl[wid]))} places")
