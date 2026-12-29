"""INK AWAY FROM PLACE, step 1b (the checker, 14:51): for every letter of SPOTS33.npz the first PAIR (donor, target) of its bare spots, in the order they were drawn, whose K + 8 px areas lie at least 8 px apart. GEOMETRY ONLY. A letter whose stored spots (up to 8) hold no such pair gets more draws by the same rule (seed [8103, fold, letter], TRIES tries, each new spot tested against all kept ones); without a pair after that it is left out and counted.
"""
import argparse, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, away_spots as AS; A, cg5 = AS.A, AS.cg5; GAP = 8
def apart(sd, p, q):
    """True if K + 8 px at p and at q are at least GAP px apart (distance between the two areas)"""
    dy, dx = q[0] - p[0], q[1] - p[1]
    if abs(dy) >= 160 + GAP or abs(dx) >= 160 + GAP: return True
    a = np.zeros((160 + 2 * 170, 160 + 2 * 170), bool); b = a.copy(); Km = sd <= AS.MPX; a[170:330, 170:330] = Km; b[170 + dy:330 + dy, 170 + dx:330 + dx] = Km; return float(cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)[b].min()) > GAP
def first(sd, S):
    for j in range(1, len(S)):
        for i in range(j):
            if apart(sd, S[i], S[j]): return S[i], S[j]
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'spots', 'out')]; p.add_argument('--tries', type=int, default=6000); a = p.parse_args(); cv2.setNumThreads(1); Z = np.load(a.spots); R = Z['rows']; PK = {f: cg5.Pack(a.pack, f, 'inner') for f in (0, 1)}; Q = np.full((len(R), 2, 2), -1); how = np.zeros(len(R), int); t0 = time.time()
    for n, r in enumerate(R):
        f, b, j, w, y, x = map(int, r[:6]); P = PK[f]; S = [tuple(map(int, s)) for s in Z['spots'][n] if s[0] >= 0]
        if not S: continue
        K = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own')['K'].astype(bool); assert K.sum() == r[6]; sd = AS.sdist(K); z = first(sd, S); how[n] = 1
        if z is None:
            T, Pp = np.asarray(P.t[w]), np.asarray(P.pap[w]).astype(bool); kp = float(Pp[y:y + 160, x:x + 160][K].mean()); need = ((sd > 2) & (sd <= 8)) | ((sd >= 16) & (sd <= 34)); g = np.random.default_rng([8103, f, j]); how[n] = 2
            for _ in range(a.tries):
                q = int(g.integers(0, T.shape[0] - 159)), int(g.integers(0, T.shape[1] - 159)); e = next((s for s in S if q != s and apart(sd, s, q)), None)
                if e and AS.ok_at(T, Pp, *q, K, sd, need, kp): z = e, q; break
        if z is None: how[n] = 0; continue
        Q[n] = z
    ok = Q[:, 0, 0] >= 0; J = __import__('json').load(open(f'{os.path.dirname(os.path.dirname(os.path.dirname(H)))}/data/proxy4/LIST_ea1.json'))['windows']; win = np.array([PK[r[0]].names[r[3]] for r in R]); com = np.array([J[w]['comp'] for w in win]); np.savez(a.out, rows=R, pair=Q, how=how, sample=Z['sample'], comp=com, win=win, spots=np.array(A.md5f(a.spots)), code=np.array(A.md5f(os.path.abspath(__file__))))
    for s in sorted(set(Z['sample'])):
        m = Z['sample'] == s; had = m & (R[:, 7] >= 2); k = m & ok; u, c = np.unique(com[k], return_counts=True); e = lambda w: 1 / ((w / w.sum()) ** 2).sum(); print(f'{s}: {m.sum()} letters, {had.sum()} with two spots, {k.sum()} with a pair 8 px apart (first spots {int((k & (how == 1)).sum())}, more draws {int((k & (how == 2)).sum())}); strengths {np.bincount(R[k, 1], minlength=3).tolist()}; {len(u)} places, effective {e(c.astype(float)):.1f} with every letter equal, {e(np.sqrt(c)):.1f} with rule59 place weights; largest place {c.max()} letters; {time.time() - t0:.0f} s')
