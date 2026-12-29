"""lab inkspec arms.py: a stroke and its fakes on the same bare host. Fakes come from lab seen's cracks.py d8bafe6b and disorder.py 0d371904 (md5 checked), version 9 from cuts.py. No ink in tile8, tile8s, tile16, bend4, crack10, crack20, plate15; own = real letter moved; own_t = bare spot moved."""
import sys, hashlib; from inkbase import *
_C = 'LABS/seen/code/cracks.py'; _s = open(_C).read(); assert hashlib.md5(_s.encode()).hexdigest() == 'd8bafe6b4f8a9624df2d8880aacba240'
_a = sys.argv; sys.argv = ['cracks', 'none']; K9 = {'__name__': 'k9'}; exec(_s.rsplit('if __name__ ==', 1)[0], K9); sys.argv = _a
quilt, bare_px, plates, move, GR, LW = (K9[n] for n in ('quilt', 'bare_px', 'plates', 'move', 'GR', 'LW')); NAMES = ('own', 'own_t', 'other', 'v9', 'v9x10', 'tile8', 'tile8s', 'tile16', 'bend4', 'crack10', 'crack20', 'plate15', 'slide1', 'upside', 'negative', 'shift6')
def fakes(S, i, q, names=NAMES):
    """-> dict of (128, 128, 17) grey crops incl. near, far, far2, letter; k = scored px (inside, middle 64 px)"""
    L, N, F, G2 = get(S, i); sd = S.sd[i]; k = (sd <= 0) & BOX; w = fadew(sd); g = lambda j: np.random.default_rng([900070, int(i), j]); O = dict(near=N, far=F, far2=G2, letter=L); want = set(names); ad = lambda n, f: n in want and O.__setitem__(n, put(N, f(), w))
    ad('own', lambda: L); ad('own_t', lambda: F); ad('upside', lambda: L[..., ::-1]); ad('negative', lambda: 2 * N[k].mean(0) - N); ad('shift6', lambda: np.roll(N, 6, 1))          # the last two: the skeptic's bad paints, the host's own papyrus turned over or moved
    if 'other' in want: j, _ = donor(S, i); (a, b), (aj, bj) = S.st[S.win[i]], S.st[S.win[j]]; Y = get(S, j)[0]; O['other'] = put(N, np.where(Y == 0, 0, np.clip((Y - aj) / bj * b + a, 1, 255)), fadew(np.maximum(sd, S.sd[j])))
    if want & {'v9', 'v9x10'}: ch = change9(S, i, N, q); [n in want and O.__setitem__(n, np.where(N == 0, 0, np.clip(np.rint(N + m * ch), 0, 255)).astype(np.float32)) for n, m in (('v9', 1), ('v9x10', 10))]
    if want & {'tile8', 'tile8s', 'tile16'}: bp = bare_px(S, i); ad('tile8', lambda: quilt(N, 8, g(8), 0, bp)[0]); ad('tile8s', lambda: quilt(N, 8, g(8), 4, bp)[0]); ad('tile16', lambda: quilt(N, 16, g(16), 0, bp)[0])
    if 'bend4' in want: d = [cv2.GaussianBlur(z, (0, 0), 6.) for z in g(1).standard_normal((2, 128, 128)).astype(np.float32)]; d = [z / z[k].std() for z in d]; ad('bend4', lambda: move(N, 4 * d[0], 4 * d[1]))
    if want & {'crack10', 'crack20', 'plate15'}: c_, b = plates(g(5)); h = g(6).standard_normal(c_.max() + 1).astype(np.float32)[c_]; h = (h - h[k].mean()) / h[k].std(); ad('crack10', lambda: N - 10 * b[..., None] * LW); ad('crack20', lambda: N - 20 * b[..., None] * LW); ad('plate15', lambda: N + 15 * h[..., None] * LW)
    if 'slide1' in want: s = g(7).standard_normal((17, 2)); s = np.rint((s - s.mean(0)) / s.std(0)).astype(int); ad('slide1', lambda: np.stack([np.roll(L[..., l], tuple(s[l]), (0, 1)) for l in range(17)], -1))
    return O, k
