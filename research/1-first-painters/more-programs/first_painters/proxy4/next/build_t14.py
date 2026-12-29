"""Builds train3arms14.py from train3arms12.py (FE2 final 8ad0b2f6): + arms RH / RQ / XH / XQ ((194) a608e4eb). Deterministic text patch, asserted counts."""
import hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/train3arms12.py').read(); hashlib.md5(s.encode()).hexdigest() == '8ad0b2f66cb35df23414d65e950b3c7f' or exit('not train3arms12 8ad0b2f6')
def r(a, b):
    global s; assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
r('"""ARM FE2 = FE + EVERY BASIC FIX', '''"""ARMS RH, RQ, XH, XQ (the test rulese4eb's night cases; (190) ab354c21): train3arms12.py 8ad0b2f6 (FE2 final, byte for byte) with FOUR more arms; every other arm and mode unchanged.
 RH = train3arms13 f7ac8345's RH, the same lines: MB's real pool on half(src) = sorted(src)[::2].   RQ = the same on quarter(src) = sorted(src)[::4] (DS-quarter's base, case 3).
 XH (MIX-half, case 2) = RH's batch with its LAST 4 blank crops (slots 12..15) replaced by 2 FE2 swap pairs (FE2's frozen paint, MODE FE2, the swap pool's own stream rng([seed, 8686, k, i]) and Mix's augmentation);
    RH's 8 real-ink crops and its other 4 blank crops byte-identical.   XQ (MIX-quarter, case 3) = the same on RQ's batch.
ARM FE2 = FE + EVERY BASIC FIX''')
r("def pool(arm, a2, px, D, TU, W, c, s, src, ink):\n    global MODE;", '''def half(src): return sorted(src)[::2]      # (190) 3: the training places sorted by id, every second one from the first
def quarter(src): return sorted(src)[::4]      # (194) case 3: every fourth one from the first
class MixB:
    """(194): batch k of the base arm (RH / RQ) with its LAST 4 blank crops (slots 12..15) replaced by 2 swap pairs (pair i -> slots 12 + 2i (view a), 13 + 2i (view b)); train3mix.Mix's per-pair lines otherwise"""
    def __init__(s, real, paint, seed): s.real, s.paint, s.seed, s.k = real, paint, seed, 0
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        X, Y = s.real.at(k); z = np.linspace(-1, 1, X.shape[1], dtype=np.float32)[:, None, None]
        for i in range(2):
            r = np.random.default_rng([s.seed, 8686, k, i]); va, vb, la, lb, _, _ = s.paint.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5      # train3mix.Mix's own lines for pair i
            for m, v, l in ((12 + 2 * i, va, la), (13 + 2 * i, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
        return X, Y
def pool(arm, a2, px, D, TU, W, c, s, src, ink):
    global MODE
    if arm in ('RH', 'RQ'): return T3.C.make(a2, px, D, TU, W, M.ts(c, s), src=T3.S.real_part(a2, D, TU, (half if arm == 'RH' else quarter)(src), s, 100))
    if arm in ('XH', 'XQ'): MODE = 'FE2'; return MixB(pool('RH' if arm == 'XH' else 'RQ', a2, px, D, TU, W, c, s, src, ink), swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, M.ts(c, s)), M.ts(c, s))
   ''')
r("assert arm in ('MS', 'MH', 'MF', 'MN', 'MM', 'MR', 'M2', 'H1', 'FS', 'FM', 'FE', 'FE2') and", "assert arm in ('MS', 'MH', 'MF', 'MN', 'MM', 'MR', 'M2', 'H1', 'FS', 'FM', 'FE', 'FE2', 'RH', 'RQ', 'XH', 'XQ') and")
open(f'{H}/train3arms14.py', 'w').write(s); print('train3arms14', hashlib.md5(s.encode()).hexdigest())
