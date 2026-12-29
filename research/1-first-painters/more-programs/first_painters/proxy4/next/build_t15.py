"""Builds train3arms15.py from train3arms14.py (ad45f354): + mode / arm FE3 (the test rulesdade3) and arms XH3 / XQ3 (MIX-half / MIX-quarter with FE3's paint, (195) 2 lines). Text patch, asserted counts."""
import hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/train3arms14.py').read(); hashlib.md5(s.encode()).hexdigest() == 'ad45f354370af78dffeb6cef6012b374' or exit('not train3arms14 ad45f354')
def r(a, b, c=1):
    global s; assert s.count(a) == c, (a[:70], s.count(a)); s = s.replace(a, b)
r('"""ARMS RH, RQ, XH, XQ', '''"""ARM FE3 (the test rules the test rules a70dade3, under (195) e64e8f3a / (196) 0c63f5dd): FE2's frozen recipe (train3arms12 8ad0b2f6 via train3arms14 ad45f354) with ONLY the depth placement replaced.
 s4 = round(E4), E4 = height() over the ring 11-20 px (window label 0) around the painted letter's K on a 160 px tile centred on K, on the bare host: lab depth depth.py 3a8b3d00 h_site()'s E4,
    read in full and re-typed here (the painter lab imports no LAB file); height() is train3arms11's (identical text in train3arms12). A ring < 200 px -> not painted (-1), as mr_s's None.
 Paint: layers s4 + (-1, 0, +1, +2) with amounts A_FE3 = (.0647, .1040, .1243, .1040) k (shares .163 / .262 / .313 / .262 at FE2's total .3971); nothing on other layers. k = F_FE3 x MX's strength / KREF_H.
 F_FE3 = .256 / FE3's E4-aligned sum over -1..+2 of (log mean over K of rendered - of bare, per layer) at F 1, seed 511, pinned before freeze ((197); 2 dp as (192)).
 Everything else is FE2's: own-support labels, faint donors sized as the store (FIT_W), context .44 (CTX_Q .13, PI_NB .897; neighbours painted at the letter's s4 with FE3's paint), m .76, FE's edge.
 Arms XH3 / XQ3 = XH / XQ with FE3's paint in place of FE2's.
ARMS RH, RQ, XH, XQ''')
r("def mr_s(s, w, ty, tx, i, key):", '''OFF_FE3 = (-1, 0, 1, 2); A_FE3 = (0.0647, 0.1040, 0.1243, 0.1040); F_FE3 = None      # (197): F_FE3 written in from diag_fe3.py on seed 511 before freeze
def e4(V, ok, p, k):
    """(197) / depth.py 3a8b3d00 h_site's E4: height() on the 160 px tile centred on the outline k at window position p; mean over the ring 11-20 px of window label 0; None if the ring < 200 px"""
    H_, Wd = V.shape[1], V.shape[2]; cy, cx = p[0] + k.shape[0] // 2, p[1] + k.shape[1] // 2; ty, tx = int(np.clip(cy - 80, 0, H_ - 160)), int(np.clip(cx - 80, 0, Wd - 160)); h = height(np.asarray(V[:, ty:ty + 160, tx:tx + 160]))
    Kt = np.zeros((H_, Wd), bool); Kt[p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]] = k; Kt = Kt[ty:ty + 160, tx:tx + 160]; d = cv2.distanceTransform((~Kt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= 11) & (d <= 20) & ok[ty:ty + 160, tx:tx + 160]
    return float(h[ring].mean()) if ring.sum() >= 200 else None
def s4_of(s, w, ty, tx, i, key):
    """FE3's two surfaces for one pair (rounded E4 layers, -1 = not painted), in mr_s's form: view a = letter i's K at its own place; view b = partner j's K moved by (dy, dx)"""
    j, dy, dx = (int(q) for q in key); V = s.v[w]; ok = np.asarray(s.lab[w]) == 0; out = []
    for Kt in (np.asarray(s.ink_.lab[i]) == 1, _mv(np.asarray(s.ink_.lab[j]) == 1, dy, dx, False)):
        p, k = pk_of(Kt, ty, tx); e = e4(V, ok, p, k) if p is not None else None; out.append((int(np.rint(e)) if e is not None else -1, 0))
    return out
def mr_s(s, w, ty, tx, i, key):''')
r("def put2(s, B, i, e, ma, Eb, mb, w, ty, tx, key):", '''def fe3(B, E, m, s_, K):
    """FE3's change for one view: fe2's form with layers s_ + OFF_FE3 and amounts A_FE3, k = F_FE3 x MX's letter strength / KREF_H"""
    if not np.asarray(m, bool).any() or s_ < 0: return np.zeros(B.shape, np.float64)
    K = np.asarray(K, bool); K.any() or (_ for _ in ()).throw(AssertionError('FE3: empty label outline')); m = np.asarray(m, bool)
    F_FE3 is not None or (_ for _ in ()).throw(AssertionError('FE3: F_FE3 not written in'))
    k = F_FE3 * float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_H; w = w_fe(K); sup = w > 0; Bf = np.asarray(B, np.float64); O = np.zeros(B.shape, np.float64)
    for o, A in zip(OFF_FE3, A_FE3):
        z = int(s_) + o
        if not 0 <= z < B.shape[0]: continue
        mo = float(Bf[z][m].mean()); mw = float((w[sup] * Bf[z][sup]).sum() / w[sup].sum()); (mw > 0) or (_ for _ in ()).throw(AssertionError('FE3: weighted layer mean not positive'))
        O[z][sup] = k * A * mo * w[sup] * ((1 - M_FE2) + M_FE2 * Bf[z][sup] / mw)
    return O
def fe2x(B, E, m, s_, K): return (fe3 if MODE == 'FE3' else fe2)(B, E, m, s_, K)
def put2(s, B, i, e, ma, Eb, mb, w, ty, tx, key):''')
r("                        return Kq, fe2(B, moved(E, dy, dx, 0), mq, sX, Kq), d", "                        return Kq, fe2x(B, moved(E, dy, dx, 0), mq, sX, Kq), d")
r("(sa_, _), (sb_, _) = mr_s(s, w, ty, tx, i, (j, dy, dx));", "(sa_, _), (sb_, _) = (s4_of if MODE == 'FE3' else mr_s)(s, w, ty, tx, i, (j, dy, dx));")
r("Da, Db = fe2(B, Ea, ma, sa_, Ka), fe2(B, moved(E, dy, dx, 0), mb, sb_, Kb);", "Da, Db = fe2x(B, Ea, ma, sa_, Ka), fe2x(B, moved(E, dy, dx, 0), mb, sb_, Kb);")
r("            if MODE == 'FE2': return s.duo_fe2(r)", "            if MODE in ('FE2', 'FE3'): return s.duo_fe2(r)")
r("    if arm in ('XH', 'XQ'): MODE = 'FE2'; return MixB(pool('RH' if arm == 'XH' else 'RQ',", "    if arm in ('XH', 'XQ', 'XH3', 'XQ3'): MODE = 'FE3' if arm.endswith('3') else 'FE2'; return MixB(pool('RH' if arm.startswith('XH') else 'RQ',")
r("'FE', 'FE2', 'RH', 'RQ', 'XH', 'XQ') and", "'FE', 'FE2', 'RH', 'RQ', 'XH', 'XQ', 'FE3', 'XH3', 'XQ3') and")
open(f'{H}/train3arms15.py', 'w').write(s); print('train3arms15', hashlib.md5(s.encode()).hexdigest())
