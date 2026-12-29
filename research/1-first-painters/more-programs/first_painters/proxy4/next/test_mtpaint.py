"""Self-test of mtpaint.py on MADE-UP canvases only (no CT, no letter, no reader): (1) MR bridge: with b_amt = b_dep = 0 MT equals mr2paint.delta at unit gains with R_W (= train3arms4.mr's
formula, BETA_R 0) exactly, and R_W / OFF equal train3arms4.P_R / OFF_R; (2) linear in k; (3) zero outside m and off the painted layers; (4) THE COUPLING BRIDGE: the coupling slope
b_o = cov_core(MIDDLE(X[s+o]), q) / var_core(q), q from the painted canvas, of MT minus MR alone (FLAT1) equals k c_o (float, before rint; bar .005, since q is the unedited host's) at o = 2..6, and after clip / rint printed."""
import sys, os, hashlib, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mtpaint as MT, mr2paint as M2
def canvas(rng, h=120, w=120):
    f = lambda s: cv2.GaussianBlur(rng.standard_normal((h, w)), (0, 0), s); X = np.stack([100 + 12 * f(2.) / f(2.).std() + 6 * rng.standard_normal((h, w)) for _ in range(17)])
    return np.clip(X, 0, 255)
def slope(X, s, o, c):
    q = MT.middle(np.asarray(X[s - 1], np.float64))[c]; y = MT.middle(np.asarray(X[s + o], np.float64))[c]; q = q - q.mean(); return float((q * (y - y.mean())).sum() / (q * q).sum())
rng = np.random.default_rng(5); out = []; ok = True
try:
    import train3arms4 as T4; same = tuple(T4.P_R) == MT.R_W and T4.OFF_R == MT.OFF; out.append(f'R_W / OFF equal train3arms4.P_R / OFF_R: {same}'); ok &= same
except Exception as e: out.append(f'train3arms4 import: {e!r}'); ok = False
worst_mr, worst_lin, worst_out, worst_br, worst_rint = 0, 0, 0, 0, 0
for t in range(20):
    X = canvas(rng); m = np.zeros((120, 120), bool); y0, x0 = rng.integers(20, 50, 2); m[y0:y0 + 40, x0:x0 + 30] = True; s = int(rng.integers(2, 9)); k = float(rng.uniform(.5, 2))
    D0, _, _ = MT.delta(X, m, s, k, 0., 0.); Dm, _ = M2.delta(X, m, s, k, MT.R_W, MT.OFF, [1.] * 12, [1.] * 12); worst_mr = max(worst_mr, np.abs(D0 - Dm).max())
    ba, bd = rng.normal(0, .5, 2); D1, _, inf = MT.delta(X, m, s, k, ba, bd); D2, _, _ = MT.delta(X, m, s, 2 * k, ba, bd); worst_lin = max(worst_lin, np.abs(D2 - 2 * D1).max())
    worst_out = max(worst_out, np.abs(D1[:, ~m]).max())
    c = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > 4
    for o, ta, td in zip(MT.O_TEX, MT.T_AMT, MT.T_DEP):
        if s + o > 16: continue
        want = k * (ba * ta + bd * td); Dr, _, _ = MT.delta(X, m, s, k, 0., 0.); got = slope(X + D1, s, o, c) - slope(X + Dr, s, o, c); worst_br = max(worst_br, abs(got - want))      # over MR alone (= FLAT1)
        gr = slope(np.clip(np.rint(X + D1), 0, 255), s, o, c) - slope(np.clip(np.rint(X + Dr), 0, 255), s, o, c); worst_rint = max(worst_rint, abs(gr - want))
out += [f'(1) MR bridge, max |MT(b=0) - mr2paint(unit gains, R_W)|: {worst_mr:.2e}', f'(2) max |D(2k) - 2 D(k)|: {worst_lin:.2e}', f'(3) max |D| outside m: {worst_out:.2e}',
        f'(4) coupling bridge, max |slope rise - k c_o| (float): {worst_br:.2e}; after clip / rint: {worst_rint:.4f}']
ok &= worst_mr < 1e-9 and worst_lin < 1e-9 and worst_out == 0 and worst_br < .005      # (4): q is the UNEDITED host's (linear dose); MR's s-1 ring leaves a small error, bar .005 in slope (T_AMT's smallest |entry| is .0122)
out.append(f'mtpaint {hashlib.md5(open(MT.__file__, "rb").read()).hexdigest()}  ALL {"PASS" if ok else "FAIL"}'); print('\n'.join(out))
