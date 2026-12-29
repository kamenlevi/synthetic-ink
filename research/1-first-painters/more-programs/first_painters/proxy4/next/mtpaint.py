"""MT's ONE shared paint function (the test rulesf26 sec. 2; DRAFT until the coupling RESULT reads DETECTED and the judge rules). MR plus a texture term from the host's OWN papyrus.
Imports numpy and cv2 only. Pure: no globals are read or written. lab hug / lab surface import this file unchanged, md5 asserted.

delta(X, m, s, k, b_amt, b_dep, core=None) -> (D, skipped, info)
  X      (17, h, w) host canvas, any real dtype, used as float64; every band is taken from this UNEDITED canvas
  m      (h, w) bool, the mask painted (training: MX's paint mask; gates: the outline K, as MR / MR2)
  s      int, the rounded surface layer (train3arms4.mr_s's EDIT-FREE rule); s < 0 -> nothing painted
  k      float, the dose: MR's letter strength (train3arms4.mr: MX's letter-mean summed change / KREF_R); gates: c = 1 or 2
  b_amt, b_dep  the coupling test's DETECTED coefficients (a NOT DETECTED term is passed as 0, never assumed), sign as measured, md5-pinned by the caller
  core   (h, w) bool, where the coupling slope is defined; default = px of m at Euclidean distance > 4 px from its edge (the coupling test's CORE rule)
  1. MR, unchanged: at z = s + o, o = -3..+8 (R_W, RW.npz ad299587, as train3arms4.P_R / OFF_R), inside m:  D[z] = k R_W(o) mean_m X[z]   (train3arms4.mr with BETA_R = 0)
  2. the papyrus term, ONLY at the coupling test's deciding layers o = 2..6, inside m:
       q = MIDDLE(X[s - 1]): the host's OWN MIDDLE band one layer above the surface, from the unedited canvas (so the dose stays linear in k, (152) / (153)). The coupling test
           measures q on the painted canvas, where MR's flat s-1 rise adds a ring at m's edge; the self-test prints the bridge error this leaves
       D[s + o] += k c_o q / kappa,   c_o = b_amt T_amt(o) + b_dep T_dep(o),   T_amt = R_W(s+2..s+6), T_dep = -R_W' centred differences (PF0_COUPLING 8c6dab58 sec. 2)
       kappa = the coupling test's own slope (centred: sum (q - qbar)(y - ybar) / sum (q - qbar)^2 over the core) of y = MIDDLE(q m) on q: the slope that MIDDLE of the masked term itself has on q over the core, so that the coupling slope b_o of the painted
               site rises by k c_o over MR alone (MR alone is the coupling test's FLAT1), up to MR's s-1 ring and rint (printed by test_mtpaint.py), whatever the site's spectrum and the mask's edge. kappa is printed in info; |kappa| < .05 -> the term is skipped (info).
  The dose is linear in k for both parts. The papyrus term has mean ~0 over m (a band-passed field); its share of the brightness is printed in info (gate (c) reads MR's part).
  Rendering (the caller's): clip(rint(X + D), 0, 255). skipped = the offsets whose layer lies outside the volume ((150)); s - 1 outside the volume -> no papyrus term."""
import numpy as np, cv2
R_W = (0.018293874164623025, 0.020549799831306226, 0.009577660218926809, 0.047882025446150056, 0.12830908459749923, 0.144043863441351, 0.07693629958818526, 0.01663336502052304,
       -0.012174643478778946, -0.024108503100826684, -0.03391058037971584, -0.009040509908558425); OFF = -3      # = train3arms4.P_R / OFF_R (asserted by the self-test)
O_TEX = (2, 3, 4, 5, 6); _rw = lambda o: R_W[o - OFF]
T_AMT = tuple(_rw(o) for o in O_TEX); T_DEP = tuple(-(_rw(o + 1) - _rw(o - 1)) / 2 for o in O_TEX)      # built from R_W (the checker 14:50 (1)): R_W(s+o) and -R_W' centred differences, PF0_COUPLING 8c6dab58 sec. 2
assert np.allclose(T_AMT, (.1440, .0769, .0166, -.0122, -.0241), atol=1e-4) and np.allclose(T_DEP, (.0257, .0637, .0446, .0204, .0108), atol=1e-4)      # = the values printed (4 decimals) in PF0_COUPLING
def middle(x): g1 = cv2.GaussianBlur(x, (0, 0), 1.2); return g1 - cv2.GaussianBlur(x, (0, 0), 3.31)
def delta(X, m, s, k, b_amt, b_dep, core=None):
    D = np.zeros(np.shape(X), np.float64); m = np.asarray(m, bool); sk = []; info = dict(kappa=None, tex='off')
    if s < 0 or not m.any(): return D, sk, info
    for d, p in enumerate(R_W):
        z = int(s) + OFF + d
        if not 0 <= z < 17: sk.append(OFF + d); continue
        x = np.asarray(X[z], np.float64); D[z][m] = k * p * x[m].mean()
    if (b_amt == 0 and b_dep == 0) or not 0 <= s - 1 < 17: info['tex'] = 'no term' if (b_amt == 0 and b_dep == 0) else 's-1 outside the volume'; return D, sk, info
    c = np.asarray(core, bool) if core is not None else (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > 4)      # the checker (2): the coupling CORE rule, Euclidean distance > 4 px (callers may pass the coupling CORE itself)
    if c.sum() < 30: c = m
    q = middle(np.asarray(X[s - 1], np.float64)); qm = q * m; qc = q[c] - q[c].mean(); yc = middle(qm)[c]; yc = yc - yc.mean(); kap = float((qc * yc).sum() / max((qc ** 2).sum(), 1e-12)); info['kappa'] = kap
    if abs(kap) < .05: info['tex'] = 'kappa too small, skipped'; return D, sk, info
    bright = []
    for o, ta, td in zip(O_TEX, T_AMT, T_DEP):
        z = int(s) + o
        if not 0 <= z < 17: continue
        add = k * (b_amt * ta + b_dep * td) / kap * qm; bright.append(abs(add[m].mean()) / max(abs(D[z][m].mean()), 1e-9)); D[z] += add
    info['tex'] = 'on'; info['tex_mean_over_rise'] = float(max(bright)) if bright else None
    return D, sk, info
