"""mk_dv.py: loop_r4/bold2/dv.py = loop_r2/dv.py 8921168b + two dials, by exact replacements. Both off = the parent.
Gf  INK IN REGISTER WITH ITS PAPYRUS: each painted layer is multiplied by 1 - Gf h, cut to 0..3; h = the host's own fine structure at that px and layer (host minus its 4 px Gaussian mean, in units of its spread under the letter). Dark gaps get more ink, bright ridges less; the layer's total is kept.
Dz  THE SHEET LIES DEEPER under the ink letter: the papyrus itself is moved Dz layers deeper under the stroke (full at the core, fading with the parent's edge curve), on top of the parent's paint. A move by part of a layer blurs in depth, so the 'blank' letter gets that blur without a move. The layer that comes in at the volume's edge is made up (beyond()), never a copy of the edge layer.
No new draw is made by either: spots, outlines and strengths stay the parent's."""
import hashlib; H = 'LABS/'; md = lambda s: hashlib.md5(s.encode()).hexdigest(); s = open(f'{H}/loop_r2/dv.py').read(); assert md(s) == '8921168bdacef6e049a8caf5db7e2e22'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
r("Wd=None, Js=0)", "Wd=None, Js=0, Gf=0.0, Dz=0.0)"); r("'Wd', 'Js')", "'Wd', 'Js', 'Gf', 'Dz')"); r("D['Wd'] is None and D['Js'] == 0", "D['Wd'] is None and D['Js'] == 0 and D['Gf'] == 0 and D['Dz'] == 0")
r("or D['Js'] != 0\n", "or D['Js'] != 0 or D['Gf'] != 0\n")
r("    if D['Eb']: p['g']", "    if D['Gf']: p['gf'] = float(D['Gf'])          # loop round 4 Gf; no draw\n    if D['Eb']: p['g']")
r("        if 'h' in p:          # v3 halo", """        if 'gf' in p:          # round 4 Gf: the layer's paint follows the host's own fine structure, its total unchanged
            h = (Bf[z] - cv2.GaussianBlur(Bf[z], (0, 0), 4.0))[sup]; q = np.clip(1 - p['gf'] * h / max(h.std(), 1e-6), 0, 3); a_ = O[z][sup]; q *= a_.sum() / (a_ * q).sum() if (a_ * q).sum() else 1.; O[z][sup] = a_ * q
        if 'h' in p:          # v3 halo""")
r("def k_of(E, m, X15):", '''def beyond(B, e, n, sup):
    """the px of a layer just outside the volume, next to its edge layer e (n = the layer inside it): e's mean, e's pattern in the share that neighbouring layers have in common there, the rest from papyrus of layer e 37 / 53 px away"""
    a, b = np.asarray(B[e], np.float64), np.asarray(B[n], np.float64); far = cv2.copyMakeBorder(a, 0, 53, 0, 53, cv2.BORDER_REFLECT_101)[37:197, 53:213][sup]; a, b = a[sup], b[sup]; r_ = float(np.clip(np.corrcoef(a, b)[0, 1], 0, .99)) if a.std() and b.std() else 0.
    return a.mean() + r_ * (a - a.mean()) + (1 - r_ ** 2) ** .5 * (far - far.mean())
_V = np.linspace(0, .25, 51); _O = np.linspace(0, np.pi, 2001)
_H = np.array([[np.trapezoid(np.sqrt(1 - 2 * v * (1 - np.cos(_O))) * np.cos(k * _O), _O) / np.pi for v in _V] for k in range(5)]); _H[0] += 1 - _H[0] - 2 * _H[1:].sum(0)          # rows k = 0..4: the symmetric kernel without a move that damps every depth frequency as a move by the fraction a does (gain^2 = 1 - 2 v (1 - cos), v = a (1 - a)); sum 1
def sink(B, K, dz, X15, move):
    """Dz (0..1): change of the tile B when the papyrus under letter K lies dz * w(px) layers deeper (move True), or gets only that move's blur in depth (move False, kernel _H)"""
    w = X15.w_fe(K); sup = w > 0; Bf = np.asarray(B, np.float64)[:, sup]; O = np.zeros(B.shape, np.float64); a = dz * w[sup]; n = len(Bf); E = np.concatenate([Bf[3:0:-1], beyond(B, 0, 1, sup)[None], Bf, beyond(B, -1, -2, sup)[None], Bf[-2:-5:-1]]); at = lambda k: E[4 + k:4 + k + n]
    O[:, sup] = ((1 - a) * Bf + a * at(-1) if move else sum(np.interp(a * (1 - a), _V, _H[k]) * (at(k) + at(-k) if k else Bf) for k in range(5))) - Bf; return O
def k_of(E, m, X15):''')
r("fe3_dv(B, kb, mb, sb_, Kb, pb, X15)\n", '''fe3_dv(B, kb, mb, sb_, Kb, pb, X15)
                    if D['Dz']: Da, Db = Da + sink(B, Ka, D['Dz'], X15, True) + sink(B, Kb, D['Dz'], X15, False), Db + sink(B, Kb, D['Dz'], X15, True) + sink(B, Ka, D['Dz'], X15, False)
''')
open(f'{H}/loop_r4/bold2/dv.py', 'w').write(s); compile(s, 'dv.py', 'exec'); print('dv.py', md(s))
m = open(f'{H}/loop_r2/dv_measure.py').read(); assert md(m) == '1d6bc5b72db260f1d98eeb6cd0a70db7'; a = "HERE = f'{LB}/loop_r2'"; assert m.count(a) == 1; m = m.replace(a, "HERE = f'{LB}/loop_r4/bold2'"); open(f'{H}/loop_r4/bold2/dv_measure.py', 'w').write(m); print('dv_measure.py', md(m))
