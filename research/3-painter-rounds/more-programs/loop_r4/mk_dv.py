"""mk_dv.py: loop_r4/dv.py = loop_r2/dv.py 8921168b + two dials, by exact replacements (each must hit the stated number of times); dv_measure.py = loop_r2's 1d6bc5b7 with its folder path and the donor ids of the ladder.
Ap  the ink's depth shape: a list of [layer offset from the surface, amount] in place of OFF_FE3 / A_FE3. No draw is made.
Rp  THE LADDER {'ink': 'sham' | 'prof' | 'real', 'letters': [[window, area, y, x], ...]}: the letters are the real FAINT letters listed in the dials file (mk_donors.py: own training half, even places), outline unchanged, and both letters' places first get
    papyrus from the donor's window. For each donor letter: P1 = its own CT, P0 = the CT of a bare place of the same window under the same outline ('sham'). Each patch keeps its layers, is levelled per layer from its bare ring (11-20 px) to the host's ring and scaled by the
    windows' iqr ratio, and is blended in (weight 1 up to 5 px outside the outline, 0 at 11 px). In a view the 'blank' letter always gets its P0. The 'ink' letter gets: sham = P0 + the parent's paint; prof = P0 + paint whose mean over the outline is, layer by layer, that of P1; real = P1.
    The draws are the same for all three, so they differ only in the ink."""
import hashlib; H = 'LABS/'; md = lambda s: hashlib.md5(s.encode()).hexdigest(); s = open(f'{H}/loop_r2/dv.py').read(); assert md(s) == '8921168bdacef6e049a8caf5db7e2e22'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
r("Wd=None, Js=0)", "Wd=None, Js=0, Ap=None, Rp=None)"); r("'Wd', 'Js')", "'Wd', 'Js', 'Ap', 'Rp')"); r("D['Wd'] is None and D['Js'] == 0", "D['Wd'] is None and D['Js'] == 0 and D['Ap'] is None and D['Rp'] is None")
r("or D['Js'] != 0\n", "or D['Js'] != 0 or D['Ap'] is not None\n")
r("    if D['Dq']: u = rd.random()", "    if D['Ap'] is not None: p['off'], p['A'] = tuple(int(o) for o, _ in D['Ap']), tuple(float(v) for _, v in D['Ap'])          # loop round 4 Ap: another depth shape; no draw\n    if D['Dq']: u = rd.random()")
r("    for o, A in zip(X15.OFF_FE3, p['A']):\n        z = int(s_)", "    for o, A in zip(p.get('off', X15.OFF_FE3), p['A']):\n        z = int(s_)")
r("def hostink(box):", '''class Donors:
    """loop round 4 Rp: real faint letters of the named windows as donors: outline, own CT and a bare place of the same window"""
    def __init__(s, pool, spec, MIN):
        need = lambda c, m: c or (_ for _ in ()).throw(AssertionError('dv Rp: ' + m)); need(spec['ink'] in ('sham', 'prof', 'real'), 'ink'); s.ink, s.p = spec['ink'], pool; s.L, lab, s.W, s.Q = [], [], [], []
        s.n = dict(letters=len(spec['letters']), size=0, edge=0, empty_ct=0, ring=0, no_bare_place=0); cc = {}
        for name, area, y, x in spec['letters']:
            need(name in pool.ix, 'a donor window is not in the training pool'); w = pool.ix[name]; l = pool.lab[w]; HW = l.shape[-1]
            if w not in cc: cc = {w: cv2.connectedComponents((l == 1).astype(np.uint8), connectivity=4)[1]}
            ys, xs = np.nonzero(cc[w] == cc[w][y, x]); need(l[y, x] == 1 and abs(len(ys) - area) <= .02 * area, f'donor letter {name} {y} {x} is not the listed one'); hy, hx = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
            if len(ys) < 2 * MIN or max(hy, hx) > 160 - 2 * MARGIN: s.n['size'] += 1; continue
            if min(ys.min(), xs.min()) < MARGIN or max(ys.max(), xs.max()) >= HW - MARGIN: s.n['edge'] += 1; continue
            y0, x0 = (int(np.clip(int(v.min()) - (160 - h) // 2, 0, HW - 160)) for v, h in ((ys, hy), (xs, hx)))          # the 160 px tile with the letter as near its middle as the window allows
            K = np.zeros((160, 160), bool); K[ys - y0, xs - x0] = True; q = l[y0:y0 + 160, x0:x0 + 160]; wt, ring = s.geom(K, hostink(q) & ~K)
            if (np.asarray(pool.v[w][:, y0:y0 + 160, x0:x0 + 160]) == 0).mean(0)[wt > 0].mean() >= .01: s.n['empty_ct'] += 1; continue
            if (ring & (q == 0)).sum() < 200: s.n['ring'] += 1; continue
            q = s.places(w, K, wt > 0, ring)
            if not len(q): s.n['no_bare_place'] += 1; continue
            s.L.append((w, y0, x0)); lab.append(K); s.W.append(wt); s.Q.append(tuple(int(v) for v in q[int(np.random.default_rng([DSEED, w, y0, x0]).integers(len(q)))]))          # one fixed bare place a donor: its bare patch comes back as often as its ink patch
        need(len(lab) > 0, 'no donor letter'); s.lab = np.stack(lab).astype(np.uint8); s.n['kept'] = len(lab); s.n['windows'] = len({q[0] for q in s.L})
    @staticmethod
    def geom(K, other=None):
        """-> blending weight (1 up to 5 px outside K, 0 at 11 px; 0 on and next to other ink, rising to 1 over 5 px, but always 1 on K), ring 11-20 px"""
        d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64); w = np.clip((MARGIN - d) / (MARGIN - 5), 0, 1)
        if other is not None and other.any(): w = np.where(K, 1., w * np.clip((cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64) - 1) / 5, 0, 1))
        return w, (d >= MARGIN) & (d <= 20)
    def places(s, w, K, sup, ring):
        """the top-left corners in window w (every 8 px; all of them if that finds none) at which the whole patch lies on label 0 with no empty CT and its ring holds >= 200 px of label 0"""
        b = ((np.asarray(s.p.lab[w]) != 0) | (np.asarray(s.p.v[w]) == 0).any(0)).astype(np.float32); a = cv2.matchTemplate(b, sup.astype(np.float32), cv2.TM_CCORR) < .5; g = cv2.matchTemplate(1 - b, ring.astype(np.float32), cv2.TM_CCORR) >= 199.5; q = a & g; h = np.argwhere(q[::8, ::8]) * 8; return h if len(h) else np.argwhere(q)
    def patch(s, w, y0, x0, ring, host, hring, f):
        """the 160 px tile at (y0, x0) of window w, levelled per layer to the host's ring; f = iqr(host) / iqr(donor)"""
        V = np.asarray(s.p.v[w][:, y0:y0 + 160, x0:x0 + 160], np.float64); r_ = ring & (np.asarray(s.p.lab[w][y0:y0 + 160, x0:x0 + 160]) == 0); return host[:, hring].mean(1)[:, None, None] + (V - V[:, r_].mean(1)[:, None, None]) * f
    def pair(s, B, box, w, its, KK, st):
        """-> per letter (P1, P0, weight) on the host tile B, or None if a letter's ring there holds < 200 bare px (then the pair is drawn again: no label without ink)"""
        Bf = np.asarray(B, np.float64); out = []; bad = False
        for it, K in zip(its, KK):
            dw, y0, x0 = s.L[it]; K0 = s.lab[it] == 1; wt, ring = s.W[it], s.geom(K0)[1]; y1, x1 = s.Q[it]
            (a, b), (c, d) = ((int(np.flatnonzero(K.any(1))[0]), int(np.flatnonzero(K.any(0))[0])), (int(np.flatnonzero(K0.any(1))[0]), int(np.flatnonzero(K0.any(0))[0]))); rh = s.geom(K)[1] & (box == 0)
            if rh.sum() < 200: bad = True; continue
            f = float(st[w][1]) / float(st[dw][1]); dy, dx = a - c, b - d; mv = lambda v: moved_(v, dy, dx); out.append((mv(s.patch(dw, y0, x0, ring, Bf, rh, f)), mv(s.patch(dw, y1, x1, ring, Bf, rh, f)), mv(wt)))
        return None if bad else out
def moved_(a, dy, dx):
    """the tile moved by (dy, dx); the uncovered rim is 0 and never used (the weight is 0 there: every patch lies >= 11 px inside both tiles)"""
    o = np.zeros_like(a); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
def paste(B, Pa, Pb, wa, wb):
    """B with patch Pa blended in by wa and Pb by wb (where both reach a px, their weights are scaled to a sum of 1)"""
    Bf = np.asarray(B, np.float64); n = np.maximum(wa + wb, 1); return Bf + (wa / n) * (Pa - Bf) + (wb / n) * (Pb - Bf)
def prof_paint(B2, R, K, X15):
    """r4prof: the parent's edge and texture share, but each layer's amount set so that the view's mean over K is that of the real patch R"""
    w = X15.w_fe(K); sup = w > 0; O = np.zeros(B2.shape, np.float64); m = float(X15.M_FE2); k = K[sup]
    for z in range(len(B2)):
        a = float(R[z][K].mean() - B2[z][K].mean()); mw = float((w[sup] * B2[z][sup]).sum() / w[sup].sum()); t = w[sup] * ((1 - m) + m * B2[z][sup] / max(mw, 1e-6)); O[z][sup] = a * t / t[k].mean()
    return O
def hostink(box):''')
r("    LAB = ink.lab          # the outlines", "    RP = Donors(s, D['Rp'], MIN) if D['Rp'] is not None else None; DS = D if RP is None else dict(D, SS=0.0, SR=0.0, SW=0.0)          # round 4 Rp: a real letter keeps its outline\n    LAB = ink.lab          # the outlines")
r("    if D['SP']:\n        isinstance", "    if RP is not None:\n        (D['SP'] and D['P'] and D['Ap'] is None and not D['Wa'] and not D['Nb'] and not D['Ct'] and D['Nd'] is None and D['Wd'] is None and D['DT'] == 0 and X15.P_FE3 == 0) or (_ for _ in ()).throw(AssertionError('dv: Rp needs SP and P, and none of Ap / Wa / Nb / Ct / Nd / Wd / DT')); LAB = SH = RP.lab; OWN = None; ids_ = np.arange(len(LAB)); info['Rp'] = dict(RP.n, ink=RP.ink)\n    if D['SP']:\n        isinstance")
r("    Mun = lambda it: un(ink.M, it) if it < n0 else un(Mx, it - n0)", "    Mun = (lambda it: un(ink.M, it) if it < n0 else un(Mx, it - n0)) if RP is None else (lambda it: X15.supp(RP.lab[it] == 1))")
r("draw_shape(rd, D, SH, Mun,", "draw_shape(rd, DS, SH, Mun,", 2)
r("                    Da, Db = fe3_dv(B, ka, ma, sa_, Ka, pa, X15), fe3_dv(B, kb, mb, sb_, Kb, pb, X15)\n", '''                    if RP is None: Da, Db = fe3_dv(B, ka, ma, sa_, Ka, pa, X15), fe3_dv(B, kb, mb, sb_, Kb, pb, X15)
                    if RP is not None:          # round 4, the ladder; Da / Db stay the change against the true host tile B
                        g_ = RP.pair(B, box, w, (ia, jb), (Ka, Kb), s.st)
                        if g_ is None or sa_ < 0 or sb_ < 0: continue
                        (A1, A0, wa), (B1, B0, wb) = g_; Bf = B.astype(np.float64); B2 = paste(B, A0, B0, wa, wb)
                        if RP.ink == 'real': Da, Db = paste(B, A1, B0, wa, wb) - Bf, paste(B, A0, B1, wa, wb) - Bf
                        elif RP.ink == 'prof': Da, Db = (B2 - Bf + prof_paint(B2, R, K_, X15) for R, K_ in ((paste(B, A1, B0, wa, wb), Ka), (paste(B, A0, B1, wa, wb), Kb)))
                        else: Da, Db = B2 - Bf + fe3_dv(B2, ka, ma, sa_, Ka, pa, X15), B2 - Bf + fe3_dv(B2, kb, mb, sb_, Kb, pb, X15)
''')
r("                Dn[:, Ka | Kb] = 0\n", "                Dn[:, Ka | Kb] = 0          # (P_FE3 = 0: no neighbours)\n")
r("kpos=kpos, cls=", "kpos=kpos, **({} if RP is None else dict(donor=(RP.L[ia], RP.L[jb]))), cls=")
open(f'{H}/loop_r4/dv.py', 'w').write(s); compile(s, 'dv.py', 'exec'); print('dv.py', md(s))
m = open(f'{H}/loop_r2/dv_measure.py').read(); assert md(m) == '1d6bc5b72db260f1d98eeb6cd0a70db7'
for a, b in (("HERE = f'{LB}/loop_r2'", "HERE = f'{LB}/loop_r4'"), ("ids of the added letters\n", "ids of the added letters\n        if s.Don.get('Rp'): s.comp = dv.NEWID + np.arange(100000)          # round 4 ladder: each donor letter is its own component\n")): assert m.count(a) == 1, a; m = m.replace(a, b)
open(f'{H}/loop_r4/dv_measure.py', 'w').write(m); compile(m, 'dv_measure.py', 'exec'); print('dv_measure.py', md(m))
