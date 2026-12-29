"""mk_dv.py: loop_r5/dv.py = loop_r4/dv.py 1ab376b9 + four dials, by exact replacements (each must hit the stated number of times). dv_measure.py = loop_r4's with its folder path.
St  the stock's donor letters limited to the listed window numbers (ink.I[:, 3]); strengths and outlines alike. None = the whole stock (= the parent).
Bg  px of a painted crop that the teacher's map calls bare, >= 8 px from any labelled host ink (the judge 23:44:44) and outside both groups' reach, are labelled 'blank' in both views. 0 = ignored, as in the parent.
Pg  THE PAGE {'path', 'md5' of lab script0211's gen.py, 'pitch': [lo, hi], 'size', 'min_px'}: a fresh page of whole letters at real size for every pair (no outline is ever used twice). A 160 px tile of it is laid on bare host papyrus.
    Odd letters are painted in one view, even ones in the other; the other view's strokes are 'blank'. Strength: one parent draw a letter. Depth: one E4 a letter, from its own ring in the tile. None = the parent's pasted pieces.
    'pieces': 1 = THE CONTROL: the same page code, but today's stroke pieces (parent's outlines, sizes and turns) are scattered on the tile until each group has the ink px the real page tile had there.
    'height': [lo, hi] = letter height as a share of the line pitch (absent = the generator's .45 to .65); the pen keeps its share of the height. 'pen': pen width times this number (absent = 1, the generator's own 9 to 17 % of the letter height); the gap between letters grows by the same px, so wide letters don't run into each other. 'key': 1 on side A, 2 on side B: a reader meets new pages on its other half.
    'reuse': n = THE REUSE TEST (lab keeplearn's question): the page tile is one of a fixed set of n, drawn anew for every pair; host spot, strength and paint stay fresh. The set's key holds the batch seed, so every training has its own n tiles.
Ci  THE CLEAR-INK LOOK {'path', 'md5' of clearink.py, 'tab', 'tab_md5' of the side's own value table}: the letter's change comes from that module instead of fe3's layers; edge weight, depth s, strength k and the pair rules stay the parent's. None = fe3."""
import hashlib; L = 'LABS/'; md = lambda s: hashlib.md5(s.encode()).hexdigest(); s = open(f'{L}/loop_r4/dv.py').read(); assert md(s) == '1ab376b97003ca50993a651fc750c61c'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:90]); s = s.replace(a, b)
r("Ap=None, Rp=None)", "Ap=None, Rp=None, St=None, Bg=0, Pg=None, Ci=None)"); r("'Ap', 'Rp')", "'Ap', 'Rp', 'St', 'Bg', 'Pg', 'Ci')")
r("D['Ap'] is None and D['Rp'] is None\n", "D['Ap'] is None and D['Rp'] is None and D['St'] is None and D['Bg'] == 0 and D['Pg'] is None and D['Ci'] is None\n")
r("or D['Js'] != 0 or D['Ap'] is not None\n", "or D['Js'] != 0 or D['Ap'] is not None or D['Ci'] is not None\n")
r("    return p\ndef w_dv(", "    if D['Ci'] is not None: p['ci'] = int(side_rng(rd).integers(2 ** 62))          # round 5 Ci: the letter's own seed for the clear-ink look; rd isn't advanced, so spots and outlines stay the parent's\n    return p\ndef w_dv(")
r("    gr = 1.0\n    if p['z'] > 0:", """    if 'ci' in p:          # round 5 Ci: the clear-ink look replaces the layers below; it may only act inside this letter's reach
        O = MODS['Ci'].paint(B, K, w, int(s_) + int(p['j']), k, p['ci'], **{q: MODS['Ci_args'][q] for q in ('tab', 'tab_md5')}); (O.shape == B.shape and np.isfinite(O).all() and not O[:, ~sup].any()) or (_ for _ in ()).throw(AssertionError('dv Ci: paint outside the reach')); return O
    gr = 1.0
    if p['z'] > 0:""")
r("def hostink(box):", '''def batch_seed(r):
    """the training's own batch seed: first entry of the key every pair generator is made from ([seed, 8686, batch, pair])"""
    e = r.bit_generator.seed_seq.entropy; isinstance(e, (list, tuple)) or (_ for _ in ()).throw(AssertionError('dv: pair generator without a key')); return int(e[0])
def bare_far(l, ty, tx, d=8):
    """round 5 Bg: px of the 160 tile at (ty, tx) that the window's label map calls bare (0) and that lie >= d px from any labelled ink, ink outside the tile included"""
    y0, x0 = max(ty - d, 0), max(tx - d, 0); q = np.asarray(l[y0:ty + 160 + d, x0:tx + 160 + d]); b = q == 0; HI = hostink(q)
    if HI.any(): b &= cv2.distanceTransform((~HI).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= d
    return b[ty - y0:ty - y0 + 160, tx - x0:tx - x0 + 160]
def paint_only(D, k): return not paint_on(dict(D, **{k: None}))
def page_tile(rd, gen, spec):
    """a fresh page of writing -> (160 px ink mask, letter ids on it), cut where the middle 128 px hold >= min_px of odd AND of even letters"""
    n = int(spec['size'])
    for _ in range(20):
        S = gen.scribe(rd, float(rd.uniform(*spec['pitch'])))
        if spec.get('height'): v = (S['h'] / S['pitch'] - .45) / .2; k = (spec['height'][0] + v * (spec['height'][1] - spec['height'][0])) * S['pitch'] / S['h']; S['h'] *= k; S['pen'] *= k
        f = float(spec.get('pen', 1)); S['gap'] += (f - 1) * S['pen'] / S['h']; S['pen'] *= f; M, ID, _, S = gen.page(rd, S, n); I = [cv2.integral(((ID > 0) & (ID % 2 == q)).astype(np.uint8)) for q in (1, 0)]
        c = [(i[128:, 128:] - i[:-128, 128:] - i[128:, :-128] + i[:-128, :-128])[16:n - 144 + 1, 16:n - 144 + 1] for i in I]; q = np.argwhere((c[0] >= spec['min_px']) & (c[1] >= spec['min_px']))
        if len(q): y, x = (int(v) for v in q[int(rd.integers(len(q)))]); return ID[y:y + 160, x:x + 160].copy()
    raise AssertionError('dv Pg: no page tile')
def page_pieces(rd, ID0, draw):
    """the control: pieces from draw() scattered over the tile, 12 px or more apart, until the odd and the even group each hold the px of the page tile ID0 in the middle 128 px -> ids, or None"""
    c = (slice(16, 144),) * 2; O = np.zeros_like(ID0); far = np.ones(O.shape, bool); have = [0, 0]; g = 0
    for q in (1, 0):
        want = int(((ID0 > 0) & (ID0 % 2 == q))[c].sum())
        for _ in range(60):
            if have[q] >= want: break
            K = draw(); y, x = int(rd.integers(0, 160 - K.shape[0] + 1)), int(rd.integers(0, 160 - K.shape[1] + 1)); F = np.zeros(O.shape, bool); F[y:y + K.shape[0], x:x + K.shape[1]] = K; add = int(F[c].sum())
            if add < 60 or not far[F].all() or have[q] + add > 1.5 * want + 300: continue
            g += 1; O[F] = 2 * g + q; have[q] += add; far = cv2.distanceTransform((O == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 12
        if have[q] < .5 * want: return None
    return O
def page_fit(ID, box):
    """the strokes that may be painted on this host tile -> (ids kept, px lost). A stroke px needs host label 0 and >= CLEAR px to the host's own ink; pieces under 60 px are dropped"""
    HI = hostink(box); bad = box != 0
    if HI.any(): bad |= cv2.distanceTransform((~HI).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) < CLEAR
    keep = np.where(bad, 0, ID); nc, cc, st, _ = cv2.connectedComponentsWithStats((keep > 0).astype(np.uint8), connectivity=8); small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < 60)
    if len(small): keep[np.isin(cc, small)] = 0
    return keep, (ID > 0) & (keep == 0)
def hostink(box):''')
r("    LAB = ink.lab          # the outlines", '''    if D['Ci'] is not None:
        paint_only(D, 'Ci') or (_ for _ in ()).throw(AssertionError('dv: Ci replaces every other ink dial')); load_mod('Ci', dict(D['Ci'], args={q: D['Ci'][q] for q in ('tab', 'tab_md5')})); MODS['Ci'].table(D['Ci']['tab'], D['Ci']['tab_md5'])
    if not hasattr(ink, 'by_all'): ink.by_all = list(ink.by)          # round 5 St: the stock's donors by window number
    STK = None if D['St'] is None else np.isin(np.asarray(ink.I)[:, 3], np.asarray(D['St'])); ink.by = list(ink.by_all) if STK is None else [b[STK[b]] for b in ink.by_all]; info['stock'] = [len(b) for b in ink.by]
    len(ink.by[0]) > 0 or (_ for _ in ()).throw(AssertionError('dv St: no faint donor left'))
    if D['Pg'] is not None:
        (D['P'] and D['Rp'] is None and D['Nd'] is None and X15.P_FE3 == 0) or (_ for _ in ()).throw(AssertionError('dv: Pg needs P, and neither Rp nor Nd')); load_mod('Pg', D['Pg'])
    (not D['Bg'] or D['P']) or (_ for _ in ()).throw(AssertionError('dv: Bg needs P'))
    LAB = ink.lab          # the outlines''')
r("ok = usable(np.asarray(LAB), MIN) & (~CUT if D['Ct'] else True)", "ok = usable(np.asarray(LAB), MIN) & (~CUT if D['Ct'] else True) & (True if STK is None or RP is not None else np.r_[STK, np.ones(len(LAB) - len(STK), bool)])")
r('''    def duo_dv(r):
''', '''    def duo_page(r):
        """round 5 Pg: one pair from a fresh page. Every draw but the strengths' comes from the side stream; the strengths come from the pair's own stream through ink.use, as the parent's do"""
        rd = np.random.default_rng([DSEED, 6, int(D['Pg']['key']), *(int(v) for v in side_rng(r).integers(2 ** 62, size=2))]); gen = MODS['Pg']; R_ = X15.REACH_FE2; ntry = 0
        for _ in range(60):
            ID0 = page_tile(rd if not D['Pg'].get('reuse') else np.random.default_rng([DSEED, 5, batch_seed(r), int(rd.integers(D['Pg']['reuse']))]), gen, D['Pg'])
            if D['Pg'].get('pieces'):
                def one_piece():
                    while True:
                        o = draw_shape(rd, DS, SH, Mun, cum, 0, MIN, BI[int(rd.choice(len(BS), p=BS))], OWN)
                        if o is not None: return o[1]
                ID0 = page_pieces(rd, ID0, one_piece)
                if ID0 is None: continue
            for _ in range(60):
                ntry += 1; w = spots.ws[int(rd.integers(len(spots.ws)))]; H, W = s.lab[w].shape[-2:]; ty, tx = int(rd.integers(0, H - 160 + 1)), int(rd.integers(0, W - 160 + 1)); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160])
                ID, lost = page_fit(ID0, box); G = [(ID > 0) & (ID % 2 == q) for q in (1, 0)]; c = (slice(16, 144),) * 2
                if min(int(g[c].sum()) for g in G) < 2 * MIN or lost[c].sum() > .5 * (ID0[c] > 0).sum(): continue
                nl = cv2.dilate(lost.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_ + 1,) * 2)).astype(bool) if lost.any() else lost; Ka, Kb = G; Sa, Sb = X15.supp(Ka), X15.supp(Kb); ea, eb = Ka & ~Sb & ~nl, Kb & ~Sa & ~nl
                if min(int(ea[c].sum()), int(eb[c].sum())) < 2 * MIN: continue
                B = np.asarray(s.v[w][:, ty:ty + 160, tx:tx + 160]); D2 = [np.zeros(B.shape, np.float64), np.zeros(B.shape, np.float64)]; LT = []; ok_ = True
                for g in (int(v) for v in np.unique(ID[ID > 0])):
                    K = ID == g; q, f, _, _ = ink.use(r, False, X15.CM_FE2); mq = un(ink.M, q); k = k_of(_E_of(f, mq), mq, X15) * (ink.iqr[s.w[w]] / ink.iqr[ink.w[q]]); sg = e4_of(w, ty, tx, K)
                    if sg < 0: ok_ = False; break
                    p = draw_paint(rd, D, X15); m = X15.supp(K); p.update(ci=p['ci'] + g) if 'ci' in p else None; O = fe3_dv(B, k, m, sg, K, p, X15); v = 0 if g % 2 else 1; D2[v] += O; LT.append((g, int(K.sum()), int(q), float(k), sg, p))
                if not ok_: continue
                Da, Db = D2; qq = lambda D_: np.clip(np.rint(B.astype(np.float64) + D_), 0, 255).astype(np.uint8); ua, ub = qq(Da), qq(Db); y, x, n_ = ty + 16, tx + 16, n
                l = np.full((160, 160), 255, np.uint8); l[ea] = 1; l[eb] = 0; l = l[16:16 + n_, 16:16 + n_]; V = np.array(s.v[w][:, y:y + n_, x:x + n_]); big = [max((t for t in LT if t[0] % 2 == q), key=lambda t: t[1]) for q in (1, 0)]
                if X15.LOG is not None:
                    X15.LOG.append(dict(B=B, Ea=Da, Eb=Db, En=np.zeros(B.shape), ma=Sa, mb=Sb, Ka=Ka, Kb=Kb, Sa=Sa, Sb=Sb, ea=ea, eb=eb, box=box, s=big[0][4], sb=big[1][4], NB=[], ua=ua, ub=ub, w=s.w[w], i=big[0][2], key=(big[1][2], 0, 0), tyx=(ty, tx), ID=ID, ID0=ID0, lost=lost, letters=LT, tries=ntry,
                                       dv=dict(ia=big[0][2], jb=big[1][2], tra=(1., 0., 0.), trb=(1., 0., 0.), pa=big[0][5], pb=big[1][5], ka=big[0][3], kb=big[1][3], host_moved=True, kpos=None, cls=None)))
                g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                def put(u): v = V.copy(); v[:] = u[:, 16:16 + n_, 16:16 + n_]; return g(v)
                l1, l2 = l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8)
                if D['Bg']: bg = (bare_far(s.lab[w], ty, tx) & ~Sa & ~Sb)[16:16 + n_, 16:16 + n_] & (l == 255); l1[bg] = 0; l2[bg] = 0
                return put(ua), put(ub), l1, l2, g(V), (s.w[w], int(ink.I[big[0][2]][0]))
        raise AssertionError('no page pair found')
    def duo_dv(r):
''')
r("                return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))", '''                l1, l2 = l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8)
                if D['Bg']: bg = np.zeros(s.lab[w].shape, bool); bg[ty:ty + 160, tx:tx + 160] = bare_far(s.lab[w], ty, tx) & ~Sa & ~Sb; bg = bg[y:y + n, x:x + n] & (l == 255); l1[bg] = 0; l2[bg] = 0
                return put(ua), put(ub), l1, l2, g(V), (s.w[w], int(h[0]))''')
r("    pool.duo = duo_dv; pool.dv_info = info; return info", "    pool.duo = duo_dv if D['Pg'] is None else duo_page; pool.dv_info = info; return info")
import sys; OUT = sys.argv[1] if len(sys.argv) > 1 else f'{L}/loop_r5/dv.py'
open(OUT, 'w').write(s); compile(s, 'dv.py', 'exec'); print('dv.py', md(s))
m = open(f'{L}/loop_r4/dv_measure.py').read(); a = "HERE = f'{LB}/loop_r4'"; assert m.count(a) == 1; m = m.replace(a, "HERE = f'{LB}/loop_r5'"); open(f'{L}/loop_r5/dv_measure.py', 'w').write(m); compile(m, 'dv_measure.py', 'exec'); print('dv_measure.py', md(m))
