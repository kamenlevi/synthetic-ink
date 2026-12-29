"""lab bench EDIT-FREE HALO (PF0_HALO.md; the test rules section 4). Nothing is edited. Each EDIT-FREE letter's INTACT (letter - mean NEAR, one untouched
mode-W pass) is related to filed, reader-free properties of its surroundings: for rings from the stroke edge (E 0-2, H1 2-6, H2 6-12, H3 12-20,
F 20-40 px) and bands in the plane at the surface layers round(s)-3..+3 (FINE x - G1.2 x, MID G1.2 x - G4.7 x), P(R, b) = log rms of b over the ring
at the letter minus the mean over its NEAR sites of the same. Ring px: papyrus, no other label within 4 px, < 1 % empty voxels. 10 properties.
Cell 0 (decides): RP 1B s131-s134, EDIT-FREE's saved scores EF_SCORE__* (efree.py 13cf7d7a), reused as they are. Cell 1 (beside): RP 1A s121-s124,
one new mode-W pass with efree.score's loop (wpass, rank of the smoothed map among the window's blank px, mean over K).
Words (cell 0): CONTROL INTACT lower end > 0; per property, the one-at-a-time slope (scroll intercepts, property standardised within scroll, letters
weighted 1/sqrt(letters of the place), places resampled within scroll, readers as seeds, 4000 draws), 1 - .025/10 one-sided ends:
GOES WITH BEING SEEN (+) / GOES WITH BEING MISSED (-) / NOT SHOWN. Printed: HOW FAR OUT, the joint model, each worded property with B and WIDTH
(tag MAY BE BRIGHTNESS OR WIDTH if its sign is lost), fragility, per-scroll lines (no word), cell 1, the neighbour-ink counts ((128) section 4).
Commands: dry (made-up input only) | props (no reader) | score1 (cell 1's pass; HALO_READERS) | lines.  CPU nice 17, <= 4 threads, <= 4 GB; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/efree']
import efree as E, numpy as np, cv2
cg5, YC = E.cg5, E.YC; EF = f'{LB}/efree/out'; OUT = f'{HERE}/out'; PROPS_MD5 = 'e2f4ae182b7b6586a7fab3e7e3a6d973'; EFREE_MD5 = '13cf7d7a'
R128, R128_MD5 = 'LABS/checks/work/deliver_v8/preregs/the test rules', 'd3cc14708ca85692fc975121b7f75f97'
R_HALO, R_HALO_MD5 = 'LABS/checks/work/deliver_v8/preregs/the test rules', 'bb4ba20ca6f1513fe9255623e30f6d76'   # the test rules: the bare placebo
CHECKED = f'{HERE}/CHECKED_EXT2_HALO.txt'; SEAL1A, W1A, SEAL1A_MD5 = f'{E.TE}/RP1A_SEAL.json', f'{E.TE}/rp1a_set', '7be789765eaa50cbd43da83043eee2ae'
RINGS = (('E', 0, 2), ('H1', 2, 6), ('H2', 6, 12), ('H3', 12, 20), ('F', 20, 40)); BANDS = ('FINE', 'MID'); SLO, SHI, BAND, OTHER, MARGIN, NB = 1.2, 4.7, 3, 4, 64, 4000
PN = tuple(f'{b}_{r[0]}' for b in BANDS for r in RINGS); C1 = [f'T3__RP__1A__s{s}' for s in (121, 122, 123, 124)]
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def filed():
    E.md5f(R128) == R128_MD5 and 'The halo study, next' in open(R128).read() or stop('(105) 2c: the test rulescc1470 (its section 4 names this study) is not in place')
    os.path.exists(R_HALO) and E.md5f(R_HALO) == R_HALO_MD5 or stop('the test rules bb4ba20c is not in place')
def pins():
    E.pins(); E.md5f(E.__file__).startswith(EFREE_MD5) or stop('efree.py is not 13cf7d7a'); E.md5f(f'{EF}/EF_PROPS.npz') == PROPS_MD5 or stop('other EDIT-FREE properties'); E.md5f(SEAL1A) == SEAL1A_MD5 or stop('RP1A_SEAL')
# ---------------------------------------------------------------- reader-free properties
def rings(k, p, H):
    """canvas around the outline at p (box + MARGIN, window-clipped): slices, K on it, the ring masks by distance from the stroke edge"""
    y0, x0 = max(0, p[0] - MARGIN), max(0, p[1] - MARGIN); y1, x1 = min(H, p[0] + k.shape[0] + MARGIN), min(H, p[1] + k.shape[1] + MARGIN)
    Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (y0, y1, x0, x1), Kc, {nm: (d > a) & (d <= b) if a > 0 else (d > 0) & (d <= b) for nm, a, b in RINGS}, d
def split(X):
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SLO) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SHI) for x in X]); return X - g1, g1 - g2, g2
def site_props(V, lab, pap, vz, p, k, s, own_comp=None, src_comp=None):
    """per ring and band: rms over the ring's eligible px at the surface layers; and the count of other labelled px within 20 px of the outline"""
    H = V.shape[1]; (y0, y1, x0, x1), Kc, RG, d = rings(k, p, H); X = np.asarray(V[:, y0:y1, x0:x1], np.float32); fi, mi, _ = split(X); r = int(round(s)); L = slice(max(0, r - BAND), min(17, r + BAND + 1))
    lb = np.asarray(lab[y0:y1, x0:x1]); oth = (lb > 0) & ((lb != own_comp) if own_comp is not None else True) & ~Kc
    near_oth = cv2.dilate(oth.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OTHER + 1, 2 * OTHER + 1))).astype(bool)
    cnt = oth & ((lb != src_comp) if src_comp is not None else True)       # the neighbour-ink count leaves out the source letter itself at its NEAR sites (the checker)
    ok = np.asarray(pap[y0:y1, x0:x1]).astype(bool) & ~near_oth & (vz[y0:y1, x0:x1] < .01); out = np.full((2, len(RINGS)), np.nan); npx = np.zeros(len(RINGS), int)
    for j, (nm, _, _) in enumerate(RINGS):
        m = RG[nm] & ok; npx[j] = int(m.sum())
        if npx[j] >= 20: out[0, j], out[1, j] = (float(np.sqrt((b[L][:, m] ** 2).mean())) for b in (fi, mi))
    stroke = [float(np.sqrt((b[L][:, Kc] ** 2).mean())) for b in (fi, mi)]; return out, npx, int((cnt & (d <= 20)).sum()), stroke
def props(a):
    filed(); pins(); P = cg5.Pack(E.PACK, 0, 'train'); z, K = E.load_props(type('A', (), dict(out=EF))); n = len(K); t0 = time.time()
    PR = np.full((n, 2, len(RINGS)), np.nan); PL = np.full((n, 2, len(RINGS)), np.nan); NP = np.zeros((n, 4, len(RINGS)), int); NB_ = np.full((n, 4), -1); ST = np.full((n, 2), np.nan)
    for w in sorted(set(z['w'].tolist())):
        V = P.sv[w]; lab = np.asarray(P.lab[w]); pap = P.pap[w]; vz = (np.asarray(V) == 0).mean(0)
        for q in np.flatnonzero(z['w'] == w):
            k = K[q]; s = float(z['surf'][q]); c_ = int(P.comps[int(z['j'][q]), 1]); L_, npL, nbL, stL = site_props(V, lab, pap, vz, tuple(z['own'][q]), k, s, c_); NP[q, 0] = npL; NB_[q, 0] = nbL; ST[q] = np.log(stL)
            NS = []
            for u, p in enumerate(z['near'][q]):
                if p[0] < 0: continue
                Nv, npN, nbN, _ = site_props(V, lab, pap, vz, tuple(p), k, s, None, c_); NS.append(np.log(Nv)); NP[q, 1 + u] = npN; NB_[q, 1 + u] = nbN
            PR[q] = np.log(L_) - np.nanmean(NS, 0) if NS else np.nan
            if len(NS) >= 2: PL[q] = NS[0] - np.nanmean(NS[1:], 0)          # (131): the bare placebo, NEAR 1 standing in for the letter
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/HALO_PROPS.npz'; X = PR.reshape(n, -1)
    np.savez(f + '.tmp.npz', X=X, XP=PL.reshape(n, -1), names=np.array(PN), npx=NP, nbink=NB_, stroke=ST, meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), props=PROPS_MD5, sec=time.time() - t0))); os.replace(f + '.tmp.npz', f)
    print(f'HALO properties: {n} letters; finite per property: ' + ', '.join(f'{p_} {int(np.isfinite(X[:, i]).sum())}' for i, p_ in enumerate(PN)) + f'; {time.time() - t0:.0f} s; no reader, no score', flush=True)
    print(f'neighbour ink ((128) s4): other labelled px within 20 px of the outline, letter: median {np.median(NB_[:, 0]):.0f}, share of letters with any {np.mean(NB_[:, 0] > 0):.0%}; NEAR sites: median {np.median(NB_[:, 1:][NB_[:, 1:] >= 0]):.0f}', flush=True)
    print(f'saved {f} md5 {E.md5f(f)}; peak {YC.foot()}', flush=True)
# ---------------------------------------------------------------- cell 1's untouched pass (efree.score's loop, RP 1A readers)
def score1(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_HALO.txt'); filed(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); z, K = E.load_props(type('A', (), dict(out=EF))); n = len(K)
    SP = json.load(open(E.SPLIT)); tr = set(SP['cells']['1A']['train']); any(P.names[w] in tr for w in set(z['w'].tolist())) and stop('a letter window is in 1A training')
    comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}; trp = {comp[x] for x in tr if x in comp}; set(z['place'].tolist()) & trp and stop('a letter place is in 1A training')
    Z1 = json.load(open(SEAL1A))['weights']; DV = json.load(open(E.DEV))['weights']; rd = [n_ for n_ in C1 if n_.split('__')[-1][1:] in os.environ['HALO_READERS'].split(',')]
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    for nm in rd:
        f = f'{OUT}/H1_SCORE__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        nm not in DV and E.md5f(f'{W1A}/{nm}.pt') == Z1[nm] or stop(f'{nm} is not the sealed weight'); m = px.build_net(a2.NETS[E.T3.NET]); m.load_state_dict(torch.load(f'{W1A}/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
        X = np.full((n, 4), np.nan); t = time.time()
        for w in sorted(set(z['w'].tolist())):
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del G
            for q in np.flatnonzero(z['w'] == w):
                X[q, 0] = px.rank_in(sb, E.at(mp, tuple(z['own'][q]), K[q])).mean()
                for u, p in enumerate(z['near'][q]):
                    if p[0] >= 0: X[q, 1 + u] = px.rank_in(sb, E.at(mp, tuple(p), K[q])).mean()
        os.makedirs(OUT, exist_ok=True); np.savez(f + '.tmp.npz', X=X, meta=json.dumps(dict(reader=nm, code=E.md5f(os.path.abspath(__file__)), props=PROPS_MD5, sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {n} letters, {time.time() - t:.0f} s, peak {YC.foot()} (scores not printed)', flush=True)
# ---------------------------------------------------------------- lines (one reading)
def lines(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_HALO.txt'); filed(); pins(); import proof3d as Q; z, K = E.load_props(type('A', (), dict(out=EF))); h = np.load(f'{OUT}/HALO_PROPS.npz')
    json.loads(str(h['meta']))['code'] == E.md5f(os.path.abspath(__file__)) or stop('properties of other code')
    Z0 = [np.load(f'{EF}/EF_SCORE__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]; m0 = [json.loads(str(x['meta'])) for x in Z0]
    all(m_['code'].startswith(EFREE_MD5) and m_['props'] == PROPS_MD5 for m_ in m0) or stop('EDIT-FREE scores of other code or properties')
    Z1 = [np.load(f'{OUT}/H1_SCORE__{n_}.npz') for n_ in C1]; m1 = [json.loads(str(x['meta'])) for x in Z1]
    all(m_['code'] == E.md5f(os.path.abspath(__file__)) and m_['props'] == PROPS_MD5 for m_ in m1) or stop('cell 1 scores of other code or properties')
    it = lambda Z: np.stack([x['X'][:, 0] - np.nanmean(x['X'][:, 1:], 1) for x in Z])
    pb = lambda Z: np.stack([np.where(np.isfinite(x['X'][:, 2:]).any(1), x['X'][:, 1] - np.nanmean(x['X'][:, 2:], 1), np.nan) for x in Z])     # (131): NEAR 1 - mean of the other NEAR sites
    IN0, IN1, PB0 = it(Z0), it(Z1), pb(Z0)
    place, scroll = z['place'], z['scroll']; P_ = sorted(set(place)); g_ = np.searchsorted(P_, place); S_ = sorted(set(scroll)); X = np.array(h['X'], float); XP = np.array(h['XP'], float); lv = 1 - .025 / len(PN)
    ln = lambda e: f'{e[0]:+.3f} [{e[0] - e[1]:+.3f}, {e[0] + e[1]:+.3f}] ({e[2]:.1f} effective places)'; qi = lambda B, l: (np.quantile(B, 1 - l), np.quantile(B, l))
    def est(x, sel):
        k = np.isfinite(x).all(0) & sel; n = np.zeros((len(P_), 1)); np.add.at(n, (g_[k], 0), 1); d = np.stack([np.bincount(g_[k], weights=r[k], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x])
        u = n[:, 0] > 0; return Q.est(n[u], {'1B': d[:, u][:, :, None]})            # only the places that have letters here (no padding: the EDIT-FREE skeptic's lesson)
    cnt = {p: (place == p).sum() for p in P_}; wl = np.array([1 / np.sqrt(cnt[p]) for p in place]); byp = {sc: [p for p in P_ if scroll[place == p][0] == sc] for sc in S_}
    def std(Xm, ok):
        Xs = Xm.copy()
        for sc in S_:
            q = (scroll == sc) & ok; Xs[q] = (Xm[q] - Xm[q].mean(0)) / np.maximum(Xm[q].std(0), 1e-12)
        return Xs
    def fit(Xs, rows, yv):
        Dm = np.column_stack([(scroll == sc).astype(float) for sc in S_] + [Xs]); W = np.sqrt(wl[rows]); b, *_ = np.linalg.lstsq(Dm[rows] * W[:, None], yv[rows] * W, rcond=None); return b[len(S_):]
    def boot(sets, seed=8851, nb=NB, drop=None):
        """sets: [(Xs, IN, ok), ...] fitted in the SAME draws (places within scroll, then readers as seeds) -> point fits, draws (nb, sets, coefs)"""
        rng = np.random.default_rng(seed); B = []; keep_ = (place != drop) if drop is not None else np.ones(len(place), bool); pts = [fit(Xs, np.flatnonzero(ok & keep_), IN.mean(0)) for Xs, IN, ok in sets]
        for _ in range(nb):
            ps = [p for sc in S_ for p in rng.choice([q for q in byp[sc] if q != drop], len([q for q in byp[sc] if q != drop]))]; rd = rng.integers(0, 4, 4)
            B.append([fit(Xs, np.concatenate([np.flatnonzero((place == p) & ok) for p in ps]), IN[rd].mean(0)) for Xs, IN, ok in sets])
        return pts, np.array(B)
    E0 = est(IN0, np.ones(len(place), bool)); ctrl = E0[0] - E0[1] > 0
    print(f'EDIT-FREE HALO (fileds (128) s4, (131)): frozen 1B RP s131-s134 (EDIT-FREE\'s saved untouched scores), {len(place)} fold-0 faint letters, {len(P_)} places; properties = log rms (letter ring) - mean log rms (NEAR rings), rings from the stroke edge')
    print(f'  CONTROL, INTACT all letters: {ln(E0)} -> {"PASS" if ctrl else "FAIL: NO WORD"} (EDIT-FREE read +.025 [+.006, +.044])')
    print(f'  one at a time: INTACT (mean of readers) ~ scroll + property (standardised within scroll); weights 1/sqrt(letters of the place) on every fit; places resampled within scroll, readers as seeds, {NB} draws; '
          f'{lv:.2%} at each end = two-sided {1 - 2 * (1 - lv):.1%} (Bonferroni over {len(PN)}). PLACEBO (131): NEAR 1 stands in for the letter against its other NEAR sites, same regression, weights, standardisation, draws and level; '
          f'LETTER - PLACEBO = the paired difference in the same draws')
    W = {}; slopes = {}
    for i, pn in enumerate(PN):
        okL = np.isfinite(X[:, i]) & np.isfinite(IN0).all(0); okP = np.isfinite(XP[:, i]) & np.isfinite(PB0).all(0); XsL = std(X[:, [i]], okL); XsP = std(XP[:, [i]], okP)
        (bL, bP), B = boot([(XsL, IN0, okL), (XsP, PB0, okP)]); BL, BP = B[:, 0, 0], B[:, 1, 0]; BD = BL - BP; lo, hi = qi(BL, lv); slopes[pn] = (bL[0], lo, hi)
        wd = ('GOES WITH BEING SEEN (+)' if lo > 0 else 'GOES WITH BEING MISSED (-)' if hi < 0 else 'NOT SHOWN') if ctrl else 'no word (control)'; dl, dh = qi(BD, lv)
        tag = '' if not wd.startswith('GOES') or (lo > 0 and dl > 0) or (hi < 0 and dh < 0) else ' -> NOT SHOWN BEYOND BARE PAPYRUS (a texture reaction)'; W[pn] = (wd, tag)
        print(f'    {pn:8s} LETTER {bL[0]:+.4f} [{lo:+.4f}, {hi:+.4f}] ({okL.sum()} letters) -> {wd}{tag}')
        print(f'             PLACEBO {bP[0]:+.4f} [{qi(BP, lv)[0]:+.4f}, {qi(BP, lv)[1]:+.4f}] ({okP.sum()} letters); LETTER - PLACEBO {bL[0] - bP[0]:+.4f} [{dl:+.4f}, {dh:+.4f}]')
        if wd.startswith('GOES'):
            sg = np.sign(bL[0]); hold = lambda Bs: (np.quantile(Bs, 1 - lv) > 0) if sg > 0 else (np.quantile(Bs, lv) < 0); wrong = float(np.mean(np.sign(BL) != sg))
            keep = sum(hold(boot([(XsL, IN0, okL)], seed=9000 + r_, nb=1000)[1][:, 0, 0]) for r_ in range(20)); flips = sum(not hold(boot([(XsL, IN0, okL)], seed=9100, nb=1000, drop=p)[1][:, 0, 0]) for p in P_)
            okb = okL & np.isfinite(z['X'][:, [0, 5]]).all(1); Xb = std(np.column_stack([X[:, i], z['X'][:, list(E.PROPS).index('B')], z['X'][:, list(E.PROPS).index('WIDTH')]]), okb)
            (bb,), BB = boot([(Xb, IN0, okb)], nb=1000); lost = np.sign(bb[0]) != sg
            print(f'      fragility: {wrong:.1%} of draws on the wrong side; {keep}/20 seeds keep the word (1000 draws each); {flips}/{len(P_)} single-place drops flip it; with B and WIDTH: {bb[0]:+.4f} [{np.quantile(BB[:, 0, 0], .025):+.4f}, {np.quantile(BB[:, 0, 0], .975):+.4f}]' + (' -> MAY BE BRIGHTNESS OR WIDTH' if lost else ''))
    far = [r[0] for r in RINGS if W[f'FINE_{r[0]}'][0].startswith('GOES') or W[f'MID_{r[0]}'][0].startswith('GOES')]
    print(f'  HOW FAR OUT (report-only): FINE slopes E -> F: ' + ', '.join(f'{r[0]} {slopes[f"FINE_{r[0]}"][0]:+.4f}' for r in RINGS) + f'; MID: ' + ', '.join(f'{r[0]} {slopes[f"MID_{r[0]}"][0]:+.4f}' for r in RINGS) + f'; farthest ring with a word: {far[-1] if far else "none"}'
          + f'; untagged words (only these may feed a later design): {[pn for pn in PN if W[pn][0].startswith("GOES") and not W[pn][1]] or "none"}')
    okj = np.isfinite(X).all(1) & np.isfinite(IN0).all(0); (bj,), BJ = boot([(std(X, okj), IN0, okj)], nb=1000); print('  joint model, all 10 (printed, 95 %): ' + ', '.join(f'{pn} {bj[i]:+.4f} [{np.quantile(BJ[:, 0, i], .025):+.4f}, {np.quantile(BJ[:, 0, i], .975):+.4f}]' for i, pn in enumerate(PN)) + f' ({okj.sum()} letters)')
    st = np.array(h['stroke'], float); bz = np.column_stack([st, z['X'][:, list(E.PROPS).index('B')], z['X'][:, list(E.PROPS).index('WIDTH')]])
    for j, nm_ in enumerate(('stroke FINE', 'stroke MID', 'B', 'WIDTH')):
        okz = np.isfinite(bz[:, j]) & np.isfinite(IN0).all(0); (b1,), B1 = boot([(std(bz[:, [j]], okz), IN0, okz)], nb=1000); print(f'  beside, one at a time (95 %): {nm_} {b1[0]:+.4f} [{np.quantile(B1[:, 0, 0], .025):+.4f}, {np.quantile(B1[:, 0, 0], .975):+.4f}]')
    G = [f'{EF}/EF_GRAD__T3__RP__1B__s{s}.npz' for s in (131, 132, 133, 134)]; rg = np.mean([np.load(f)['reg'][0::2] for f in G], (0, 1)); print(f'  beside: EDIT-FREE (ii) gradient energy by region, letters (stroke, edge, halo 3-20, beyond): {np.round(rg, 3).tolist()}')
    for sc in S_:
        q = scroll == sc; print(f'  per scroll, no word: {sc}: INTACT {ln(est(IN0, q))}; FINE slopes ' + ', '.join(f'{r[0]} {fit(std(X[:, [PN.index("FINE_" + r[0])]], q & np.isfinite(X[:, PN.index("FINE_" + r[0])])), np.flatnonzero(q & np.isfinite(X[:, PN.index("FINE_" + r[0])])), IN0.mean(0))[0]:+.4f}' for r in RINGS))
    E1 = est(IN1, np.ones(len(place), bool)); print(f'  cell 1 (RP 1A s121-s124), beside: INTACT {ln(E1)}; one-at-a-time slopes ' + ', '.join(f'{pn} {fit(std(X[:, [i]], np.isfinite(X[:, i])), np.flatnonzero(np.isfinite(X[:, i]) & np.isfinite(IN1).all(0)), IN1.mean(0))[0]:+.4f}' for i, pn in enumerate(PN)))
    nb = np.array(h['nbink']); print(f'  neighbour ink ((128) s4): other labelled px within 20 px of the outline (at NEAR sites the source letter itself is left out): letters median {np.median(nb[:, 0]):.0f}, share with any {np.mean(nb[:, 0] > 0):.0%}; NEAR sites median {np.median(nb[:, 1:][nb[:, 1:] >= 0]):.0f}, share with any {np.mean(nb[:, 1:][nb[:, 1:] >= 0] > 0):.0%}')
    print('  per letter (index: letter, NEAR 1, NEAR 2, NEAR 3; -1 = no site): ' + '; '.join(f'{q}: ' + ','.join(str(int(v)) for v in nb[q]) for q in range(len(nb))))
    print('  disclosed: NEAR 1\'s outer rings (H3, F) can reach the letter\'s own halo; the letter\'s labelled px are excluded from them (other-label rule), its unlabelled halo is not.')
    print('  correlation only: a property that goes with being seen may mark preservation or the windows that hold such letters; it is not shown to be used by the readers, and it says nothing about ink.')
# ---------------------------------------------------------------- dry run: made-up input only
def dry(a):
    pins(); P = cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); px = E.A.frozen()[1]; yy, xx = np.mgrid[:44, :36]; k = (np.abs(yy - 22) < 3) | (np.abs(xx - 18) < 3)
    for wn in dict.fromkeys(str(x) for x in J['w']):
        w = P.names.index(wn); ok = px.allow_of(P.t[w], P.pap[w]); sites = [(y, x) for y in range(96, 820, 24) for x in range(96, 820, 24) if ok[y - 60:y + 104, x - 60:x + 96].all()][:4]
        if len(sites) == 4: break
    V = P.sv[w]; lab = np.asarray(P.lab[w]); vz = (np.asarray(V) == 0).mean(0)
    len(sites) == 4 or stop('no 4 bare made-up sites')
    (y0, y1, x0, x1), Kc, RG, d = rings(k, sites[0], V.shape[1]); M = np.stack([RG[r[0]] for r in RINGS]); dis = int((M.sum(0) > 1).sum()); X = np.asarray(V[:, y0:y1, x0:x1], np.float32); f, m_, c = split(X); rec = float(np.abs(f + m_ + c - X).max())
    rd = [(float(d[RG[r[0]]].min()), float(d[RG[r[0]]].max())) for r in RINGS]; L_, npx, nb, st = site_props(V, lab, P.pap[w], vz, sites[0], k, 8.); NS = [np.log(site_props(V, lab, P.pap[w], vz, s_, k, 8.)[0]) for s_ in sites[1:]]
    pr = np.log(L_) - np.nanmean(NS, 0); pl = NS[0] - np.nanmean(NS[1:], 0); print(f'code {E.md5f(os.path.abspath(__file__))}'); print(f'made-up cross on bare papyrus of {wn} (1A training), 3 made-up NEAR sites: rings overlap px {dis} (must be 0); ring distance ranges {rd}; FINE + MID + COARSE = x max |err| {rec:.2e} (< 1e-3)')
    print(f'  ring px {npx.tolist()}; other-label px within 20 px {nb}; made-up properties (bare vs bare, should sit near 0): ' + ', '.join(f'{pn} {v:+.3f}' for pn, v in zip(PN, pr.ravel())) + f'; peak {YC.foot()}', flush=True)
    print('  made-up placebo (131) (NEAR 1 against NEAR 2, 3): ' + ', '.join(f'{pn} {v:+.3f}' for pn, v in zip(PN, pl.ravel())))
    lb2 = lab.copy(); ys_, xs_ = np.nonzero(k); lb2[sites[1][0] + ys_[:20] - 10, sites[1][1] + xs_[:20]] = 999; nb_all = site_props(V, lb2, P.pap[w], vz, sites[1], k, 8.)[2]; nb_src = site_props(V, lb2, P.pap[w], vz, sites[1], k, 8., None, 999)[2]
    print(f'  neighbour count with a made-up source letter (20 px planted 10 px above NEAR 1): counted {nb_all} without src_comp, {nb_src} with it left out (must be 0)')
    dis == 0 and rec < 1e-3 and nb_src == 0 and nb_all > 0 or stop('a dry-run check failed')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'props', 'score1', 'lines']); a = p.parse_args(); dict(dry=dry, props=props, score1=score1, lines=lines)[a.cmd](a)
