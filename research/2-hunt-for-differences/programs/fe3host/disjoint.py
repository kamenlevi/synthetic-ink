"""lab p4method disjoint.py: the test rulesdd823 section 2. The REAL DEPTH ROWS (methodB.py bcf84ffc 'targets VC', basics.real 9ab417d2) rebuilt with the surface picked on sites DISJOINT from the divisor, beside the filed recipe.
Filed recipe: surface = efree.surface(mean profile of NEAR 1-3); row = log mean(own) - log mean(NEAR 1) per layer over K, at offsets o from round(surface). NEAR 1 is in the pick. methodB.py is imported, unchanged.
Sites per letter, all from methodB.letters() as filed: own (the letter), N1 N2 N3 (NEAR, 8-64 px), D (one bare site 64-160 px away; never used by any depth row so far, so it is the HELD-OUT BARE SITE).
COMMON SET S = the filed letters (l4 finite) with >= 2 NEAR sites and a D, whose disjoint surface also has its layers s+1..s+4 inside the volume (the filed l4 rule, applied to both picks; amendment 1). Passes (pinned basics.real(), only z['surf'] and the site list change):
  A  filed, all filed letters: must equal the filed JSON (reproduction);   F  filed pick {N1,N2,N3}, divisor N1, placebo slot = D;   J  DISJOINT pick {N2,N3} (or {N2} if only 2), divisor N1, placebo slot = D.
From the per-site layer profiles (checked equal to F's and J's depth rows): fixed layer 8 (no pick), N3 / N1 with N1 in / out of the pick, own / D on the filed pick, cross-fit over the three NEAR divisors.
TR2 (i) (0139 + 0814, fold 0, no H1: tr2.no_h1 asserted): same three passes; its row is what 0211's depth dial is estimated from (check0211 C4). Beside, no word.
0211: cleared px only (measure0211.load_0211, CLEARED_0211 cbbc411d): no usable letter exists there, so the 'own' site is a moved P4A outline on cleared bare px: both recipes should read 0. Beside, no word. No position is written or printed.
"""
import os, sys, json, time
os.environ['FE3HOST_THREADS'] = '3'
HERE = 'LABS/fe3host'; LB = 'LABS/'; sys.path.insert(0, HERE)
import methodB as MB
import numpy as np, cv2
BS, T2, E = MB.BS, MB.T2, MB.E; cv2.setNumThreads(3); OUT = f'{HERE}/out/disjoint'; stop, md5f = MB.stop, BS.md5f
FILED = {'P4A': (f'{HERE}/out/T_P4_VC_P4A.json', '9dc74c58b5737a9f1761fca1f20881a4'), 'P4B': (f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'cd2ef46231bf393febfba976e37e91d3')}
MBMD5 = 'bcf84ffc2c3a05ca441e41df45c4304d'; OFFS = list(map(int, BS.OFFS)); BAR, BAR_OLD = .014, .020; SEED0211 = 300
def ser(x): return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else str(v))))
def dump(f, o): json.dump(o, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); print(f'{f} {md5f(f)}', flush=True)
# ---------------------------------------------------------------- profiles and surfaces
def profiles(V, z, K):
    """(n, 5, 17) mean CT over K per layer at own, N1, N2, N3, D (nan if the site is missing): float32 means as efree.site_feats, float64 means as basics.lm"""
    n = len(K); P32 = np.full((n, 5, 17), np.nan, np.float64); P64 = P32.copy()
    for q in range(n):
        k = K[q]; X = V.sv[int(z['w'][q])]
        for i, p in enumerate([z['own'][q], *z['near'][q], z['D'][q]]):
            if p[0] < 0: continue
            v = np.asarray(X[:, p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]])[:, k]; P32[q, i] = np.asarray(v, np.float32).mean(1); P64[q, i] = np.asarray(v, np.float64).mean(1)
    return P32, P64
def pick(P32, sites):
    """efree.surface of the mean profile over the given site slots (those present)"""
    out = np.full(len(P32), np.nan)
    for q in range(len(P32)):
        s = [i for i in sites if np.isfinite(P32[q, i, 0])]
        if s: out[q] = float(E.surface(np.mean([np.asarray(P32[q, i], np.float32) for i in s], 0)))
    return out
def inside(s):
    """the filed l4 rule on the surface itself: layers round(s)+1 .. +4 all in the volume. The filed letters obey it for the filed pick; the disjoint pick must obey it too (amendment 1)"""
    r_ = np.rint(np.where(np.isfinite(s), s, 99)); return (r_ + 1 >= 0) & (r_ + 4 <= 16)
def ratio(P64, a, b, surf):
    """log mean site a - log mean site b at round(surf) + OFFS (n, 12)"""
    L = np.log(np.maximum(P64, 1e-6)); out = np.full((len(P64), len(OFFS)), np.nan)
    for q in range(len(P64)):
        if not np.isfinite(surf[q]): continue
        for j, o in enumerate(OFFS):
            zz = int(round(float(surf[q]))) + o
            if 0 <= zz < 17: out[q, j] = L[q, a, zz] - L[q, b, zz]
    return out
def basics_pass(Vpack, z, K, l4, surf, near2, sel, tag):
    """pinned basics.real() with this pick and these two sites (divisor, placebo slot); returns its per-letter list in the order of idx"""
    zz = {k: np.asarray(z[k]) for k in ('w', 'own', 'place', 'scroll')}; zz['surf'] = np.asarray(surf, float); nr = np.full((len(K), 3, 2), -1, int); nr[:, :near2.shape[1]] = near2; zz['near'] = nr
    d = f'{OUT}/view_{tag}'; os.makedirs(d, exist_ok=True); np.savez(f'{d}/TR2_i.npz', l4=np.where(sel, l4, np.nan)); keep = (T2.load_letters, T2.OUT, T2.cg5.Pack, T2.no_h1)
    try:
        T2.load_letters = lambda which, md5=None: (zz, K); T2.OUT = d
        if Vpack is not None: T2.cg5.Pack = lambda *a, **k: Vpack; T2.no_h1 = lambda names: (len(set(names)), 0)          # Paris4 view; for TR2 the real Pack and the real no_h1 stay
        L, drop = BS.real()
    finally: T2.load_letters, T2.OUT, T2.cg5.Pack, T2.no_h1 = keep
    w = np.asarray(z['w']); idx = [int(q) for ww in sorted(set(w[sel].tolist())) for q in np.flatnonzero(sel & (w == ww))]; not drop and len(L) == len(idx) or stop(f'{tag}: basics.real dropped letters {drop}'); return ser(L), idx
def table_cached(tag, px, V, wins):
    """methodB.table() once per half, kept on disk (keyed by methodB's md5 and the window list), so a rerun does not repeat the 3 min selection"""
    f = f'{OUT}/TABLE_{tag}.npz'; key = json.dumps([MBMD5, wins])
    if os.path.exists(f):
        q = np.load(f, allow_pickle=True); str(q['key']) == key or stop(f'{f}: other methodB or windows'); K = [np.unpackbits(np.asarray(p, np.uint8))[:int(np.prod(sh))].reshape(sh).astype(bool) for p, sh in zip(q['Kp'], q['Ks'])]; return {k[2:]: q[k] for k in q.files if k.startswith('z_')}, K, json.loads(str(q['C']))
    z, K, C, _ = MB.table(px, V); Kp = np.empty(len(K), object); Kp[:] = [np.packbits(k) for k in K]; np.savez(f + '.tmp.npz', key=key, C=json.dumps(C), Kp=Kp, Ks=np.array([k.shape for k in K]), **{'z_' + k: v for k, v in z.items()}); os.replace(f + '.tmp.npz', f); return z, K, C
def prep_common(tag, V, Vpack, z, K, l4, filed):
    P32, P64 = profiles(V, z, K); fin = np.isfinite(l4); s_f = pick(P32, (1, 2, 3)); ds = np.abs(s_f - np.asarray(z['surf'], float))[fin].max(); same = bool((np.rint(s_f) == np.rint(np.asarray(z['surf'], float)))[fin].all())
    print(f'{tag}: letters {len(K)}, l4 finite {fin.sum()}; surface rebuilt from profiles: max |diff| {ds:.2e}, same layer {same}', flush=True); same or stop('surface not reproduced')
    surf = np.asarray(z['surf'], float); near = np.asarray(z['near']); D = np.asarray(z['D']); s_d = pick(P32, (2, 3)); two = (near[:, 1, 0] >= 0) & (D[:, 0] >= 0); S = fin & two & inside(s_d); dn = np.stack([near[:, 0], D], 1)
    if filed is not None:
        LA, ia = basics_pass(Vpack, z, K, l4, surf, near[:, :3], fin, f'{tag}_A'); eq = LA == filed; print(f'{tag}: pass A (filed recipe, all {len(LA)} letters) equals the filed basics list exactly: {eq}', flush=True); eq or stop('filed rows not reproduced')
    LF, i1 = basics_pass(Vpack, z, K, l4, surf, dn, S, f'{tag}_F'); LJ, i2 = basics_pass(Vpack, z, K, l4, s_d, dn, S, f'{tag}_J'); i1 == i2 or stop('order')
    a = lambda L, k: np.array([[np.nan if v is None else v for v in o[k]] for o in L], float); e = 0.
    for L, sf in ((LF, surf), (LJ, s_d)):
        for k, (x, y) in (('depth', (0, 1)), ('pl_depth', (4, 1))): e = max(e, float(np.nanmax(np.abs(a(L, k) - ratio(P64, x, y, sf)[i1])))); np.array_equal(np.isnan(a(L, k)), np.isnan(ratio(P64, x, y, sf)[i1])) or stop('nan pattern')
    print(f'{tag}: common set S = {len(i1)} letters, {len({o["place"] for o in LF})} places ({int((near[i1][:, 2, 0] >= 0).sum())} with 3 NEAR); profile algebra vs basics.real depth rows: max |diff| {e:.1e}', flush=True); e < 1e-9 or stop('algebra differs')
    dist = np.full((len(K), 5), np.nan)          # for lab diverse: edge distance (px) of N1, N2, N3, D from the letter's outline
    for q, k in enumerate(K):
        c = np.pad(k, 170); dk = cv2.distanceTransform((~c).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        for i, p in enumerate([*near[q], D[q]], 1):
            if p[0] >= 0: a_, b_ = (170 + int(p[i_]) - int(z['own'][q][i_]) for i_ in (0, 1)); dist[q, i] = dk[a_:a_ + k.shape[0], b_:b_ + k.shape[1]][k].min()
    np.savez(f'{OUT}/PREP_{tag}.npz', P32=P32, P64=P64, surf=surf, fin=fin, S=S, place=np.asarray(z['place']).astype(str), s_disjoint=s_d, w=np.asarray(z['w']), own=np.asarray(z['own']), dist=dist, area=np.array([k.sum() for k in K]), idx=np.array(i1))
    for nm, L in (('F', LF), ('J', LJ)): dump(f'{OUT}/T_{tag}_{nm}.json', dict(code=md5f(os.path.abspath(__file__)), methodB=MBMD5, half=tag, recipe='filed pick N1-N3, divisor N1, pl_* = D' if nm == 'F' else 'DISJOINT pick N2,N3, divisor N1, pl_* = D', basics=L))
def prep(tag):
    os.makedirs(OUT, exist_ok=True); md5f(MB.__file__) == MBMD5 or stop('methodB.py changed'); MB.pins(True); t0 = time.time()
    if tag in FILED:
        f, m = FILED[tag]; md5f(f) == m or stop(f'{f} md5'); J = json.load(open(f)); px = E.A.frozen()[1]; W = MB.windows(tag); [w['win'] for w in W] == J['windows'] or stop('window list'); V = MB.View(W, 'VC'); z, K, C = table_cached(tag, px, V, [w['win'] for w in W]); C == J['selection'] or stop('selection differs')
        print(f'{tag}: selection equals filed: {C}; {time.time() - t0:.0f} s', flush=True); prep_common(tag, V, V, z, K, z['l4'], J['basics'])
    elif tag == 'TR2':
        z, K = T2.load_letters('i', T2.LET_MD5['i']); l4 = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True)['l4']; V = T2.cg5.Pack(E.PACK, 0, 'train'); print('TR2 (i): no_h1', T2.no_h1([V.names[int(w)] for w in set(z['w'].tolist())]), flush=True)
        B = f'{LB}/basics/out/BASICS.json'; md5f(B) == '340d2d715d2ad6365c7a966cea972f45' or stop('BASICS.json md5'); prep_common('TR2', V, None, {k: z[k] for k in z.files}, K, l4, json.load(open(B))['real'])
    elif tag == '0211': prep0211()
    print(f'prep {tag} done {time.time() - t0:.0f} s', flush=True)
def prep0211():
    """bare 'letters' on 0211: P4A outlines (area <= 1000 px) at random cleared positions; methodB.letters() then finds NEAR / D as filed inside the cleared px only"""
    sys.path.insert(0, f'{LB}/check0211'); import measure0211 as M0
    q_ = np.load(f'{OUT}/TABLE_P4A.npz', allow_pickle=True); Ks = [np.unpackbits(np.asarray(p, np.uint8))[:int(np.prod(s))].reshape(s).astype(bool) for p, s in zip(q_['Kp'], q_['Ks'])]; Ks = [k for k in Ks if k.sum() <= 1000]; rng = np.random.default_rng(SEED0211)
    Vw = type('V', (), {})(); Vw.names, Vw.sv, Vw.pap, Vw.t, Vw.lab, Vw.blank, Vw.comp, C = [], [], [], [], [], [], {}, []; el8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    for wid, place, X, M in M0.load_0211():
        X = np.nan_to_num(X, nan=0.); np.array_equal(X, np.rint(X)) and X.max() <= 255 or stop('0211 render is not uint8-valued'); lab = np.zeros(M.shape, np.uint16); busy = np.zeros(M.shape, bool); ok = M & (X > 0).all(0); c = 0; ok = ok & ~cv2.dilate((~M).astype(np.uint8), el8).astype(bool)
        for _ in range(3000):
            k = Ks[rng.integers(len(Ks))]; y, x = rng.integers(8, M.shape[0] - k.shape[0] - 8), rng.integers(8, M.shape[1] - k.shape[1] - 8); s = (slice(y, y + k.shape[0]), slice(x, x + k.shape[1]))
            if not ok[s][k].all() or busy[s][k].any(): continue
            c += 1; lab[s][k] = c; b = np.zeros(M.shape, np.uint8); b[s][k] = 1; busy |= cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (129, 129))).astype(bool)          # own sites >= 64 px apart
            C.append((len(Vw.names), c))
            if c >= 12: break
        Vw.names.append(wid); Vw.sv.append(X.astype(np.uint8)); Vw.pap.append(M); Vw.t.append(np.zeros(M.shape, np.uint8)); Vw.lab.append(lab); Vw.blank.append(~M); Vw.comp[wid] = place
    Vw.comps = np.array(C, int).reshape(-1, 2); px = E.A.frozen()[1]; L, cnt = MB.letters(px, Vw); print(f'0211: windows {len(Vw.names)}, places {len(set(Vw.comp.values()))}, bare outlines placed {len(C)}; methodB.letters: {cnt}', flush=True)
    if not L: print('0211: no usable bare set'); return
    z = dict(w=np.array([l['w'] for l in L]), own=np.array([l['own'] for l in L]), near=np.array([(l['near'] + [(-1, -1)] * 3)[:3] for l in L]), D=np.array([l['D'] if l['D'] is not None else (-1, -1) for l in L])); K = [l['k'] for l in L]
    P32, P64 = profiles(Vw, z, K); near, D = z['near'], z['D']; S2 = near[:, 1, 0] >= 0; s_f = pick(P32, (1, 2, 3)); S = S2 & (D[:, 0] >= 0) & inside(s_f) & inside(pick(P32, (2, 3))); pl = np.array([l['place'] for l in L]).astype(str); u = {p: f'P{i}' for i, p in enumerate(sorted(set(pl)))}
    print(f'0211: >= 2 NEAR {S2.sum()} ({len(set(pl[S2]))} places); >= 2 NEAR and D {S.sum()} ({len(set(pl[S]))} places)', flush=True)
    np.savez(f'{OUT}/PREP_0211.npz', P32=P32 / np.nanmean(P32), P64=P64 / np.nanmean(P64), surf=s_f, fin=S2, S=S, place=np.array([u[p] for p in pl]), area=np.array([k.sum() for k in K]), idx=np.flatnonzero(S))          # levels normalised: no 0211 grey is kept
# ---------------------------------------------------------------- the reading
def read():
    sys.path[:0] = [f'{LB}/difftable']; import difftable as DT; from scipy.stats import t as tdist
    def est(v, place):
        """difftable's estimator (sqrt(n)-weighted place means, 4000 place draws, seed 59; t form (199)) with a 95 % interval; + plain letter mean"""
        v = np.asarray(v, float); ok = np.isfinite(v); v, place = v[ok], np.asarray(place)[ok]; G = len(set(place))
        if ok.sum() < 20 or G < 4: return dict(v=float(v.mean()) if len(v) else np.nan, lo=np.nan, hi=np.nan, n=int(len(v)), G=G, mean=float(v.mean()) if len(v) else np.nan)
        p, d, G = DT.est_draws(v, place); se = float(np.std(d, ddof=1)); h = float(tdist.ppf(.975, G - 1)) * se * np.sqrt(G / (G - 1)); return dict(v=p, lo=p - h, hi=p + h, n=int(len(v)), G=G, mean=float(v.mean()))
    SH = (-1, 0, 1, 2, 3, 4); J1, J2 = OFFS.index(1), OFFS.index(2); R = dict(code=md5f(os.path.abspath(__file__)), methodB=MBMD5, bar=BAR, sets={}); f3 = lambda e: f'{e["v"]:+.3f} [{e["lo"]:+.3f}, {e["hi"]:+.3f}]'
    for tag in ('P4A', 'P4B', 'TR2', '0211'):
        f = f'{OUT}/PREP_{tag}.npz'
        if not os.path.exists(f): print(f'{tag}: no prep file'); continue
        Z = np.load(f); P32, P64, S, fin, pl, sf = Z['P32'], Z['P64'], Z['S'], Z['fin'], Z['place'], Z['surf']; n3 = np.isfinite(P32[:, 3, 0]); c = {}; sJ = pick(P32, (2, 3)); s8 = np.full(len(sf), 8.); T = S & n3
        c['1 FILED      ink / N1, pick N1-3, all filed letters'] = (ratio(P64, 0, 1, sf), fin); c['2 FILED      ink / N1, pick N1-3, set S'] = (ratio(P64, 0, 1, sf), S); c['3 DISJOINT   ink / N1, pick N2,N3, set S'] = (ratio(P64, 0, 1, sJ), S)
        c['4 FILED      placebo N2 / N1, pick N1-3 (both in the pick)'] = (ratio(P64, 2, 1, sf), S); c['5 CONTROL    HELD-OUT BARE D / N1, FILED pick N1-3'] = (ratio(P64, 4, 1, sf), S); c['6 CONTROL    HELD-OUT BARE D / N1, DISJOINT pick N2,N3'] = (ratio(P64, 4, 1, sJ), S)
        c['7 no pick    bare D / N1, fixed layer 8'] = (ratio(P64, 4, 1, s8), S); c['8 no pick    ink / N1, fixed layer 8'] = (ratio(P64, 0, 1, s8), S)
        c['b1 beside    bare N3 / N1, pick N1,N2 (N1 in)'] = (ratio(P64, 3, 1, pick(P32, (1, 2))), T); c['b2 beside    bare N3 / N1, pick N2 (N1 out)'] = (ratio(P64, 3, 1, pick(P32, (2,))), T); c['b3 beside    ink / D, pick N1-3 (filed frame, D out of the pick)'] = (ratio(P64, 0, 4, sf), S)
        c['b4 beside    ink / Ni, pick the other two, mean of i = 1-3'] = (np.mean([ratio(P64, 0, i, pick(P32, tuple(j for j in (1, 2, 3) if j != i))) for i in (1, 2, 3)], 0), T)
        c['b5 beside    bare D / Ni, pick the other two, mean of i = 1-3'] = (np.mean([ratio(P64, 4, i, pick(P32, tuple(j for j in (1, 2, 3) if j != i))) for i in (1, 2, 3)], 0), T)
        U = np.isfinite(P32[:, 2, 0]) & np.isfinite(P32[:, 4, 0]) & inside(sJ)          # beside: every selected letter with 2 NEAR + D and a usable DISJOINT surface, NOT conditioned on the filed pick (which N1 helped choose)
        c['b6 beside    bare D / N1, disjoint pick, not conditioned on the filed pick'] = (ratio(P64, 4, 1, sJ), U); c['b7 beside    ink / N1, disjoint pick, not conditioned on the filed pick'] = (ratio(P64, 0, 1, sJ), U)
        c['d  paired    line 5 - line 6 (what the pick adds to a bare site)'] = (c['5 CONTROL    HELD-OUT BARE D / N1, FILED pick N1-3'][0] - c['6 CONTROL    HELD-OUT BARE D / N1, DISJOINT pick N2,N3'][0], S)
        c['e  paired    PLACE_C - line 3 (what the real row loses)'] = (c['2 FILED      ink / N1, pick N1-3, set S'][0] - c['3 DISJOINT   ink / N1, pick N2,N3, set S'][0], S)
        print(f'\n===== {tag}: S = {S.sum()} {"letters" if tag != "0211" else "BARE outlines (ink = a bare site here)"}, {len(set(pl[S]))} places; 95 % t intervals, places clustered; o = ' + ', '.join(f'{o:+d}' for o in SH)); r = {}
        for nm, (M, sel) in c.items(): r[nm] = {str(o): est(M[sel, OFFS.index(o)], pl[sel]) for o in SH}; print(f'{nm:68s} ' + '  '.join(f3(r[nm][str(o)]) for o in SH) + f'  n {r[nm]["1"]["n"]}')
        g = lambda k: next(v for n, v in r.items() if n.startswith(k)); inc = lambda e: e['lo'] <= 0 <= e['hi']
        if tag != '0211':          # per s tercile of the filed surface, beside
            q = np.nanpercentile(sf[S], [33.33, 66.67])
            for nm, m in (('shallow s < 6', sf < 6), ('middle tercile', (sf >= q[0]) & (sf < q[1])), ('deep tercile', sf >= q[1])):
                for k in ('2 ', '3 ', '5 ', '6 '): M, sel = next(v for n, v in c.items() if n.startswith(k)); print(f'  beside, {nm:15s} line {k}: ' + '  '.join(f3(est(M[sel & m, OFFS.index(o)], pl[sel & m])) for o in SH) + f'  n {(sel & m).sum()}')
            LF, LJ = (json.load(open(f'{OUT}/T_{tag}_{x}.json'))['basics'] for x in 'FJ'); pp = [o['place'] for o in LF]; num = lambda x: np.nan if x is None else float(x)
            for nm, fn in [('core dose', lambda o, p: num(o[p + 'dose'])), ('grey s+1 CORE', lambda o, p: num(o['grey_core_mean']) if p == '' else np.nan)] + [(f'edge {BS.BN[j]}', lambda o, p, j=j: num(o[p + 'edge'][j])) for j in range(9)]:
                x = [est([fn(o, p) for o in L], pp) for p in ('', 'pl_') for L in (LF, LJ)]; r['row ' + nm] = x; print(f'  other rows, {nm:14s} ink: filed {f3(x[0])}, disjoint {f3(x[1])} | held-out bare D: filed {f3(x[2])}, disjoint {f3(x[3])}')
        w = None
        if tag in FILED:
            a5, a6, a7, ad = g('5 '), g('6 '), g('7 '), g('d '); ex = all(inc(a7[o]) for o in '12'); sm = all(abs(a6[o]['v']) <= BAR for o in '12'); i6 = all(inc(a6[o]) for o in '12')
            cw = lambda sm_: 'SITES DIFFER AT A FIXED LAYER: NO WORD' if not ex else 'PASS' if sm_ and i6 else 'SMALL RESIDUAL' if sm_ else 'FAIL'; ctl = cw(sm); ctl_old = cw(all(abs(a6[o]['v']) <= BAR_OLD for o in '12')); bias = bool(a5['1']['lo'] > 0 and ad['1']['lo'] > 0); w = dict(control=ctl, control_bar020_beside=ctl_old, bias_confirmed=bias); [print(f'SUMMARY {tag} {k}: ' + '  '.join(f3(g(k)[str(o)]) for o in SH) + f'  n {g(k)["1"]["n"]}') for k in ('5 ', '6 ', 'b6 ', 'b7 ', '3 ', '2 ')]; print(f'READING {tag}: held-out bare control under the DISJOINT recipe: {ctl} (bar {BAR}, deciding; at the first bar {BAR_OLD}: {ctl_old}); bias under the FILED recipe: {"CONFIRMED" if bias else "NOT CONFIRMED"}')
        R['sets'][tag] = dict(n=int(S.sum()), places=len(set(pl[S])), rows=r, word=w)
    W_ = [R['sets'][h]['word'] for h in ('P4A', 'P4B') if h in R['sets']]; b = sum(x['bias_confirmed'] for x in W_); ov = 'CONFIRMED' if b == 2 else 'ONE HALF ONLY (the judge rules)' if b == 1 else 'NOT CONFIRMED'; R['overall'] = ov
    print(f'\nOVERALL ((300a) 2): bias {ov}; disjoint control: ' + ', '.join(x['control'] for x in W_)); dump(f'{OUT}/DISJOINT_READ.json', ser(R))
def dry():
    """made-up sheets, no file read: 1500 'letters' x 5 sites, one common sheet profile + independent smooth site noise, NO ink. The filed pick must read > 0 for a held-out site over N1, the disjoint pick ~0; then ink +.06 at true layers s+1, s+2."""
    from scipy import ndimage as ndi
    SHEET, NOISE = 25., 16.          # noisy sheets, so that site noise sways the pick (a first dry with a clean sheet, 60 / 8, showed no bias under either recipe: the bias needs a noisy pick)
    rng = np.random.default_rng(0); n = 1500; zz = np.arange(17); s0 = rng.uniform(5, 11, n); base = 90 + SHEET / (1 + np.exp((zz[None] - s0[:, None]) / 1.2)); P = base[:, None] + NOISE * ndi.gaussian_filter1d(rng.normal(size=(n, 5, 17)), 1., axis=2) + 4 * rng.normal(size=(n, 5, 1))
    m = lambda M: ' '.join(f'{v:+.3f}' for v in np.nanmean(M, 0)[2:8]); sf, sj = pick(P, (1, 2, 3)), pick(P, (2, 3)); a, b = ratio(P, 4, 1, sf), ratio(P, 4, 1, sj); se = lambda M: np.nanstd(M[:, OFFS.index(1)]) / np.sqrt(n)
    print(f'dry, o -1..+4: bare D / N1 filed pick {m(a)} (se {se(a):.3f})\n               bare D / N1 disjoint   {m(b)} (se {se(b):.3f})'); Q = P.copy()
    for q in range(n): r = int(round(s0[q])); Q[q, 0, r + 1:r + 3] *= np.exp(.06)
    print(f'     ink +.06 at true s+1, s+2: filed {m(ratio(Q, 0, 1, sf))}\n                                disjoint {m(ratio(Q, 0, 1, sj))}'); j = OFFS.index(1); ok = np.nanmean(a[:, j]) > 4 * se(a) and abs(np.nanmean(b[:, j])) < 3 * se(b); print('dry', 'PASS' if ok else 'FAIL')
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15'); a = sys.argv[1:]
    dry() if a == ['dry'] else read() if a == ['read'] else prep(a[1]) if len(a) == 2 and a[0] == 'prep' else sys.exit(__doc__)
