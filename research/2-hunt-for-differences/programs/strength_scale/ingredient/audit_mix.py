"""lab ingredient artefact audit (PF0_INGREDIENT.md amendment 5; filed before it runs). Look 1's C2 failed for FINE and MIDDLE: the band swap
lowers these readers' score on BARE papyrus (+.125, +.084). This audit asks only whether that is a CODE BUG or a RESPONSE OF THE READERS to
the operation, both ways ((100) §4), and prints report-only lines on its mechanism. It gives no 0814 word and changes no filed bar.
Tag: A's test letters (A scored them; A's faint hint came from them).
STEP 1, label-free, no reader (OUT/AUDIT_PIX.json, once): over the 404 letters and their 392 same-window bare targets, for the filed band
  versions rm_<b> (letter), bt_<b> (bare twin), gt_<b> (graft twin): the share of Km pixels the uint8 edit clips; the rounding energy
  (rint(v) - v) over the change energy (v - base) inside Km; identity bandswap(x, x) == x; Km's distance to the 160 px tile edge
  (the Fourier projection is circular).
STEP 2, one reader per process (1B RP s131 or s132; RP_SEAL weights, md5-checked), mode W exactly as ingredient.py (its prepare, its cache
  in run_p1/cache, YC.score_W, ed): on each of the 392 bare targets (1A's half: the spots look 1 already scored), the versions
    target, tgtfill, bt_<b>    the filed ones. R0 REPLAY: they must equal P1__<reader>.npz (max |d| < 1e-5), else STOP, nothing saved
    paste_s<s>                 Km pasted from the same papyrus s px away (s = 1, 2, 4, 8; along +x, or -x at the window's edge)
    self<s>_<b>                bandswap(target, paste_s<s>, b): band b mixed in from the same papyrus s px away
    taper_<b>                  target + w * fband(w * (tgtfill - target), b); w = 0 on Km's rim, 1 from 5 px inside (no step at the rim)
    half_<b>                   target + .5 * fband((tgtfill - target) inside Km, b): half the dose
    fs_<p>, fe_<p>             the lead's 21:39 fit control (p = the pass-2 grafts fine, mid, coarse, bright, shuffle): ops.graft_set exactly as for
                               the letters, with the bare target in the letter's place: fs = the target's own part grafted into tgtfill (fits
                               its surroundings, no ink), fe = the same graft from ELSEWHERE: the first other same-window target after it (by
                               row, cyclic) whose tile does not overlap and whose pixels under this Km are all blank (px.allow_of: papyrus 8 px
                               from any ink label); none -> not scored. fs - fe = the fit advantage alone; the letters' gr - gt (pass 2) beside it.
  -> OUT/AUDIT__<reader>__part<k>.npz
READ (report-only, 97.5 %; places by sqrt(items), readers resampled; 4,000 draws, seed 9401): drop = target - version, per type; the
  amendment's rules b1-b5 for BUG. FIT (report-only, s131): fs - fe on bare targets; the letters' gr - gt (P2 gr_*, gt_bright, gt_shuffle;
  P1 gt_<band>) on the pass-2 letters; their difference of differences per letter and its target, also over BASE (own - ownfill, P1).
  One reader (s131: look 1 found the effect the same in all four), its windows split over two processes (--part 0 / 1, by window order
  parity); part 0 also runs step 1. READ merges the parts.
"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor'); sys.path.insert(0, HERE)
import numpy as np, cv2
import ops as O, ingstats as ST
FILED_ING, FILED_OPS, FILED_ST = '53966049ac63bb96fe60f75d3f01705f', '4d6faea94cb4c2b44ea461edc7695d5d', '13260b4184d4573d46ae88bfee9e70ec'
SHIFTS, BANDS, FIT, RUNP1 = (1, 2, 4, 8), O.BANDS, O.GRAFTS, f'{HERE}/run_p1'; CACHE = f'{RUNP1}/cache'
V_AUD = (['target', 'tgtfill'] + [f'bt_{b}' for b in BANDS] + [f'paste_s{s}' for s in SHIFTS] + [f'self{s}_{b}' for s in SHIFTS for b in BANDS]
         + [f'taper_{b}' for b in BANDS] + [f'half_{b}' for b in BANDS] + [f'fs_{p}' for p in FIT] + [f'fe_{p}' for p in FIT])
ISFIT = lambda n: n[:3] in ('fs_', 'fe_')
TAGLINE = "A's test letters (A scored them; A's faint hint came from them)"
def md5(f):
    import hashlib; return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x): sys.exit('REFUSED / STOP: ' + x)
def taper(Km): return np.clip((cv2.distanceTransform(Km.astype(np.uint8), cv2.DIST_L2, 5) - 1) / 4, 0, 1).astype(np.float32)
def shifted(V, at, s):
    x = at[1] + s if at[1] + s + 160 <= V.shape[2] else at[1] - s
    (0 <= x and x + 160 <= V.shape[2]) or stop('no room to shift a target'); return (at[0], x)
def pick_else(T, q, blank):
    """the ELSEWHERE bare spot for target q: the first other same-window target after q (by row, cyclic) whose tile does not overlap q's
    target tile and whose pixels under q's Km are all blank; None if there is none"""
    Km = O.Ctx(q.K).Km
    for it in sorted((it for it in T if it.w == q.w and it.i != q.i), key=lambda it: (it.i - q.i) % 10 ** 9):
        if max(abs(it.tgt[0] - q.tgt[0]), abs(it.tgt[1] - q.tgt[1])) < 160: continue
        b = blank[it.tgt[0]:it.tgt[0] + 160, it.tgt[1]:it.tgt[1] + 160]
        if b.shape == (160, 160) and b[Km].all(): return it
    return None
def aud_versions(I, V, it, el=None):
    """[(name, tile corner, edit)] on the bare target of item it; bt_ / tgtfill / target exactly as ingredient.versions builds them;
    fs_ / fe_ only when an elsewhere spot el is given"""
    own, don, tg = I.tile(V, it.at), I.tile(V, it.don), I.tile(V, it.tgt); c = O.Ctx(it.K, own, don, key=(it.j,)); Km = c.Km
    TF = np.where(Km, don, tg); v = {'target': None, 'tgtfill': TF}
    for i, b in enumerate(BANDS): v[f'bt_{b}'] = O.op(b, tg, TF, c, 'rm')
    for s in SHIFTS:
        TS = np.where(Km, I.tile(V, shifted(V, it.tgt, s)), tg); v[f'paste_s{s}'] = TS
        for i, b in enumerate(BANDS): v[f'self{s}_{b}'] = O.bandswap(tg, TS, i, Km)
    w = taper(Km); d = np.where(Km, TF - tg, 0).astype(np.float32)
    for i, b in enumerate(BANDS):
        v[f'taper_{b}'] = np.where(Km, tg + w * O.fband((w * d).astype(np.float32), i), tg)
        v[f'half_{b}'] = np.where(Km, tg + .5 * O.fband(d, i), tg)
    if el is not None:
        g = O.graft_set(TF, tg, I.tile(V, el.tgt), c, FIT)
        for p in FIT: v[f'fs_{p}'] = g[f'gr_{p}']; v[f'fe_{p}'] = g[f'gt_{p}']
    return [(n, it.tgt, None if v[n] is None else I.ed(c, it.tgt, v[n])) for n in V_AUD if n in v], c
def pix(I, V, it):
    """label-free checks of the filed band versions of one item"""
    own, don = I.tile(V, it.at), I.tile(V, it.don); c = O.Ctx(it.K, own, don, key=(it.j,)); Km = c.Km; OF = np.where(Km, don, own)
    ii, jj = np.nonzero(Km); r = dict(edge_px=int(min(ii.min(), jj.min(), 159 - ii.max(), 159 - jj.max())))
    def q(v, base):
        vv = v[:, Km].astype(np.float64); ch = vv - base[:, Km]; e = np.rint(vv) - vv
        return [float(((vv < -.5) | (vv > 255.5)).mean()), float((e ** 2).sum() / max((ch ** 2).sum(), 1e-9))]
    for i, b in enumerate(BANDS):
        r[f'rm_{b}'] = q(O.bandswap(own, OF, i, Km), own); r[f'id_{b}'] = bool(np.array_equal(O.bandswap(own, own, i, Km), own))
        if it.same: tg = I.tile(V, it.tgt); TF = np.where(Km, don, tg); r[f'bt_{b}'] = q(O.bandswap(tg, TF, i, Km), tg); r[f'gt_{b}'] = q(O.bandswap(OF, tg, i, Km), OF)
    return r
def setup(a):
    import ingredient as I
    md5(f'{HERE}/ingredient.py') == FILED_ING and md5(f'{HERE}/ops.py') == FILED_OPS and md5(f'{HERE}/ingstats.py') == FILED_ST or stop('ingredient / ops / ingstats are not the filed ones')
    for k, f in (('seal', I.SEAL), ('dev', I.DEV), ('pairs', I.PAIRS), ('near', I.NEAR)): md5(f) == I.FILED[k] or stop(f'{k} is not the filed one')
    Z = json.load(open(I.SEAL)); sp = json.load(open(I.SPLIT)); md5(I.SPLIT) == Z['split'] or stop('other split'); tr = set(sp['cells']['1B']['train'])
    P = I.cg5.Pack(I.PACK, 1, 'train'); H, _, _ = I.load_items(P, tr, 1); T = [it for it in H if it.same]
    (len(H), len(T)) == (404, 392) or stop(f'{len(H)} letters / {len(T)} targets, not 404 / 392')
    for w in {it.w for it in H}: P.names[w] in tr and stop('a window is in 1B training')
    return I, Z, P, H, T, tr
def run(a):
    import torch
    torch.set_num_threads(a.threads); cv2.setNumThreads(1); os.makedirs(a.out, exist_ok=True); t0 = time.time(); I, Z, P, H, T, tr = setup(a)
    fpx = f'{a.out}/AUDIT_PIX.json'
    if a.part == 0 and not os.path.exists(fpx):
        R = {}
        for w in sorted({it.w for it in H}):
            V = np.asarray(P.sv[w])
            for it in H:
                if it.w == w: R[str(it.i)] = pix(I, V, it)
        json.dump(dict(items=R, tag=TAGLINE, code=dict(audit=md5(__file__), ops=FILED_OPS), at=I.now()), open(fpx + '.tmp', 'w')); os.replace(fpx + '.tmp', fpx)
        print(f'{I.now()} step 1 (label-free) saved {fpx}, {time.time() - t0:.0f} s', flush=True)
    cg, px, a2, _ = I.A.frozen(); I.T3.stem3.add(px, a2); I.T3.stem3.full_precision(); DV = json.load(open(I.DEV)); nm = f'T3__RP__1B__{a.reader}'
    (nm in Z['weights'] and nm.split('__')[1] == 'RP' and nm not in DV['weights']) or stop(f'{nm}: not a sealed real-ink reader')
    h = Z['weights'][nm]; md5(f'{I.WTS}/{nm}.pt') == h or stop(f'{nm} is not the sealed weight')
    m = px.build_net(a2.NETS[I.T3.NET]); m.load_state_dict(torch.load(f'{I.WTS}/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
    Dsh = type('D', (), dict(V=staticmethod(lambda n: P.sv[P.names.index(n)]), P=staticmethod(lambda n: P.pap[P.names.index(n)])))
    R0 = np.load(f'{RUNP1}/P1__{nm}.npz'); X1, v1 = R0['X_h1a'], [str(v) for v in R0['ver_h1a']]; pos1 = {int(r): q for q, r in enumerate(R0['row_h1a'])}
    X = np.full((len(V_AUD), len(T)), np.nan); ELSE = np.full(len(T), -1); BLS = np.full(len(T), np.nan)
    for w in sorted({it.w for it in T})[a.part::2]:
        I.YC.yield_pc2(); tw = time.time(); st = px.norm_stats(Dsh, [P.names[w]], {})[0]; blank = px.allow_of(P.t[w], P.pap[w])
        V, S, G, sb = I.prepare(px, m, P, w, nm, CACHE, blank, st)
        for q, it in enumerate(T):
            if it.w != w: continue
            el = pick_else(T, it, blank); ELSE[q] = -1 if el is None else el.i
            BLS[q] = blank[it.tgt[0]:it.tgt[0] + 160, it.tgt[1]:it.tgt[1] + 160][O.Ctx(it.K).Km].mean()
            vl, c = aud_versions(I, V, it, el)
            for n, at, e in vl: X[V_AUD.index(n), q] = I.YC.score_W(px, m, V, st, S, G, sb, it.K, at, e)
            for n in ['target', 'tgtfill'] + [f'bt_{b}' for b in BANDS]:
                d = abs(X[V_AUD.index(n), q] - X1[v1.index(n), pos1[it.i]]); d < 1e-5 or stop(f'R0 replay: {n} of row {it.i} differs by {d:.2e} from P1: nothing saved')
        print(f'{I.now()} {nm} window {P.names[w]}: {time.time() - tw:.0f} s', flush=True); del G
    meta = dict(run=nm, part=a.part, weights=h, code=dict(audit=md5(__file__), ingredient=FILED_ING, ops=FILED_OPS), replay='R0 passed: target, tgtfill, bt_* equal P1 (max |d| < 1e-5)',
                versions=V_AUD, shifts=SHIFTS, tag=TAGLINE, threads=a.threads, seconds=round(time.time() - t0))
    fp = f'{a.out}/AUDIT__{nm}__part{a.part}.npz'; np.savez(fp[:-4] + '.tmp.npz', X=X, ver=np.array(V_AUD), row=np.array([it.i for it in T]), comp=np.array([it.comp for it in T]),
        win=np.array([P.names[it.w] for it in T]), else_row=ELSE, blank_same=BLS, meta=json.dumps(meta)); os.replace(fp[:-4] + '.tmp.npz', fp)
    print(f'{I.now()} {nm} saved {fp} md5 {md5(fp)}: {len(T)} targets x {len(V_AUD)} versions, {time.time() - t0:.0f} s | R0 replay passed', flush=True)
def read(a):
    fs = sorted(glob.glob(f'{a.out}/AUDIT__*__part?.npz')); Z0 = [np.load(f) for f in fs]; len(Z0) >= 1 or stop('no AUDIT file')
    Z = []
    for r in sorted({json.loads(str(z['meta']))['run'] for z in Z0}):
        ps = [z for z in Z0 if json.loads(str(z['meta']))['run'] == r]; len(ps) == 2 or stop(f'{r}: {len(ps)} parts, not 2')
        (ps[0]['row'] == ps[1]['row']).all() or stop('parts list other targets'); X = np.where(np.isnan(ps[0]['X']), ps[1]['X'], ps[0]['X'])
        nf = np.array([not ISFIT(str(v)) for v in ps[0]['ver']]); (~np.isnan(X[nf])).all() or stop(f'{r}: unscored versions')
        EL = np.where(ps[0]['else_row'] >= 0, ps[0]['else_row'], ps[1]['else_row'])
        Z.append(dict(X=X, ver=ps[0]['ver'], comp=ps[0]['comp'], row=ps[0]['row'], el=EL, meta=ps[0]['meta'], run=r))
    pj = json.load(open(f'{a.out}/AUDIT_PIX.json'))['items']; pr = lambda *x: print(*x, flush=True)
    pr(f'lab ingredient audit of the band operation (amendment 5), report-only beside the rules b1-b5 | {TAGLINE}')
    for f, z in zip(fs, Z0): pr(f'  {os.path.basename(f)} md5 {md5(f)} | {json.loads(str(z["meta"]))["replay"]}')
    ed = np.array([r['edge_px'] for r in pj.values()]); bad = []
    pr(f'  STEP 1 (label-free, {len(pj)} letters): Km to the tile edge min {ed.min()} px; under 8 px in {(ed < 8).mean():.1%} of letters | identity bandswap(x, x) == x: {all(r[f"id_{b}"] for r in pj.values() for b in BANDS)}')
    for t in ('rm', 'bt', 'gt'):
        for b in BANDS:
            v = np.array([r[f'{t}_{b}'] for r in pj.values() if f'{t}_{b}' in r]); cl, rd = v[:, 0], v[:, 1]
            pr(f'    {t}_{b}: clipped share of Km pixels mean {cl.mean():.4f} max {cl.max():.4f} | rounding / change energy median {np.median(rd):.4f}, over .10 in {(rd > .1).mean():.1%}')
            if b != 'coarse' and (cl.max() > .01 or (rd > .1).mean() > .10): bad.append(f'{t}_{b}')
    S = {r: {str(v): z['X'][k] for k, v in enumerate(z['ver'])} for r, z in enumerate(Z)}; B = ST.Boot(Z[0]['comp'].astype(str), len(Z))
    rg = lambda n: ST.rng_(B.level(ST.line(S, 'target', n)), .975)
    pr(f'  STEP 2 ({len(Z)} reader(s), {Z[0]["X"].shape[1]} bare targets, 97.5 %): drop = target - version')
    for n in V_AUD[1:]:
        if not ISFIT(n): pr(f'    {n}: {ST.fmt(rg(n))}')
    for b in ('fine', 'mid'):                  # the two bands whose C2 failed
        hard = ST.line(S, 'target', f'bt_{b}')
        for n in (f'taper_{b}', f'half_{b}') + tuple(f'self{s}_{b}' for s in SHIFTS):
            pr(f'    {n} drop / bt_{b} drop: {ST.fmt(ST.rng_(ST.share(B, ST.line(S, "target", n), hard), .975))}')
    fit(Z, pr)
    b5 = (ed < 8).mean() > .05; bug = bool(bad) or b5 or not all(r[f'id_{b}'] for r in pj.values() for b in BANDS)
    pr('  RULES (amendment 5): b1 R0 replay passed (else nothing was saved) | b2 identity | b3 clipping > 1 % of Km pixels in a FINE / MIDDLE type'
       ' | b4 rounding energy > 10 % of the change in over 10 % of items | b5 Km within 8 px of the tile edge in over 5 % of letters')
    pr(f'  -> {"BUG: look 1 FINE / MIDDLE lines are void until fixed and refiled (" + ", ".join(bad + (["b5"] if b5 else [])) + ")" if bug else "NOT A CODE BUG: the bare-twin drop is a response of these readers to the operation; look 1 words stand as printed"}')
def fit(Z, pr):
    """the lead's 21:39 control, report-only, reader s131: fs - fe on bare targets; the letters' gr - gt; difference of differences"""
    k = [q for q, z in enumerate(Z) if z['run'] == 'T3__RP__1B__s131']
    if not k: pr('  FIT: no s131 run'); return
    z = Z[k[0]]; ver = [str(v) for v in z['ver']]; rows = [int(r) for r in z['row']]; n = len(rows); have = z['el'] >= 0
    P1, P2 = np.load(f'{RUNP1}/P1__T3__RP__1B__s131.npz'), np.load(f'{RUNP1}/P2__T3__RP__1B__s131.npz')
    def col(R, v):
        vv = [str(x) for x in R['ver_h1a']]; v in vv or stop(f'{v} not in the score file'); pos = {int(r): j for j, r in enumerate(R['row_h1a'])}
        return np.array([R['X_h1a'][vv.index(v), pos[r]] if r in pos else np.nan for r in rows])
    S1 = {0: {v: z['X'][ver.index(v)] for v in ver}}; S1[0]['own'], S1[0]['ownfill'] = col(P1, 'own'), col(P1, 'ownfill')
    for p in FIT: S1[0][f'gr_{p}'] = col(P2, f'gr_{p}'); S1[0][f'gt_{p}'] = col(P1 if p in BANDS else P2, f'gt_{p}')
    B1 = ST.Boot(z['comp'].astype(str), 1); nl = int(np.isfinite(S1[0]['gr_fine']).sum()); nm_ = int((np.isfinite(S1[0]['gr_fine']) & have).sum())
    pr(f'  FIT (the lead 21:39 control; report-only; reader s131; 97.5 %): {int(have.sum())} of {n} bare targets have an elsewhere spot; {nl} pass-2 letters, {nm_} with both')
    for p in FIT:
        Lb, Ll = ST.line(S1, f'fs_{p}', f'fe_{p}'), ST.line(S1, f'gr_{p}', f'gt_{p}'); Ld = Ll - Lb; base = ST.line(S1, 'own', 'ownfill')
        pr(f'    {p}: bare same - elsewhere {ST.fmt(ST.rng_(B1.level(Lb), .975))} | letters gr - gt {ST.fmt(ST.rng_(B1.level(Ll), .975))}'
           f' | difference of differences {ST.fmt(ST.rng_(B1.level(Ld), .975))}, over BASE {ST.fmt(ST.rng_(ST.share(B1, Ld, base), .975))}')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--reader'); p.add_argument('--threads', type=int, default=4); p.add_argument('--part', type=int, choices=(0, 1), default=0); p.add_argument('--read', action='store_true'); a = p.parse_args()
    read(a) if a.read else run(a)
