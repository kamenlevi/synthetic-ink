"""lab bench, the test rules §4 GATE (a): MR on (iii)'s hosts, readers and statistics (PF0_MR_GATE_A.md). Reuses plant3.py b37b145a (the checker CHECKED) unchanged for hosts,
plane weight, rendering, scoring, the manipulation operator and the statistics.
  MR c   = X + c R_W[o] m_z w at every layer z = round(s) + o (o in R_W_OFFS) inside the volume (0..16); m_z = the host's mean CT over K at layer z; w = TPLANT's LETTER w
           (plant3's one plane weight). An additive, smooth-in-depth rise equal to real faint ink's measured profile (rw.py, RW.npz ad299587). c in (1, 2).
  ADD_1  = (iii)'s box (plant3's ADD_1, R_Z at s+1..s+4), re-scored: must equal (iii)'s saved scores (bridge) and stands beside for box versus smooth.
  BUMP_1, BARE as (iii) (bridge to TPLANT's saved scores).
Hosts: (iii)'s 172 eligible (round(s)+4 <= 16); BARE and BUMP_1 on all 200. R_W layers outside the volume are not painted (counted, printed).
Commands: dry (made-up input) | items (reader-free: the manipulation check, clipping) | run (MR_READERS) | recheck (s131 alone, every version) | lines (the one reading).
CPU: nice 17, <= 4 threads; no launch-time taskpolicy -b; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/plant3']
import plant3 as P3
T, TR, E, np, cv2, YC, cg5, FI = P3.T, P3.TR, P3.E, P3.np, P3.cv2, P3.YC, P3.cg5, P3.FI; EF = P3.EF; OUT = f'{HERE}/out'
P3_MD5, P3_ITEMS_MD5 = 'b37b145aed2700414062ea18409e4679', '9c65c2b5cfa5ef2e5f9ecf95128baef2'
R147, R147_MD5 = f'{P3.PRE}/FILED_MR_EXT.md', '40c07411a25241266155063c8a9dd137'
RW_NPZ, RW_MD5 = f'{OUT}/RW.npz', 'ad299587fc9505a282c3ba544493933d'
R150, R150_MD5 = f'{P3.PRE}/FILED_MR_HOSTS_EXT.md', '710886e5274c9f08b83bd08dfccff323'          # (150): (A) (iii)'s 172 hosts decide, MR at every R_W layer inside the volume
R_W_OFFS = np.array([-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
R_W = np.array([0.0183, 0.0205, 0.0096, 0.0479, 0.1283, 0.1440, 0.0769, 0.0166, -0.0122, -0.0241, -0.0339, -0.0090])      # rw.py on TR2 (i)'s 449 letters (logs/rw.log); PINNED
VER = ('BARE', 'BUMP_1', 'ADD_1', 'MR_1', 'MR_2'); ARMS = VER[2:]; CELLS, ALL8 = P3.CELLS, P3.ALL8; CHECKED = f'{HERE}/CHECKED_EXT2_MR.txt'; CLIPMAX, INTACT, POINT_BAR = .01, .025, .006
NDEC = 1; LV = 1 - .025 / 7          # (iii)'s statistics: its 99.29 % level is kept for the one gate line
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    P3.pins(); E.md5f(P3.__file__) == P3_MD5 or stop('plant3.py is not b37b145a'); E.md5f(f'{LB}/plant3/out/P3_ITEMS.npz') == P3_ITEMS_MD5 or stop('P3_ITEMS is not 9c65c2b5')
    E.md5f(R147) == R147_MD5 or stop('the test rules is not 40c07411'); E.md5f(RW_NPZ) == RW_MD5 or stop('RW.npz is not ad299587'); E.md5f(R150) == R150_MD5 or stop('the test rules is not 710886e5')
    z = np.load(RW_NPZ); (np.array_equal(z['offs'], R_W_OFFS) and np.array_equal(np.round(z['rw'], 4), R_W)) or stop('R_W differs from RW.npz')
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_MR.txt does not name this code {me}'); return me
def mr_delta(Xc, Kc, w, s, c):
    D = np.zeros_like(Xc); r = int(round(s)); n_out = 0
    for o, v in zip(R_W_OFFS, R_W):
        z = r + int(o)
        if 0 <= z < 17: D[z] = c * v * float(Xc[z][Kc].mean(dtype=np.float64)) * w
        else: n_out += 1
    return D.astype(np.float32), n_out
def versions_mr(V, h, k):
    """-> ev (BARE, BUMP_1, ADD_1 from plant3.versions3 unchanged; MR_1, MR_2), clip (name -> (at 0, at 255, edited)), info, R_W layers outside the volume"""
    ev3, clip3, info = P3.versions3(V, h, k); out = {v: ev3[v] for v in ('BARE', 'BUMP_1', 'ADD_1')}; clip = {'ADD_1': clip3.get('ADD_1')}; nout = 0
    if not P3.eligible(h['s']):
        out['MR_1'] = out['MR_2'] = 'NA'; return out, clip, info, nout
    H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32); sel = w > 0
    for c in (1, 2):
        D, nout = mr_delta(Xc, Kc, w, h['s'], c); ii, jj, val, c0, c255, ne = P3.render(Xc, D, sel); out[f'MR_{c}'] = (y0 + ii, x0 + jj, val); clip[f'MR_{c}'] = (c0, c255, ne)
    return out, clip, info, nout
def manip_mr(V, h, k, ev):
    """TRATIO's CORE at every R_W layer inside the volume: mean rise per layer (arm / BARE - 1; nan outside) and the h ratio over those layers"""
    H = V.shape[1]; (y0, y1, x0, x1), RG, cut = TR.regions(k, h['at'], H); C = RG['CORE']
    if cut or C.sum() < TR.MINPX: return None
    X0 = np.asarray(V[:, y0:y1, x0:x1], np.float32); r = int(round(h['s'])); zs = [r + int(o) for o in R_W_OFFS]; inn = [0 <= z < 17 for z in zs]; f0 = T.fine(X0); o = {}
    for a in ('MR_1', 'MR_2'):
        wy, wx, val = ev[a]; X = X0.copy(); m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); X[:, wy[m] - y0, wx[m] - x0] = val[:, m]; f = T.fine(X)
        rise = np.array([X[z][C].mean() / X0[z][C].mean() - 1 if ok else np.nan for z, ok in zip(zs, inn)]); zi = [z for z, ok in zip(zs, inn) if ok]
        o[a] = (rise, float(np.exp(.5 * np.log(np.mean([(f[z][C] ** 2).mean() for z in zi]) / np.mean([(f0[z][C] ** 2).mean() for z in zi])))))
    return o
def tol(c): return np.maximum(.1 * c * np.abs(R_W), .01 * c)        # (147) gate (c)'s form, per layer: within 10 %, or within .01 absolute (x c) where that is larger
def items(a):
    pins(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); T.assert_split(P, sorted(set(int(x) for x in zt['hw']))); t0 = time.time()
    el = np.array([P3.eligible(h['s']) for h in H_]); MN, CL, NO = [], [], []
    for i, h in enumerate(H_):
        if not el[i]: MN.append(None); CL.append({}); NO.append(0); continue
        V = P.sv[h['hw']]; k = K[h['q']]; ev, clip, _, nout = versions_mr(V, h, k); MN.append(manip_mr(V, h, k, ev)); CL.append(clip); NO.append(nout)
    ok = [i for i in range(len(H_)) if MN[i] is not None]; NO = np.array(NO)
    print(f'MR items (reader-free): {len(H_)} TPLANT hosts; eligible {int(el.sum())}; usable core {len(ok)}; R_W layers outside the volume per eligible host: ' + json.dumps({int(v): int(((NO == v) & el).sum()) for v in sorted(set(NO[el].tolist()))}) + f' (0 = the whole profile painted); {time.time() - t0:.0f} s', flush=True)
    print(f'MANIPULATION CHECK (TRATIO\'s CORE; per R_W layer, mean over hosts where the layer is inside; tolerance per layer max(10 % of c R_W, .01 c)):'); fail = []
    for c in (1, 2):
        a = f'MR_{c}'; R = np.array([MN[i][a][0] for i in ok]); mr_ = np.nanmean(R, 0); nn = np.isfinite(R).sum(0); hh = np.exp(np.mean([np.log(MN[i][a][1]) for i in ok])); miss = np.abs(mr_ - c * R_W); bad = miss > tol(c)
        print(f'  {a}: ' + ', '.join(f's{o:+d} {m_:+.4f} (want {c * v:+.4f}, n {n_})' for o, m_, v, n_ in zip(R_W_OFFS, mr_, R_W, nn)) + f'; h ratio {hh:.4f}; ' + ('PASS' if not bad.any() else f'MISS at {R_W_OFFS[bad].tolist()}'))
        bad.any() and fail.append(a)
    print('CLIPPING (eligible hosts; edited voxels clipping at 0 / 255; hosts over 1 %):')
    for a_ in ARMS:
        c0 = sum(CL[i][a_][0] for i in range(len(H_)) if el[i]); c2 = sum(CL[i][a_][1] for i in range(len(H_)) if el[i]); ne = sum(CL[i][a_][2] for i in range(len(H_)) if el[i])
        print(f'  {a_}: at 0 {c0}, at 255 {c2}, of {ne} edited ({(c0 + c2) / max(ne, 1):.4%}); hosts over 1 %: {sum(1 for i in range(len(H_)) if el[i] and CL[i][a_][0] + CL[i][a_][1] > CLIPMAX * max(CL[i][a_][2], 1))}')
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/MR_ITEMS.npz'
    np.savez(f + '.tmp.npz', elig=el, nout=NO, clip=json.dumps([{a_: list(v) for a_, v in c.items()} for c in CL]), manip=json.dumps([None if m is None else {a_: [[None if not np.isfinite(x) else float(x) for x in v[0]], v[1]] for a_, v in m.items()} for m in MN]),
             meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), rw=R_W.tolist(), fail=fail)))
    os.replace(f + '.tmp.npz', f); print(f'saved {f} md5 {E.md5f(f)}; peak {YC.foot()}', flush=True)
    if fail: stop(f'MANIPULATION CHECK FAILED: {fail}')
    print('MANIPULATION CHECK PASSED.', flush=True)
def load_mr():
    z = np.load(f'{OUT}/MR_ITEMS.npz'); m = json.loads(str(z['meta'])); m['code'] == E.md5f(os.path.abspath(__file__)) or stop('MR_ITEMS of other code'); m['fail'] and stop('manipulation check failed'); return z
def score_reader(px, torch, P, m, nm, zt, H_, K):
    D_ = type('D', (), dict(V=staticmethod(lambda n_: P.sv[P.names.index(n_)]), P=staticmethod(lambda n_: P.pap[P.names.index(n_)]))); X = np.full((len(VER), len(H_)), np.nan)
    for w in sorted(set(int(x) for x in zt['hw'])):
        st = px.norm_stats(D_, [P.names[w]], {})[0]; c = np.load(T.cache_file(nm, w)); np.allclose(c['st'], st) or stop('cache of another normalisation')
        S = [(torch.from_numpy(c['mu'][k_]), torch.from_numpy(c['var'][k_])) for k_ in (0, 1)]; V = np.asarray(P.sv[w]); G = FI.stem_map(m, FI.prep(V, st), S); sb = c['sb']
        for i in [i for i, h in enumerate(H_) if h['hw'] == w]:
            h = H_[i]; k = K[h['q']]; ev, _, info, _ = versions_mr(V, h, k); at = T.tile_at(h, k, V.shape[1])
            for v, nv in enumerate(VER):
                if isinstance(ev[nv], str): continue
                X[v, i] = T.score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions'])[0]
        del G
    return X
def bridges(nm, X):
    """largest |difference|: BARE / BUMP_1 against TPLANT's saved scores; BARE / BUMP_1 / ADD_1 against (iii)'s saved scores"""
    tp = np.load(f'{LB}/tplant/out/TP__{nm}.npz')['X']; p3 = np.load(f'{LB}/plant3/out/P3__{nm}.npz')['X']
    a = max(np.nanmax(np.abs(X[VER.index(v)] - tp[T.VER.index(v), 0])) for v in ('BARE', 'BUMP_1')); b = max(np.nanmax(np.abs(X[VER.index(v)] - p3[P3.VER.index(v)])) for v in ('BARE', 'BUMP_1', 'ADD_1'))
    same = np.array_equal(np.isfinite(X[VER.index('ADD_1')]), np.isfinite(p3[P3.VER.index('ADD_1')])); return float(a), float(b) if same else float('inf')
def run(a):
    me = checked(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); load_mr(); _, K = E.load_props(type('A', (), dict(out=EF)))
    rd = [n for n in ALL8 if n.split('__')[-1][1:] in os.environ['MR_READERS'].split(',')]; nms, load = T.readers(px, a2, torch, rd); T.assert_split(P, sorted(set(int(x) for x in zt['hw'])))
    for nm in nms:
        f = f'{OUT}/MR__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        mdl = load(nm); t = time.time(); X = score_reader(px, torch, P, mdl, nm, zt, H_, K); b = bridges(nm, X)
        np.savez(f + '.tmp.npz', X=X, meta=json.dumps(dict(reader=nm, code=me, items=E.md5f(f'{OUT}/MR_ITEMS.npz'), bridge_tp=b[0], bridge_p3=b[1], sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {time.time() - t:.0f} s, peak {YC.foot()}; bridges: TPLANT {b[0]:.2e}, (iii) {b[1]:.2e} (scores not printed)', flush=True)
def recheck(a):
    checked(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); nms, load = T.readers(px, a2, torch, [CELLS[0][0]])
    f = f'{OUT}/MR__{CELLS[0][0]}.npz'; sv = np.load(f)['X']; X = score_reader(px, torch, P, load(nms[0]), nms[0], zt, H_, K); d = np.abs(X - sv); fin = np.array_equal(np.isfinite(X), np.isfinite(sv)); n = int((d[np.isfinite(d)] > 0).sum())
    txt = f'RECHECK {CELLS[0][0]} alone, all {len(VER)} versions: largest difference {np.nanmax(d):.3g}; {n} of {int(np.isfinite(d).sum())} scores differ; same scores present: {fin} -> {"EXACT" if n == 0 and fin else "STOP"}'
    print(txt, flush=True); open(f'{OUT}/RECHECK.txt', 'w').write(txt + f'\nsaved scores md5 {E.md5f(f)}\n')
def lines(a):
    me = checked(); pins(); import proof3d as Q; zt, H_ = T.load_items(); zm = load_mr(); os.path.exists(f'{OUT}/LINES_READ') and stop('read once already')
    rc = open(f'{OUT}/RECHECK.txt').read() if os.path.exists(f'{OUT}/RECHECK.txt') else ''; 'EXACT' in rc or stop('alone re-score missing or not exact')
    f'saved scores md5 {E.md5f(f"{OUT}/MR__{CELLS[0][0]}.npz")}' in rc or stop('RECHECK.txt made against another MR__s131 file')
    itm = E.md5f(f'{OUT}/MR_ITEMS.npz'); MT = {n: json.loads(str(np.load(f'{OUT}/MR__{n}.npz')['meta'])) for n in ALL8}; all(m['items'] == itm and m['code'] == me for m in MT.values()) or stop('scores of other items / code')
    b1 = max(m['bridge_tp'] for m in MT.values()); b2 = max(m['bridge_p3'] for m in MT.values()); (b1 <= 1e-6 and b2 <= 1e-6) or stop(f'bridges failed: TPLANT {b1:.2e}, (iii) {b2:.2e}')
    open(f'{OUT}/LINES_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    X = {n: np.load(f'{OUT}/MR__{n}.npz')['X'] for n in ALL8}; el = zm['elig'].astype(bool); CL = json.loads(str(zm['clip'])); NO = zm['nout']
    over = {a_: np.array([bool(el[i]) and (CL[i][a_][0] + CL[i][a_][1]) > CLIPMAX * max(CL[i][a_][2], 1) for i in range(len(H_))]) for a_ in ARMS}
    GR = {'src': zt['place'], 'host': zt['hplace']}
    def est_of(x, by, keep, lv=.975):
        pl = GR[by][keep]; x = x[:, keep]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl); kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1)
        d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); return Q.est(n, {'R': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]}, lv=lv)
    dl = lambda v, who=ALL8: np.stack([X[n][VER.index(v)] - X[n][0] for n in who])
    ln = lambda e: f'{e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}] ({e[2]:.1f} eff.)'; both = lambda x, keep, lv=LV: (est_of(x, 'src', keep, lv), est_of(x, 'host', keep, lv))
    b2_ = lambda E2: f'source places {ln(E2[0])}; host places {ln(E2[1])}'; lo = lambda E2: min(e[0] - e[1] for e in E2); pt = lambda E2: min(e[0] for e in E2)
    def gate(E2): return 'MR x1 SEEN AS INK (gate (a) PASSES)' if lo(E2) > 0 and pt(E2) >= POINT_BAR else ('SEEN, but the point is under +.006: gate (a) FAILS' if lo(E2) > 0 else 'NOT SEEN AS INK: gate (a) FAILS')
    print(f'MR GATE (a) (filed (147) section 4): {int(el.sum())} of {len(H_)} TPLANT hosts ((iii)\'s eligible), {len(set(GR["src"][el]))} source / {len(set(GR["host"][el]))} host places; R_W at s{R_W_OFFS[0]:+d}..s{R_W_OFFS[-1]:+d} = {R_W.tolist()}; '
          f'mode W on K; all 8 readers as seeds; two-sided {1 - 2 * (1 - LV):.2%} ((iii)\'s level); the word needs the interval above 0 AND the point >= +.006, both resamplings, and again without hosts > 1 % clipped')
    print(f'  controls: {rc.splitlines()[0]}; bridges: BARE / BUMP_1 vs TPLANT {b1:.1e}, BARE / BUMP_1 / ADD_1 vs (iii) {b2:.1e}')
    e = both(dl('MR_1'), el); eg = both(dl('MR_1'), el & ~over['MR_1']); g1, g2 = gate(e), gate(eg); W = g1 if g1 == g2 else 'CLIP-SENSITIVE: gate (a) FAILS'
    print(f'  DECIDING: MR_1 - BARE: {b2_(e)} -> {g1}; without {int((el & over["MR_1"]).sum())} clipping hosts: {b2_(eg)} -> {g2}  => {W}   [beside: real INTACT +{INTACT}]')
    print('  beside, no word (99.29 %, both resamplings): ' + '; '.join(f'{nm_}: {b2_(both(x_, el))}' for nm_, x_ in (('MR_2 - BARE', dl('MR_2')), ('ADD_1 (box) - BARE', dl('ADD_1')), ('MR_1 - ADD_1 (smooth minus box, paired)', dl('MR_1') - dl('ADD_1')))))
    full = el & (NO == 0); cutp = el & (NO > 0); print(f'  R_W layers outside the volume per eligible host ((150)): ' + json.dumps({int(v): int(((NO == v) & el).sum()) for v in sorted(set(NO[el].tolist()))}))
    print(f'  beside (95 %, source places, (150)): the {int(cutp.sum())} hosts with the profile cut by the volume edge: MR_1 - BARE {ln(est_of(dl("MR_1"), "src", cutp))}, ADD_1 - BARE {ln(est_of(dl("ADD_1"), "src", cutp))}, MR_1 - ADD_1 {ln(est_of(dl("MR_1") - dl("ADD_1"), "src", cutp))}')
    print(f'  beside (95 %, source places): on the {int(full.sum())} hosts where the whole R_W profile lies inside the volume: MR_1 - BARE {ln(est_of(dl("MR_1"), "src", full))}, ADD_1 - BARE {ln(est_of(dl("ADD_1"), "src", full))}, MR_1 - ADD_1 {ln(est_of(dl("MR_1") - dl("ADD_1"), "src", full))}; '
          f'BUMP_1 - BARE cell 0, all 200 (TPLANT +.0011): {ln(est_of(dl("BUMP_1", CELLS[0]), "src", np.ones(len(H_), bool)))}')
    for c in (0, 1): print(f'  cell {c} alone (95 %, source places): ' + '; '.join(f'{nm_} {ln(est_of(x_, "src", el))}' for nm_, x_ in [(f'{a_} - BARE', dl(a_, CELLS[c])) for a_ in ARMS] + [('MR_1 - ADD_1', dl('MR_1', CELLS[c]) - dl('ADD_1', CELLS[c]))]))
    print('  each reader alone (mean over eligible hosts): ' + ' | '.join(f'{n.split("__")[-1]}: ' + ' '.join(f'{a_} {np.nanmean(dl(a_, [n])[0, el]):+.4f}' for a_ in ARMS) for n in ALL8))
    MN = json.loads(str(zm['manip'])); ok = [i for i in range(len(H_)) if MN[i] is not None]
    print('  manipulation (items; mean rise per R_W layer / h ratio): ' + '; '.join(f'MR_{c}: ' + ' '.join(f'{np.nanmean([np.nan if MN[i][f"MR_{c}"][0][j] is None else MN[i][f"MR_{c}"][0][j] for i in ok]):+.4f}' for j in range(len(R_W))) + f' / {np.exp(np.mean([np.log(MN[i][f"MR_{c}"][1]) for i in ok])):.4f}' for c in (1, 2)))
    print(f'  {me}; one reading ({open(f"{OUT}/LINES_READ").read().strip()})')
def dry(a):
    """made-up input only (plant3's dry windows / shapes, reader s131): MR adds exactly c R_W[o] x the K mean on K at each in-volume layer and nothing elsewhere; layers outside the volume
    are skipped; ADD_1 equals plant3's; W path vs full forward at K; est on made-up deltas"""
    pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); nms, load = T.readers(px, a2, torch, [CELLS[0][0]]); m = load(nms[0]); t0 = time.time()
    yy, xx = np.mgrid[:60, :50]; shapes = [(np.abs(yy - 30) < 7) | (np.abs(xx - 25) < 7), (np.abs(np.hypot(yy - 30, xx - 25) - 17) < 7), (np.abs(yy - 1.2 * xx) < 8) | (np.abs(yy - 52) < 7)]
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); AR, CHK, TV = [], [], []
    for wn in list(dict.fromkeys(str(x) for x in J['w']))[:4]:
        w_ = P.names.index(wn); ok = px.allow_of(P.t[w_], P.pap[w_]); st = px.norm_stats(D_, [wn], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w_, st, torch); del mp
        sites = [(y, x) for y in range(60, ok.shape[0] - 130, 20) for x in range(60, ok.shape[1] - 120, 20) if ok[y - 40:y + 100, x - 40:x + 90].all()][:3]
        for si, p in enumerate(sites):
            k = shapes[si % 3]; s = (1.0, 8.0, 12.0)[si]; h = dict(at=p, s=s, bump=np.r_[np.zeros(6), [.2, .5, .8, .5, .2], np.zeros(6)].astype(float), MOVED=None, MOVED0=None, ry=None, rx=None, ry0=None, rx0=None)
            H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32)
            for c in (1, 2):
                D, nout = mr_delta(Xc, Kc, w, s, c); r = int(round(s)); zin = [r + int(o) for o in R_W_OFFS if 0 <= r + int(o) < 17]
                AR.append(('MR mean addition on K = c R_W m_z (relative)', 1e-5, max(abs(float(D[r + int(o)][Kc].mean(dtype=np.float64)) - c * v * float(Xc[r + int(o)][Kc].mean(dtype=np.float64))) / max(abs(c * v * float(Xc[r + int(o)][Kc].mean(dtype=np.float64))), 1e-9) for o, v in zip(R_W_OFFS, R_W) if 0 <= r + int(o) < 17)))
                AR.append(('MR zero outside its layers', 0., float(np.abs(D[np.setdiff1d(np.arange(17), zin)]).max()) if len(zin) < 17 else 0.)); AR.append(('layers skipped counted', 0., float(abs(nout - (len(R_W) - len(zin))))))
            ev, clip, info, nout = versions_mr(V, h, k); ev3, _, _ = P3.versions3(V, h, k)
            if P3.eligible(s): AR.append(('ADD_1 equals plant3\'s', 0., float(np.abs(ev['ADD_1'][2].astype(int) - ev3['ADD_1'][2].astype(int)).max())))
            at = T.tile_at(h, k, H)
            for nv in VER:
                if isinstance(ev[nv], str): continue
                t = time.time(); T.score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions']); TV.append(time.time() - t)
                if nv == 'MR_1':
                    p_, s_ = YC.map_W(m, V, st, S, G, at, ev[nv]); by0, by1, bx0, bx1, _ = YC.box(at); cr = np.array(V[:, by0:by1, bx0:bx1]); wy, wx, val = ev[nv]; kk = (wy >= by0) & (wy < by1) & (wx >= bx0) & (wx < bx1)
                    cr[:, wy[kk] - by0, wx[kk] - bx0] = val[:, kk]; full = FI.forward(m, cr, st, S); ys, xs = info['regions']['K']; CHK.append(float(np.abs(p_[ys - by0, xs - bx0] - full[ys - by0, xs - bx0]).max()))
            mn = manip_mr(V, h, k, ev) if P3.eligible(s) else None
            print(f'  site {p} of {wn}, made-up s {s}: eligible {P3.eligible(s)}, R_W layers outside {nout}; ' + ('' if mn is None else f'MR_1 rise ' + ' '.join('nan' if not np.isfinite(x) else f'{x:+.3f}' for x in mn['MR_1'][0]) + f', h {mn["MR_1"][1]:.4f}') + '; clip ' + ', '.join(f'{a_} {c_[0] + c_[1]}/{c_[2]}' for a_, c_ in clip.items() if c_), flush=True)
        del G
    ARm = {}
    for nm_, tl, v in AR: ARm[nm_] = (tl, max(v, ARm.get(nm_, (0, 0.))[1]))
    print('made-up input: ' + '; '.join(f'{nm_}: largest {v:.2e} (must be <= {tl:g})' for nm_, (tl, v) in ARm.items()) + f'; W path vs full forward at K max |d| {max(CHK):.2e} (< 1e-4); {len(TV)} versions, {np.mean(TV):.3f} s each; peak {YC.foot()}; {time.time() - t0:.0f} s')
    (all(v <= tl for tl, v in ARm.values()) and max(CHK) < 1e-4) or stop('a dry-run check failed')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'items', 'run', 'recheck', 'lines']); a = p.parse_args(); dict(dry=dry, items=items, run=run, recheck=recheck, lines=lines)[a.cmd](a)
