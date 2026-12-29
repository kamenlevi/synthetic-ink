"""lab bench, MR2 GATE (a) (PF0_MR2 fa636cb9, the test rulesc193268; (151), (152), (153), (154), (155)). Reuses mr.py 45c055c8 (the checker CHECKED) and through it plant3.py b37b145a
unchanged for hosts, plane weight, rendering, scoring and statistics.
  MR2 c = the painter lab's mr2paint.delta (the test rules: THE one paint function, imported unchanged, md5 asserted) with the outline K as the mask, R_W from offset -3, dose c (linear),
          the GATE's gains ((157): GATE_GAINS.npz 76329567, solved with mr2paint itself, mask K, k = 1, on (iii)'s hosts); rendered clip(rint(X + D)) on K. lab under's slot: empty (RESULT_UNDER 6db120df).
  MR_1 (gate (a)'s MR, re-scored: must equal MR gate (a)'s saved scores, bridge); ADD_1, BUMP_1, BARE as (iii) (bridges).
Deciding (as (147) / gate (a), bar unchanged): MR2_1 - BARE, interval above 0 AND point >= +.006, both resamplings, clip-free; 99.29 %. Beside: MR2_2, MR2_1 - MR_1 (the texture term alone).
Commands: pre (items before the PF0 test rules, saved as MR2_ITEMS_PRE.npz, never used by run) | items | run | recheck | lines. CPU: nice 17, <= 4 threads; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/mr']
import mr as M
P3, T, TR, E, np, cv2, YC, cg5, FI = M.P3, M.T, M.TR, M.E, M.np, M.cv2, M.YC, M.cg5, M.FI; EF = M.EF; OUT = f'{HERE}/out'; MRD = f'{LB}/mr'
MR_MD5, MR_ITEMS_MD5 = '45c055c8e1e19665cff5e1d4d395daa7', '19d5f305e10214fec2df16b4e5f83ed8'
FAC = 'LABS/first_painters/'; PAINT, PAINT_MD5 = f'{FAC}/code/proxy4/next/mr2paint.py', 'd3d1e854d070937b91c8a96304a6c65c'          # (153): THE one MR2 paint function, imported unchanged
GAINS, GAINS_MD5 = f'{HERE}/out/GATE_GAINS.npz', '7632956730e65bf9764a17db6e701e9d'          # (157): the GATE's gains, mr2paint itself (mask K, k = 1) on (iii)'s 150 hosts; training keeps the painter lab's fa5fc657 ((153))
R157, R157_MD5 = f'{P3.PRE}/FILED_MR2_GAINS_PER_HOSTS_EXT.md', 'a41b14f0b20be61d1256cf40c079f811'
TWN, TW_MD5 = f'{MRD}/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'
R153, R153_MD5 = f'{P3.PRE}/FILED_MR_TRAIN_ONE_PAINT_EXT.md', 'e70f338b95cbbf69da7c3abf84a9be34'
R151, R151_MD5 = f'{P3.PRE}/FILED_MR_GATE_A_EXT.md', '7b36408e57910b088254bfadfe8a4f1b'; R152, R152_MD5 = f'{P3.PRE}/FILED_MR2_GAIN_EXT.md', 'bf5ab828738de4672084012fe6055fb6'
R_PF0, R_PF0_MD5 = f'{P3.PRE}/FILED_MR2_PF0_EXT.md', '7c193268c89ceb332b20f42c43639c4d'          # (156): PF0_MR2 fa636cb9 accepted
SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi)          # the MEASURE's bands (tw.py / realism); the paint's are mr2paint's own
VER = ('BARE', 'BUMP_1', 'ADD_1', 'MR_1', 'MR2_1', 'MR2_2'); ARMS = VER[2:]; CELLS, ALL8 = P3.CELLS, P3.ALL8; CHECKED = f'{HERE}/CHECKED_EXT2_MR2.txt'
CLIPMAX, INTACT, POINT_BAR, LV = .01, .025, .006, 1 - .025 / 7
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def gains():
    z = np.load(GAINS); (np.array_equal(z['offs'], M.R_W_OFFS) and np.array_equal(np.round(np.asarray(z['prof'], float), 4), M.R_W)) or stop('gain offsets / profile are not R_W\'s'); return np.asarray(z['G_FINE'], float), np.asarray(z['G_MIDDLE'], float)
def pins():
    M.pins(); E.md5f(M.__file__) == MR_MD5 or stop('mr.py is not 45c055c8'); E.md5f(f'{MRD}/out/MR_ITEMS.npz') == MR_ITEMS_MD5 or stop('MR_ITEMS is not 19d5f305')
    E.md5f(PAINT) == PAINT_MD5 or stop('mr2paint.py is not d3d1e854'); (GAINS_MD5 and E.md5f(GAINS) == GAINS_MD5) or stop('GATE_GAINS.npz is not 76329567'); E.md5f(R157) == R157_MD5 or stop('the test rules'); E.md5f(R153) == R153_MD5 or stop('the test rules'); E.md5f(TWN) == TW_MD5 or stop('TW.npz is not 9b0f1737')
    E.md5f(R151) == R151_MD5 or stop('the test rules'); E.md5f(R152) == R152_MD5 or stop('the test rules')
def pf0_pinned(): (R_PF0 and os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5) or stop('the judge\'s test rules on PF0_MR2 is not pinned')
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_MR2.txt does not name this code {me}'); return me
def under_delta(Xc, Kc, w, s, c): return None          # SLOT for lab under's correction (filled in the PF0 if its RESULT shows one); None = no term
def paint_mod():
    import importlib.util as IU; sp = IU.spec_from_file_location('mr2paint', PAINT); mod = IU.module_from_spec(sp); sp.loader.exec_module(mod); return mod
PM2 = paint_mod()
def mr2_delta(Xc, Kc, s, c, GF, GM):
    """(153): the painter lab's mr2paint.delta, unchanged, with the outline K as the mask, R_W from offset -3, dose c (linear); + lab under's slot (empty: RESULT_UNDER 6db120df shows no term)"""
    D, sk = PM2.delta(Xc, Kc, int(round(s)), float(c), M.R_W, int(M.R_W_OFFS[0]), GF, GM); U = under_delta(Xc, Kc, None, s, c)
    return (D if U is None else D + U), len(sk)
def versions_mr2(V, h, k, GF, GM):
    ev5, clip, info, nout = M.versions_mr(V, h, k); out = {v: ev5[v] for v in ('BARE', 'BUMP_1', 'ADD_1', 'MR_1')}; clip = {a: clip.get(a) for a in ('ADD_1', 'MR_1')}
    if not P3.eligible(h['s']):
        out['MR2_1'] = out['MR2_2'] = 'NA'; return out, clip, info, nout
    H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32)
    for c in (1, 2):
        D, _ = mr2_delta(Xc, Kc, h['s'], c, GF, GM); ii, jj, val, c0, c255, ne = P3.render(Xc, D, Kc); out[f'MR2_{c}'] = (y0 + ii, x0 + jj, val); clip[f'MR2_{c}'] = (c0, c255, ne)          # rendering: clip(rint(X + D)) on K (D = 0 outside K)
    return out, clip, info, nout
def manip_mr2(V, h, k, ev):
    """TRATIO's CORE at R_W's in-volume layers: mean rise (arm / BARE - 1) and the band log rms change (FINE, MIDDLE; tw.py's measure), per layer; nan outside"""
    H = V.shape[1]; (y0, y1, x0, x1), RG, cut = TR.regions(k, h['at'], H); C = RG['CORE']
    if cut or C.sum() < TR.MINPX: return None
    sys.path.insert(0, MRD); import tw as TWm
    X0 = np.asarray(V[:, y0:y1, x0:x1], np.float32); r = int(round(h['s'])); zs = [r + int(o) for o in M.R_W_OFFS]; js = [j for j, z in enumerate(zs) if 0 <= z < 17]; zi = [zs[j] for j in js]; L0 = TWm.band_lrms(X0[zi], C); o = {}
    for a in ('MR_1', 'MR2_1', 'MR2_2'):
        wy, wx, val = ev[a]; X = X0.copy(); m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); X[:, wy[m] - y0, wx[m] - x0] = val[:, m]
        rise = np.full(len(zs), np.nan); rise[js] = [X[z][C].mean() / X0[z][C].mean() - 1 for z in zi]; bd = np.full((2, len(zs)), np.nan); bd[:, js] = TWm.band_lrms(X[zi], C) - L0; o[a] = (rise, bd)
    return o
def items(a):
    pre = a.cmd == 'pre'; pins(); pre or pf0_pinned(); GF, GM = gains(); Tt = np.round(np.load(TWN)['tw'], 4); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF)))
    T.assert_split(P, sorted(set(int(x) for x in zt['hw']))); t0 = time.time(); el = np.array([P3.eligible(h['s']) for h in H_]); MN, CL, NO = [], [], []
    for i, h in enumerate(H_):
        if not el[i]: MN.append(None); CL.append({}); NO.append(0); continue
        V = P.sv[h['hw']]; k = K[h['q']]; ev, clip, _, nout = versions_mr2(V, h, k, GF, GM); MN.append(manip_mr2(V, h, k, ev)); CL.append(clip); NO.append(nout)
    ok = [i for i in range(len(H_)) if MN[i] is not None]; fail = []; dq = 0.
    for i in [i for i in range(len(H_)) if el[i]][:20]:          # mr2paint with unit gains = mr.mr_delta's brightness term on K (w = 1 there): the shared function's brightness is MR's
        h = H_[i]; V = P.sv[h['hw']]; k_ = K[h['q']]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k_, V.shape[1]); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); w1 = Kc.astype(np.float32)
        D1, _ = PM2.delta(Xc, Kc, int(round(h['s'])), 1., M.R_W, -3, np.ones(len(M.R_W)), np.ones(len(M.R_W))); D0, _ = M.mr_delta(Xc, Kc, w1, h['s'], 1); dq = max(dq, float(np.abs(D1 - D0).max()))
    print(f'  CHECK: mr2paint.delta at unit gains vs mr.mr_delta (w = K) on 20 hosts: largest |d| {dq:.2e} grey (float32 vs float64 only; must be < 1e-3)'); dq < 1e-3 or fail.append('paint equivalence')
    print(f'MR2 items (reader-free): {len(H_)} TPLANT hosts; eligible {int(el.sum())}; usable core {len(ok)}; {time.time() - t0:.0f} s', flush=True)
    B0 = np.nanmean(np.array([MN[i]['MR_1'][1] for i in ok]), 0)          # the checker: the a = 0 baseline (MR_1, no texture term) beside
    for b, nb in enumerate(('FINE', 'MIDDLE')): print(f'  beside, a = 0 baseline MR_1 {nb}: ' + ', '.join(f's{int(o):+d} {x:+.4f}' for o, x in zip(M.R_W_OFFS, B0[b])))
    for c in (1, 2):
        a_ = f'MR2_{c}'; R = np.array([MN[i][a_][0] for i in ok]); B = np.array([MN[i][a_][1] for i in ok]); mr_ = np.nanmean(R, 0); mb = np.nanmean(B, 0)
        bad_r = np.abs(mr_ - c * M.R_W) > M.tol(c); tb = c * Tt; bad_b = np.abs(mb - tb) > np.maximum(.1 * np.abs(tb), .01 * c)
        print(f'  {a_} brightness: ' + ', '.join(f's{int(o):+d} {x:+.4f} (want {c * v:+.4f})' for o, x, v in zip(M.R_W_OFFS, mr_, M.R_W)) + ('; PASS' if not bad_r.any() else f'; MISS at {M.R_W_OFFS[bad_r].tolist()}'))
        for b, nb in enumerate(('FINE', 'MIDDLE')): print(f'  {a_} {nb}: ' + ', '.join(f's{int(o):+d} {x:+.4f} (want {t:+.4f})' for o, x, t in zip(M.R_W_OFFS, mb[b], tb[b])) + ('; PASS' if not bad_b[b].any() else f'; MISS at {M.R_W_OFFS[bad_b[b]].tolist()}'))
        (bad_r.any() or (c == 1 and bad_b.any())) and fail.append(a_)          # x2 is beside: its band line is printed (the log response compresses at x2: pre-check s+2 FINE .171 vs .194), brightness must pass
    for a_ in ARMS:
        c0 = sum(CL[i][a_][0] + CL[i][a_][1] for i in range(len(H_)) if el[i]); ne = sum(CL[i][a_][2] for i in range(len(H_)) if el[i])
        print(f'  CLIPPING {a_}: {c0} of {ne} edited ({c0 / max(ne, 1):.4%}); hosts over 1 %: {sum(1 for i in range(len(H_)) if el[i] and CL[i][a_][0] + CL[i][a_][1] > CLIPMAX * max(CL[i][a_][2], 1))}')
    f = f'{OUT}/MR2_ITEMS{"_PRE" if pre else ""}.npz'; os.makedirs(OUT, exist_ok=True)
    np.savez(f + '.tmp.npz', elig=el, nout=np.array(NO), clip=json.dumps([{a_: list(v) for a_, v in c.items() if v is not None} for c in CL]), meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), fail=fail)),
             manip=json.dumps([None if m is None else {a_: [[None if not np.isfinite(x) else float(x) for x in v[0]], [[None if not np.isfinite(x) else float(x) for x in r] for r in v[1]]] for a_, v in m.items()} for m in MN]))
    os.replace(f + '.tmp.npz', f); print(f'saved {f} md5 {E.md5f(f)}; peak {YC.foot()}', flush=True); fail and stop(f'MANIPULATION CHECK FAILED: {fail}'); print('MANIPULATION CHECK PASSED.')
def load_items():
    z = np.load(f'{OUT}/MR2_ITEMS.npz'); m = json.loads(str(z['meta'])); m['code'] == E.md5f(os.path.abspath(__file__)) or stop('MR2_ITEMS of other code'); m['fail'] and stop('manipulation check failed'); return z
def score_reader(px, torch, P, m, nm, zt, H_, K, GF, GM):
    D_ = type('D', (), dict(V=staticmethod(lambda n_: P.sv[P.names.index(n_)]), P=staticmethod(lambda n_: P.pap[P.names.index(n_)]))); X = np.full((len(VER), len(H_)), np.nan)
    for w in sorted(set(int(x) for x in zt['hw'])):
        st = px.norm_stats(D_, [P.names[w]], {})[0]; c = np.load(T.cache_file(nm, w)); np.allclose(c['st'], st) or stop('cache of another normalisation')
        S = [(torch.from_numpy(c['mu'][k_]), torch.from_numpy(c['var'][k_])) for k_ in (0, 1)]; V = np.asarray(P.sv[w]); G = FI.stem_map(m, FI.prep(V, st), S); sb = c['sb']
        for i in [i for i, h in enumerate(H_) if h['hw'] == w]:
            h = H_[i]; k = K[h['q']]; ev, _, info, _ = versions_mr2(V, h, k, GF, GM); at = T.tile_at(h, k, V.shape[1])
            for v, nv in enumerate(VER):
                if isinstance(ev[nv], str): continue
                X[v, i] = T.score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions'])[0]
        del G
    return X
def bridges(nm, X):
    """largest |difference| against MR gate (a)'s saved scores (BARE, BUMP_1, ADD_1, MR_1), same finite pattern"""
    mrX = np.load(f'{MRD}/out/MR__{nm}.npz')['X']; b = max(float(np.nanmax(np.abs(X[VER.index(v)] - mrX[M.VER.index(v)]))) for v in ('BARE', 'BUMP_1', 'ADD_1', 'MR_1'))
    same = all(np.array_equal(np.isfinite(X[VER.index(v)]), np.isfinite(mrX[M.VER.index(v)])) for v in ('BARE', 'BUMP_1', 'ADD_1', 'MR_1')); return b if same else float('inf')
def run(a):
    me = checked(); pins(); pf0_pinned(); GF, GM = gains(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); load_items(); _, K = E.load_props(type('A', (), dict(out=EF)))
    rd = [n for n in ALL8 if n.split('__')[-1][1:] in os.environ['MR_READERS'].split(',')]; nms, load = T.readers(px, a2, torch, rd); T.assert_split(P, sorted(set(int(x) for x in zt['hw'])))
    for nm in nms:
        f = f'{OUT}/MR2__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        mdl = load(nm); t = time.time(); X = score_reader(px, torch, P, mdl, nm, zt, H_, K, GF, GM); b = bridges(nm, X)
        np.savez(f + '.tmp.npz', X=X, meta=json.dumps(dict(reader=nm, code=me, items=E.md5f(f'{OUT}/MR2_ITEMS.npz'), bridge_mr=b, sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {time.time() - t:.0f} s, peak {YC.foot()}; bridge to MR gate (a) {b:.2e} (scores not printed)', flush=True)
def recheck(a):
    checked(); pins(); GF, GM = gains(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); nms, load = T.readers(px, a2, torch, [CELLS[0][0]])
    f = f'{OUT}/MR2__{CELLS[0][0]}.npz'; sv = np.load(f)['X']; X = score_reader(px, torch, P, load(nms[0]), nms[0], zt, H_, K, GF, GM); d = np.abs(X - sv); fin = np.array_equal(np.isfinite(X), np.isfinite(sv)); n = int((d[np.isfinite(d)] > 0).sum())
    txt = f'RECHECK {CELLS[0][0]} alone, all {len(VER)} versions: largest difference {np.nanmax(d):.3g}; {n} of {int(np.isfinite(d).sum())} scores differ; same scores present: {fin} -> {"EXACT" if n == 0 and fin else "STOP"}'
    print(txt, flush=True); open(f'{OUT}/RECHECK.txt', 'w').write(txt + f'\nsaved scores md5 {E.md5f(f)}\n')
def lines(a):
    me = checked(); pins(); import proof3d as Q; zt, H_ = T.load_items(); zm = load_items(); os.path.exists(f'{OUT}/LINES_READ') and stop('read once already')
    rc = open(f'{OUT}/RECHECK.txt').read() if os.path.exists(f'{OUT}/RECHECK.txt') else ''; 'EXACT' in rc or stop('alone re-score missing or not exact')
    f'saved scores md5 {E.md5f(f"{OUT}/MR2__{CELLS[0][0]}.npz")}' in rc or stop('RECHECK.txt made against another file')
    itm = E.md5f(f'{OUT}/MR2_ITEMS.npz'); MT = {n: json.loads(str(np.load(f'{OUT}/MR2__{n}.npz')['meta'])) for n in ALL8}; all(m['items'] == itm and m['code'] == me for m in MT.values()) or stop('scores of other items / code')
    b = max(m['bridge_mr'] for m in MT.values()); b <= 1e-6 or stop(f'bridge to MR gate (a) failed: {b:.2e}'); open(f'{OUT}/LINES_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    X = {n: np.load(f'{OUT}/MR2__{n}.npz')['X'] for n in ALL8}; el = zm['elig'].astype(bool); CL = json.loads(str(zm['clip'])); GR = {'src': zt['place'], 'host': zt['hplace']}
    over = {a_: np.array([bool(el[i]) and (CL[i][a_][0] + CL[i][a_][1]) > CLIPMAX * max(CL[i][a_][2], 1) for i in range(len(H_))]) for a_ in ARMS}
    def est_of(x, by, keep, lv=.975):
        pl = GR[by][keep]; x = x[:, keep]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl); kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1)
        d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); return Q.est(n, {'R': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]}, lv=lv)
    dl = lambda v, who=ALL8: np.stack([X[n][VER.index(v)] - X[n][0] for n in who])
    ln = lambda e: f'{e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}] ({e[2]:.1f} eff.)'; both = lambda x, keep, lv=LV: (est_of(x, 'src', keep, lv), est_of(x, 'host', keep, lv))
    b2_ = lambda E2: f'source places {ln(E2[0])}; host places {ln(E2[1])}'; lo = lambda E2: min(e[0] - e[1] for e in E2); pt = lambda E2: min(e[0] for e in E2)
    def gate(E2): return 'MR2 x1 SEEN AS INK (gate (a) PASSES)' if lo(E2) > 0 and pt(E2) >= POINT_BAR else ('SEEN, but the point is under +.006: gate (a) FAILS' if lo(E2) > 0 else 'NOT SEEN AS INK: gate (a) FAILS')
    print(f'MR2 GATE (a) ((147) section 4, (151), (152)): {int(el.sum())} of {len(H_)} TPLANT hosts, {len(set(GR["src"][el]))} source / {len(set(GR["host"][el]))} host places; mode W on K; 8 readers as seeds; {1 - 2 * (1 - LV):.2%}; '
          f'the word needs the interval above 0 AND the point >= +.006, both resamplings, and again without hosts > 1 % clipped')
    print(f'  controls: {rc.splitlines()[0]}; bridge BARE / BUMP_1 / ADD_1 / MR_1 vs MR gate (a)\'s saved scores {b:.1e}')
    e = both(dl('MR2_1'), el); eg = both(dl('MR2_1'), el & ~over['MR2_1']); g1, g2 = gate(e), gate(eg); W = g1 if g1 == g2 else 'CLIP-SENSITIVE: gate (a) FAILS'
    print(f'  DECIDING: MR2_1 - BARE: {b2_(e)} -> {g1}; without {int((el & over["MR2_1"]).sum())} clipping hosts: {b2_(eg)} -> {g2}  => {W}   [beside: real INTACT +{INTACT}]')
    print('  beside, no word (99.29 %, both resamplings): ' + '; '.join(f'{nm_}: {b2_(both(x_, el))}' for nm_, x_ in (('MR2_2 - BARE', dl('MR2_2')), ('MR_1 - BARE', dl('MR_1')), ('ADD_1 - BARE', dl('ADD_1')), ('MR2_1 - MR_1 (the texture term alone, paired)', dl('MR2_1') - dl('MR_1')))))
    for c in (0, 1): print(f'  cell {c} alone (95 %, source places): ' + '; '.join(f'{a_} - BARE {ln(est_of(dl(a_, CELLS[c]), "src", el))}' for a_ in ARMS) + f'; MR2_1 - MR_1 {ln(est_of(dl("MR2_1", CELLS[c]) - dl("MR_1", CELLS[c]), "src", el))}')
    print('  each reader alone (mean over eligible hosts): ' + ' | '.join(f'{n.split("__")[-1]}: ' + ' '.join(f'{a_} {np.nanmean(dl(a_, [n])[0, el]):+.4f}' for a_ in ARMS) for n in ALL8))
    print(f'  {me}; one reading ({open(f"{OUT}/LINES_READ").read().strip()})')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['pre', 'items', 'run', 'recheck', 'lines']); a = p.parse_args(); dict(pre=items, items=items, run=run, recheck=recheck, lines=lines)[a.cmd](a)
