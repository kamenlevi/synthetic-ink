"""lab bench (142) (iii): INK-LAYER FORM TEST (PF0_PLANT3.md). On TPLANT's 200 bare fold-0 hosts (TP_ITEMS fa549180, tplant.py 9761afde), inside the letter outline K placed
at the host, with TPLANT's LETTER plane weight w (1 on K + 2 px, falling linearly to 0 over 4 px outside it):
  ADD c   at layers round(s)+1..+4: X + c r_z m_z w, m_z = the host's mean over K at layer z (smooth: the host's detail is unchanged)
  MULT c  at the same layers:      X (1 + c r_z w)            (the same mean rise on K, the detail rising with it)
  SHIFT_1 every layer: X + w (X[z-1] - X), X[-1] := X[0]   (the column moved one whole layer UP = toward s+, no interpolation)
  HALF_UP / HALF_DOWN every layer: X + w (.5 X[z] + .5 X[z-/+1] - X), the vacated end layer repeating its neighbour (linear interpolation, half a layer up / down)
  BUMP_1 (TPLANT's, re-scored: bridge), BARE.  c in (1, 2); r_z = R_Z (rz.py, TR2 (i)'s letters, fixed in the PF0 before any score).
Hosts: ADD / MULT / shifts only where round(s)+4 <= 16 (all four layers inside the volume, as TR2 (i)); BARE and BUMP_1 on all 200.
Every version is rendered to uint8 (rint, clip; clipped voxels at 0 and 255 counted per arm) and scored by yard_cause mode W through tplant's own score path (K region).
All 8 real-ink readers decide (cells 0 and 1 pooled, readers as seeds); each cell printed beside.
Commands: dry (made-up input only) | items (reader-free: hosts, arms, the MANIPULATION CHECK, clipping) | run (P3_READERS) | recheck (s131 alone, every version) | lines (the one reading).
CPU: nice 17, <= 4 threads, ~4 GB; no launch-time taskpolicy -b; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/tratio', f'{LB}/tplant', f'{LB}/efree', f'{LB}/transplant']
import tratio as TR
T, E, np, cv2 = TR.T, TR.E, TR.np, TR.cv2
YC, cg5, FI = E.YC, E.cg5, E.FI; OUT = f'{HERE}/out'; EF = f'{LB}/efree/out'
PRE = 'LABS/checks/work/deliver_v8/preregs'; R142, R142_MD5 = f'{PRE}/FILED_TR2_READ_EXT.md', 'ba8f1a7d0001c268292e4be25c88e163'
R_PF0 = os.environ.get('P3_FILED', ''); R_PF0_MD5 = ''          # the judge's test rules on PF0_PLANT3, if the judge rules on it: pinned here before the run
TP_MD5, TPI_MD5, TR_MD5 = '9761afdeadfb33f76b59c6930f0b626a', 'fa549180407440db1e968c5bf618d5d0', 'decf15d2e252ca119fc9e47b863fa342'
RZ_MD5 = '2314233e3e178e86c54a568609087ac8'   # out/RZ.npz (rz.py, logs/rz.log)
R_Z = np.array([0.1283, 0.1440, 0.0769, 0.0166])                 # rz.py on TR2 (i)'s 449 letters, s+1..s+4 (logs/rz.log); FIXED
L4 = np.arange(1, 5); CLIPMAX = .01; INTACT = .025; POINT_BAR = .006
VER = ('BARE', 'BUMP_1', 'ADD_1', 'ADD_2', 'MULT_1', 'MULT_2', 'SHIFT_1', 'HALF_UP', 'HALF_DOWN'); ARMS = VER[2:]
CELLS = T.CELLS; ALL8 = CELLS[0] + CELLS[1]; CHECKED = f'{HERE}/CHECKED_EXT2_PLANT3.txt'
# manipulation-check tolerances (PF0 section 4), on the means over eligible hosts, TRATIO's CORE, layers round(s)+1..+4
TOL_RISE = {1: .01, 2: .02}; TOL_H_ADD = .01; TOL_H_MULT = .02
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    T.pins(); E.md5f(T.__file__) == TP_MD5 or stop('tplant.py is not 9761afde'); E.md5f(f'{LB}/tplant/out/TP_ITEMS.npz') == TPI_MD5 or stop('TP_ITEMS is not fa549180')
    E.md5f(TR.__file__) == TR_MD5 or stop('tratio.py is not decf15d2'); E.md5f(R142) == R142_MD5 or stop('the test rules is not ba8f1a7d')
    E.md5f(f'{HERE}/out/RZ.npz') == RZ_MD5 or stop('RZ.npz is not the filed one')
    np.allclose(np.round(np.load(f'{HERE}/out/RZ.npz')['rz'], 4), R_Z, atol=0, rtol=0) or stop('R_Z differs from rz.py\'s output')
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_PLANT3.txt does not name this code {me}')
    (not R_PF0_MD5) or (os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5) or stop('the judge\'s test rules on the PF0 is not in place'); return me
# ---------------------------------------------------------------- the arms (pure numpy; shared by dry, items, run and recheck)
def eligible(s): return int(round(s)) + 4 <= 16
def shifted(X, d):
    """X moved by d layers along the layer axis (d = +1: toward s+, content of z-1 lands on z); the vacated end layer repeats its neighbour"""
    Y = np.empty_like(X)
    if d == 1: Y[1:] = X[:-1]; Y[0] = X[0]
    else: Y[:-1] = X[1:]; Y[-1] = X[-1]
    return Y
def arm_deltas(Xc, Kc, w, s):
    """name -> float32 D (17, h, w) on the canvas; the new CT is X + D"""
    zs = int(round(s)) + L4; D = {}
    for c in (1, 2):
        A = np.zeros_like(Xc); M = np.zeros_like(Xc)
        for j, z in enumerate(zs): A[z] = c * R_Z[j] * float(Xc[z][Kc].mean(dtype=np.float64)) * w; M[z] = c * R_Z[j] * w * Xc[z]
        D[f'ADD_{c}'], D[f'MULT_{c}'] = A, M
    up = shifted(Xc, 1); dn = shifted(Xc, -1); D['SHIFT_1'] = w[None] * (up - Xc); D['HALF_UP'] = w[None] * (.5 * up - .5 * Xc); D['HALF_DOWN'] = w[None] * (.5 * dn - .5 * Xc)
    return {k: v.astype(np.float32) for k, v in D.items()}
def render(Xc, D, sel):
    ii, jj = np.nonzero(sel); raw = Xc[:, ii, jj] + D[:, ii, jj]; ed = D[:, ii, jj] != 0
    return ii, jj, np.clip(np.rint(raw), 0, 255).astype(np.uint8), int((ed & (raw < -.5)).sum()), int((ed & (raw > 255.5)).sum()), int(ed.sum())
def versions3(V, h, k):
    """-> ev (name -> (rows, cols, uint8 (17, n)) | None for BARE | 'NA'), clip (name -> (at 0, at 255, edited voxels)), info (tplant's regions)"""
    ev, _, info = T.versions(V, h, k); out = {'BARE': None, 'BUMP_1': ev['BUMP_1']}; clip = {}
    if not eligible(h['s']):
        for a in ARMS: out[a] = 'NA'
        return out, clip, info
    H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32)
    sel = w > 0
    for a, D in arm_deltas(Xc, Kc, w, h['s']).items():
        ii, jj, val, c0, c255, ne = render(Xc, D, sel); out[a] = (y0 + ii, x0 + jj, val); clip[a] = (c0, c255, ne)
    assert set(out) == set(VER); return out, clip, info
def manip(V, h, k, ev):
    """TRATIO's operator on the host's CORE (outline eroded 4 px) at layers round(s)+1..+4: per arm, the mean rise per layer (mean CT arm / BARE - 1) and the h ratio
    exp(.5 log(mean_z ms h(arm) / mean_z ms h(BARE))); also the expected MULT h ratio exp(.5 log(sum (1 + c r_z)^2 ms_z / sum ms_z)). None if the core is cut or small."""
    H = V.shape[1]; (y0, y1, x0, x1), RG, cut = TR.regions(k, h['at'], H); C = RG['CORE']
    if cut or C.sum() < TR.MINPX: return None
    X0 = np.asarray(V[:, y0:y1, x0:x1], np.float32); zs = int(round(h['s'])) + L4; f0 = T.fine(X0); ms0 = np.array([(f0[z][C] ** 2).mean() for z in zs]); m0 = np.array([X0[z][C].mean() for z in zs]); o = {}
    for a in ARMS:
        wy, wx, val = ev[a]; X = X0.copy(); m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); X[:, wy[m] - y0, wx[m] - x0] = val[:, m]; f = T.fine(X)
        ms = np.array([(f[z][C] ** 2).mean() for z in zs]); o[a] = (np.array([X[z][C].mean() for z in zs]) / m0 - 1, float(np.exp(.5 * np.log(ms.mean() / ms0.mean()))))
    o['exp_MULT'] = {c: float(np.exp(.5 * np.log((((1 + c * R_Z) ** 2) * ms0).mean() / ms0.mean()))) for c in (1, 2)}; return o
# ---------------------------------------------------------------- items: reader-free (hosts, the manipulation check, clipping)
def items(a):
    pins(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); T.assert_split(P, sorted(set(int(x) for x in zt['hw']))); t0 = time.time()
    el = np.array([eligible(h['s']) for h in H_]); MN, CL = [], []
    for i, h in enumerate(H_):
        if not el[i]: MN.append(None); CL.append({}); continue
        V = P.sv[h['hw']]; k = K[h['q']]; ev, clip, _ = versions3(V, h, k); MN.append(manip(V, h, k, ev)); CL.append(clip)
    ok = [i for i in range(len(H_)) if MN[i] is not None]
    print(f'PLANT3 items (reader-free): {len(H_)} TPLANT hosts; eligible (round(s)+4 <= 16) {int(el.sum())}; with a usable core for the manipulation check {len(ok)}; {time.time() - t0:.0f} s', flush=True)
    print(f'MANIPULATION CHECK (TRATIO\'s operator, host CORE, layers round(s)+1..+4; mean over {len(ok)} hosts; r_z = {R_Z.tolist()}):')
    fail = []
    for a in ARMS:
        r = np.mean([MN[i][a][0] for i in ok], 0); hh = np.exp(np.mean([np.log(MN[i][a][1]) for i in ok])); line = f'  {a:9s}: mean rise by layer ' + ' '.join(f'{x:+.4f}' for x in r) + f' (4-layer mean {r.mean():+.4f}); h ratio {hh:.4f}'
        if a[:3] in ('ADD', 'MUL'):
            c = int(a[-1]); want = c * R_Z; d = np.abs(r - want).max(); line += f'; expected rise {" ".join(f"{x:+.4f}" for x in want)} (max |miss| {d:.4f}, tolerance {TOL_RISE[c]})'
            if d > TOL_RISE[c]: fail.append(f'{a} rise')
            if a.startswith('ADD'):
                line += f'; expected h 1.0000 (tolerance {TOL_H_ADD})'
                if abs(hh - 1) > TOL_H_ADD: fail.append(f'{a} h')
            else:
                he = np.exp(np.mean([np.log(MN[i]['exp_MULT'][c]) for i in ok])); line += f'; expected h {he:.4f} (tolerance {TOL_H_MULT} relative)'
                if abs(hh / he - 1) > TOL_H_MULT: fail.append(f'{a} h')
        else: line += '; as measured (no tolerance)'
        print(line)
    print('CLIPPING (eligible hosts; voxels the arm edits that clip at 0 / at 255, of the edited voxels; hosts over 1 %):')
    for a in ARMS:
        c0 = sum(CL[i][a][0] for i in range(len(H_)) if el[i]); c2 = sum(CL[i][a][1] for i in range(len(H_)) if el[i]); ne = sum(CL[i][a][2] for i in range(len(H_)) if el[i])
        over = sum(1 for i in range(len(H_)) if el[i] and (CL[i][a][0] + CL[i][a][1]) > CLIPMAX * max(CL[i][a][2], 1)); print(f'  {a:9s}: at 0 {c0}, at 255 {c2}, of {ne} edited ({(c0 + c2) / max(ne, 1):.4%}); hosts over 1 %: {over}')
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/P3_ITEMS.npz'
    np.savez(f + '.tmp.npz', elig=el, clip=json.dumps([{a: list(v) for a, v in c.items()} for c in CL]), manip=json.dumps([None if m is None else {a: ([list(map(float, v[0])), v[1]] if a != 'exp_MULT' else {str(c): x for c, x in v.items()}) for a, v in m.items()} for m in MN]),
             meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), tp_items=TPI_MD5, rz=R_Z.tolist(), fail=fail)))
    os.replace(f + '.tmp.npz', f); print(f'saved {f} md5 {E.md5f(f)}; peak {YC.foot()}', flush=True)
    if fail: stop(f'MANIPULATION CHECK FAILED: {fail}. No reader may score these arms.')
    print('MANIPULATION CHECK PASSED (ADD and MULT within tolerance).', flush=True)
def load_p3():
    f = f'{OUT}/P3_ITEMS.npz'; z = np.load(f); m = json.loads(str(z['meta'])); m['code'] == E.md5f(os.path.abspath(__file__)) or stop('P3_ITEMS of other code'); m['fail'] and stop('the manipulation check failed'); return z
# ---------------------------------------------------------------- scoring (tplant's score path; per-reader caches made before TPLANT's run, read-only)
def score_reader(px, torch, P, m, nm, zt, H_, K, only=None):
    D_ = type('D', (), dict(V=staticmethod(lambda n_: P.sv[P.names.index(n_)]), P=staticmethod(lambda n_: P.pap[P.names.index(n_)]))); vers = only or VER; X = np.full((len(vers), len(H_)), np.nan)
    for w in sorted(set(int(x) for x in zt['hw'])):
        st = px.norm_stats(D_, [P.names[w]], {})[0]; c = np.load(T.cache_file(nm, w)); np.allclose(c['st'], st) or stop('cache of another normalisation')
        S = [(torch.from_numpy(c['mu'][k_]), torch.from_numpy(c['var'][k_])) for k_ in (0, 1)]; V = np.asarray(P.sv[w]); G = FI.stem_map(m, FI.prep(V, st), S); sb = c['sb']
        for i in [i for i, h in enumerate(H_) if h['hw'] == w]:
            h = H_[i]; k = K[h['q']]; ev, _, info = versions3(V, h, k); at = T.tile_at(h, k, V.shape[1])
            for v, nv in enumerate(vers):
                if isinstance(ev[nv], str): continue
                X[v, i] = T.score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions'])[0]          # region K
        del G
    return X
def bridge_tp(nm, X):
    """TPLANT's saved scores for BARE and BUMP_1 at K, this reader: largest |difference| (must be <= 1e-6)"""
    sv = np.load(f'{LB}/tplant/out/TP__{nm}.npz')['X']; return float(max(np.nanmax(np.abs(X[VER.index(v)] - sv[T.VER.index(v), 0])) for v in ('BARE', 'BUMP_1')))
def run(a):
    me = checked(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); load_p3(); _, K = E.load_props(type('A', (), dict(out=EF)))
    rd = [n for n in ALL8 if n.split('__')[-1][1:] in os.environ['P3_READERS'].split(',')]; nms, load = T.readers(px, a2, torch, rd); T.assert_split(P, sorted(set(int(x) for x in zt['hw'])))
    for nm in nms:
        f = f'{OUT}/P3__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        mdl = load(nm); t = time.time(); X = score_reader(px, torch, P, mdl, nm, zt, H_, K); br = bridge_tp(nm, X)
        np.savez(f + '.tmp.npz', X=X, meta=json.dumps(dict(reader=nm, code=me, items=E.md5f(f'{OUT}/P3_ITEMS.npz'), bridge_tp=br, sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {len(H_)} hosts x {len(VER)} versions, {time.time() - t:.0f} s, peak {YC.foot()}; bridge to TPLANT (BARE, BUMP_1) largest |diff| {br:.2e} (scores not printed)', flush=True)
def recheck(a):
    """s131 alone, every version re-scored; only difference statistics are printed"""
    checked(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); nms, load = T.readers(px, a2, torch, [CELLS[0][0]])
    f = f'{OUT}/P3__{CELLS[0][0]}.npz'; sv = np.load(f)['X']; X = score_reader(px, torch, P, load(nms[0]), nms[0], zt, H_, K); d = np.abs(X - sv); fin = np.array_equal(np.isfinite(X), np.isfinite(sv)); n = int((d[np.isfinite(d)] > 0).sum())
    txt = f'RECHECK {CELLS[0][0]} alone, all {len(VER)} versions: largest difference {np.nanmax(d):.3g}; {n} of {int(np.isfinite(d).sum())} scores differ; same scores present: {fin} -> {"EXACT" if n == 0 and fin else "STOP"}'
    print(txt, flush=True); open(f'{OUT}/RECHECK.txt', 'w').write(txt + f'\nsaved scores md5 {E.md5f(f)}\n')
# ---------------------------------------------------------------- lines (one reading)
NDEC = 7          # the deciding lines: ADD_1, ADD_2, MULT_1, MULT_2, SHIFT_1 vs BARE; MULT - ADD at x1 and x2
def lines(a):
    me = checked(); pins(); import proof3d as Q; zt, H_ = T.load_items(); z3 = load_p3(); os.path.exists(f'{OUT}/LINES_READ') and stop('lines have been read once: no second reading')
    rc = open(f'{OUT}/RECHECK.txt').read() if os.path.exists(f'{OUT}/RECHECK.txt') else ''; 'EXACT' in rc or stop('the alone re-score is missing or not exact')
    f'saved scores md5 {E.md5f(f"{OUT}/P3__{CELLS[0][0]}.npz")}' in rc or stop('RECHECK.txt was made against another P3__s131 file')
    itm = E.md5f(f'{OUT}/P3_ITEMS.npz'); MT = {n: json.loads(str(np.load(f'{OUT}/P3__{n}.npz')['meta'])) for n in ALL8}
    all(m['items'] == itm and m['code'] == me for m in MT.values()) or stop('a score file was made on other items or other code')
    br = max(m['bridge_tp'] for m in MT.values()); br <= 1e-6 or stop(f'bridge to TPLANT failed: BARE / BUMP_1 scores differ by {br:.2e}')
    open(f'{OUT}/LINES_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    X = {n: np.load(f'{OUT}/P3__{n}.npz')['X'] for n in ALL8}; el = z3['elig'].astype(bool); CL = json.loads(str(z3['clip']))
    over = {a_: np.array([bool(el[i]) and (CL[i][a_][0] + CL[i][a_][1]) > CLIPMAX * max(CL[i][a_][2], 1) for i in range(len(H_))]) for a_ in ARMS}
    GR = {'src': zt['place'], 'host': zt['hplace']}; LV = 1 - .025 / NDEC
    def est_of(x, by, keep, lv=.975):
        pl = GR[by][keep]; x = x[:, keep]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl); kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1)
        d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); return Q.est(n, {'R': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]}, lv=lv)
    dl = lambda v, who=ALL8: np.stack([X[n][VER.index(v)] - X[n][0] for n in who])        # (readers, hosts)
    ln = lambda e: f'{e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}] ({e[2]:.1f} eff.)'; both = lambda x, keep, lv=LV: (est_of(x, 'src', keep, lv), est_of(x, 'host', keep, lv))
    b2 = lambda E2: f'source places {ln(E2[0])}; host places {ln(E2[1])}'; lo = lambda E2: min(e[0] - e[1] for e in E2); hi = lambda E2: max(e[0] + e[1] for e in E2)
    def seen(E2): return 'SEEN AS INK' if lo(E2) > 0 else 'SEEN AS NOT-INK' if hi(E2) < 0 else 'NOT SEEN'
    def mword(E2): return 'MULT BEYOND ADD SEEN' if lo(E2) > 0 else 'ADD BEYOND MULT SEEN' if hi(E2) < 0 else 'NO DIFFERENCE SHOWN'
    print(f'INK-LAYER FORM TEST (filed (142) (iii)): {len(H_)} TPLANT bare fold-0 hosts, {int(el.sum())} eligible (round(s)+4 <= 16) carry every arm; {len(set(GR["src"][el]))} source places, {len(set(GR["host"][el]))} host places; '
          f'r_z = {R_Z.tolist()} at s+1..s+4; mode W on K; all 8 readers (cells 0 and 1 pooled) as seeds; deciding lines {NDEC}, two-sided {1 - 2 * (1 - LV):.2%} (Bonferroni over {NDEC}); '
          f'a word only if it holds resampling source places AND host places, AND again without the hosts where > 1 % of the arm\'s edited voxels clip')
    print(f'  SEEN = these readers\' score moves for this change; not a statement about ink.  controls: {rc.splitlines()[0]}; bridge to TPLANT\'s BARE and BUMP_1 scores, largest |diff| {br:.1e}')
    bb = both(dl('BUMP_1'), np.ones(len(H_), bool), .975); print(f'  BRIDGE BUMP x1 - BARE, cell 0 (TPLANT\'s: +.0011), 95 %, all 200 hosts: {ln(est_of(dl("BUMP_1", CELLS[0]), "src", np.ones(len(H_), bool)))}; all 8 readers {b2(bb)}')
    W = {}
    for a_ in ('ADD_1', 'ADD_2', 'MULT_1', 'MULT_2', 'SHIFT_1'):
        e = both(dl(a_), el); eg = both(dl(a_), el & ~over[a_]); w1, w2 = seen(e), seen(eg); W[a_] = w1 if w1 == w2 else 'NOT SEEN (CLIP-SENSITIVE)'
        print(f'  {a_} - BARE: {b2(e)} -> {w1}; without {int((el & over[a_]).sum())} clipping hosts: {b2(eg)} -> {w2}  => {W[a_]}   [beside: real INTACT +{INTACT}]')
    for c in (1, 2):
        x = dl(f'MULT_{c}') - dl(f'ADD_{c}'); keep = el & ~over[f'MULT_{c}'] & ~over[f'ADD_{c}']; e = both(x, el); eg = both(x, keep); w1, w2 = mword(e), mword(eg)
        W[f'MA{c}'] = (w1 if w1 == w2 else 'NO DIFFERENCE SHOWN (CLIP-SENSITIVE)', e)
        print(f'  DECIDING x{c}: MULT_{c} - ADD_{c}, paired: {b2(e)} -> {w1}; without {int((el & ~keep).sum())} clipping hosts: {b2(eg)} -> {w2}  => {W[f"MA{c}"][0]}')
    w1, e1 = W['MA1']; cand = w1 == 'MULT BEYOND ADD SEEN' and min(e1[0][0], e1[1][0]) >= POINT_BAR
    print('  CONSEQUENCE ((142) section 3): ' + ('MULT BEYOND ADD SEEN at x1 with the point >= +.006 both ways: a MULTIPLICATIVE INK LAYER becomes the next (112) paint candidate (one of its three slots, with we\'s money)' if cand else
          'no multiplicative-layer candidate (MULT BEYOND ADD at x1 with the point >= +.006 not met)') + '; ' + ('SHIFT SEEN AS INK: a thickness paint becomes a candidate only if a reader-free surface-offset check, filed on its own, supports it' if W['SHIFT_1'] == 'SEEN AS INK' else 'SHIFT: no thickness candidate')
          + ('; NEITHER: the ink layer\'s form is not what these readers see' if not cand and W['SHIFT_1'] != 'SEEN AS INK' else ''))
    print('  beside, no word (95 %, source places, eligible hosts): ' + '; '.join(f'{nm_} {ln(est_of(x_, "src", el))}' for nm_, x_ in (('HALF_UP - BARE', dl('HALF_UP')), ('HALF_DOWN - BARE', dl('HALF_DOWN')), ('UP - DOWN', dl('HALF_UP') - dl('HALF_DOWN')),
          ('SHIFT_1 - HALF_UP', dl('SHIFT_1') - dl('HALF_UP')), ('MULT_2 - MULT_1', dl('MULT_2') - dl('MULT_1')), ('ADD_2 - ADD_1', dl('ADD_2') - dl('ADD_1')), ('BUMP_1 - BARE (eligible)', dl('BUMP_1')))))
    for c in (0, 1):
        print(f'  cell {c} alone (95 %, source places): ' + '; '.join(f'{nm_} {ln(est_of(x_, "src", el))}' for nm_, x_ in [(f'{a_} - BARE', dl(a_, CELLS[c])) for a_ in ARMS] + [('MULT_1 - ADD_1', dl('MULT_1', CELLS[c]) - dl('ADD_1', CELLS[c])), ('MULT_2 - ADD_2', dl('MULT_2', CELLS[c]) - dl('ADD_2', CELLS[c])), ('UP - DOWN', dl('HALF_UP', CELLS[c]) - dl('HALF_DOWN', CELLS[c]))]))
    print('  each reader alone (mean over eligible hosts) ' + ' | '.join(f'{n.split("__")[-1]}: ' + ' '.join(f'{a_} {np.nanmean(dl(a_, [n])[0, el]):+.4f}' for a_ in ARMS) + f' M-A1 {np.nanmean((dl("MULT_1", [n]) - dl("ADD_1", [n]))[0, el]):+.4f}' for n in ALL8))
    MN = json.loads(str(z3['manip'])); ok = [i for i in range(len(H_)) if MN[i] is not None]
    print('  manipulation (items, reader-free; mean rise s+1..s+4 averaged / h ratio): ' + ', '.join(f'{a_} {np.mean([np.mean(MN[i][a_][0]) for i in ok]):+.4f} / {np.exp(np.mean([np.log(MN[i][a_][1]) for i in ok])):.4f}' for a_ in ARMS) + f' ({len(ok)} hosts)')
    print(f'  {me}; one reading ({open(f"{OUT}/LINES_READ").read().strip()})')
# ---------------------------------------------------------------- dry run: made-up input only
def dry(a):
    """made-up input only: bare sites of two 1A training windows (TPLANT's dry windows), made-up outlines (cross, ring, slanted stroke), a made-up surface, reader s131.
    Checks: the arms' arithmetic (ADD / MULT equal mean addition on K before rendering; SHIFT integer-exact on w = 1 px; HALF pair symmetric; zero dose = BARE);
    the manipulation operator on made-up arms; W path vs a full forward at K; the word functions on made-up deltas; time per version; peak memory"""
    pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); nms, load = T.readers(px, a2, torch, [CELLS[0][0]]); m = load(nms[0]); t0 = time.time()
    yy, xx = np.mgrid[:60, :50]; shapes = [(np.abs(yy - 30) < 7) | (np.abs(xx - 25) < 7), (np.abs(np.hypot(yy - 30, xx - 25) - 17) < 7), (np.abs(yy - 1.2 * xx) < 8) | (np.abs(yy - 52) < 7)]      # strokes 13-15 px wide, so the core (eroded 4 px) exists
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); TV, CHK, NV, AR = [], [], 0, []
    for wn in list(dict.fromkeys(str(x) for x in J['w']))[:4]:
        w_ = P.names.index(wn); ok = px.allow_of(P.t[w_], P.pap[w_]); st = px.norm_stats(D_, [wn], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w_, st, torch); del mp
        sites = [(y, x) for y in range(60, ok.shape[0] - 130, 20) for x in range(60, ok.shape[1] - 120, 20) if ok[y - 40:y + 100, x - 40:x + 90].all()][:3]
        for si, p in enumerate(sites):
            k = shapes[si % 3]; s = 7.0 + si; h = dict(at=p, s=s, bump=np.r_[np.zeros(6), [.2, .5, .8, .5, .2], np.zeros(6)].astype(float), MOVED=None, MOVED0=None, ry=None, rx=None, ry0=None, rx0=None)
            H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32); D = arm_deltas(Xc, Kc, w, s); zs = int(round(s)) + L4
            for c in (1, 2): AR.append(('ADD vs MULT mean addition on K, relative', 1e-5, max(abs(float(D[f'ADD_{c}'][z][Kc].mean(dtype=np.float64)) - float(D[f'MULT_{c}'][z][Kc].mean(dtype=np.float64))) / max(float(D[f'MULT_{c}'][z][Kc].mean(dtype=np.float64)), 1e-9) for z in zs)))
            one = w == 1; up = shifted(Xc, 1); AR.append(('SHIFT integer-exact where w = 1', 0., float(np.abs((Xc + D['SHIFT_1'])[:, one] - up[:, one]).max())))
            AR.append(('HALF pair symmetric (grey levels, float32)', 1e-3, float(np.abs(D['HALF_UP'] + D['HALF_DOWN'] - w[None] * (.5 * up + .5 * shifted(Xc, -1) - Xc)).max())))
            AR.append(('ADD / MULT zero outside s+1..s+4', 0., float(max(np.abs(D[f'{a_}_{c}'][np.setdiff1d(np.arange(17), zs)]).max() for c in (1, 2) for a_ in ('ADD', 'MULT')))))
            ev, clip, info = versions3(V, h, k); mn = manip(V, h, k, ev); at = T.tile_at(h, k, H)
            for nv in VER:
                if isinstance(ev[nv], str): continue
                t = time.time(); T.score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions']); TV.append(time.time() - t); NV += 1
                if nv in ('MULT_2', 'SHIFT_1', 'ADD_1'):
                    p_, s_ = YC.map_W(m, V, st, S, G, at, ev[nv]); by0, by1, bx0, bx1, _ = YC.box(at); cr = np.array(V[:, by0:by1, bx0:bx1]); wy, wx, val = ev[nv]; kk = (wy >= by0) & (wy < by1) & (wx >= bx0) & (wx < bx1)
                    cr[:, wy[kk] - by0, wx[kk] - bx0] = val[:, kk]; full = FI.forward(m, cr, st, S); ys, xs = info['regions']['K']; CHK.append(float(np.abs(p_[ys - by0, xs - bx0] - full[ys - by0, xs - bx0]).max()))
            print(f'  site {p} of {wn}, made-up s {s}: ' + ('core cut' if mn is None else ', '.join(f'{a_} rise {np.mean(mn[a_][0]):+.4f} h {mn[a_][1]:.4f}' for a_ in ARMS) + f'; MULT h expected {mn["exp_MULT"][1]:.4f} / {mn["exp_MULT"][2]:.4f}')
                  + '; clip ' + ', '.join(f'{a_} {c_[0] + c_[1]}/{c_[2]}' for a_, c_ in clip.items()), flush=True)
        del G
    ARm = {}
    for nm_, tol, v in AR: ARm[nm_] = (tol, max(v, ARm.get(nm_, (0, 0.))[1]))
    print(f'made-up input: {NV} versions; ' + '; '.join(f'{nm_}: largest {v:.2e} (must be <= {tol:g})' for nm_, (tol, v) in ARm.items()) + f'; W path vs full forward at K max |d| {max(CHK):.2e} (< 1e-4)')
    # the word functions on made-up deltas (readers x hosts), with made-up places
    rng = np.random.default_rng(5); import proof3d as Q; pl = np.repeat(np.arange(30), 6).astype(str)
    for eff in (-.02, 0., .02):
        x = eff + rng.normal(0, .01, (8, 1)) + rng.normal(0, .02, (1, 180)) + rng.normal(0, .005, (8, 180)); g_ = np.searchsorted(sorted(set(pl)), pl); n = np.bincount(g_)[:, None].astype(float)
        d = np.stack([np.bincount(g_, weights=r) / n[:, 0] for r in x]); e = Q.est(n, {'R': d[:, :, None]}, lv=1 - .025 / NDEC); print(f'  made-up effect {eff:+.3f} (8 readers, 30 places): {e[0]:+.4f} +- {e[1]:.4f} (eff. {e[2]:.1f})'); (e[0] - e[1] < eff < e[0] + e[1]) or stop('est failed on made-up input')
    tv = np.mean(TV); print(f'time per version {tv:.3f} s -> ~{tv * (172 * 9 + 28 * 2) / 60:.0f} min per reader at 200 hosts (+ stem passes); peak {YC.foot()}; total {time.time() - t0:.0f} s', flush=True)
    (all(v <= tol for tol, v in ARm.values()) and max(CHK) < 1e-4) or stop('a dry-run check failed')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'items', 'run', 'recheck', 'lines']); a = p.parse_args(); dict(dry=dry, items=items, run=run, recheck=recheck, lines=lines)[a.cmd](a)
