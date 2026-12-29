"""lab hug (A): do the frozen real-ink readers see BUMP-HUGGING paint more like real ink than flat paint? (PF0_HUG.md; task NOTES_HUG 126df86f; the test rules, (164), (165))
Letters: rw.py's 449 TR2 (i) letters (RW.npz ok). Host: each letter's NEAR 1 (first NEAR site not cut by TRATIO's regions, as surface.letter), with the letter's own outline K.
Arms: surface.py 74212e2e's Plants.edits, imported UNCHANGED: FLAT1 (= MR, mr.py's mr_delta c 1), MR2 (mr2.py's mr2_delta, GATE_GAINS 76329567, on K), HUG1 (sharp hug, rint, (165)), HUGW1 (R_W-shaped hug);
and ((168) af0c28a1) HUG1s = HUG1's mass at the continuous height, split linearly between the two nearest layers, by lab surface's shared sub-layer painter ((167)(b), md5 asserted), DECIDING;
FLATS = the same painter with rho0 = 0 (sharp, no relief), beside. All on TPLANT's LETTER w, rendered clip(rint) as Plants (plant3.render).

caches from prep_hug.py (tplant.prep's arithmetic) for the 39 windows. Statistics: proof3d.est (t over readers, places resampled). Words (pooled decides; P1 / P2 printed, (163)(e)):
  HUG SEEN (HUG1s - BARE 99 % above 0 AND point >= +.006); NO SPLIT (each cell's 95 % above 0); HUG BEATS MR (HUG1s - FLAT1 paired 99 %); HUG BEATS MR2 (HUG1s - MR2 paired 99 %);
  the same words on HUG1 (rint) beside: RINT-SENSITIVE if any changes; CLIP-SENSITIVE as filed. Beside: HUG1s - FLATS, HUGW1 - FLAT1 (paired, 99 %).
Commands: items (reader-free checks: hosts, hug placement, paint bridges; STOP on a miss) | bridge (scorer vs MR2 gate (a)'s saved scores, s131 + s121, (iii)'s hosts)
          | smoke (N hosts, s131, prints only 'smoke ok') | run (HUG_READERS) | recheck (s131 alone) | lines (the one reading). CPU: nice 17, 4 threads; no GPU."""
import argparse, json, os, sys, time
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE)
sys.path[:0] = [HERE, f'{LB}/surface', f'{LB}/mr2', f'{LB}/mr', f'{LB}/plant3', f'{LB}/tratio2', f'{LB}/tratio', f'{LB}/tplant', f'{LB}/efree']
import mr2 as M2
import surface as SU, tr2 as T2, prep_hug as PH
M, P3, T, TR, E, np, cv2, YC, cg5, FI = M2.M, M2.P3, M2.T, M2.TR, M2.E, M2.np, M2.cv2, M2.YC, M2.cg5, M2.FI
OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_HUG.txt'; PRE = SU.PRE
PINS = {SU.__file__: '74212e2e51cbc7dbca19f6d3c9b78bc0', M2.__file__: '0833a5ea7e3aad02f366beca9d48a708', PH.__file__: '558ee14788e4eef872d05c64b7407fbb', SU.GH: SU.GH_MD5, SU.RW: SU.RW_MD5, SU.TW: SU.TW_MD5,
        f'{HERE}/PF0_HUG.md': '3599f1e8af12a317c4cca57ff72fe9de', f'{HERE}/PF0_HUG_ADD1.md': '9f74f38d48ac35fc3c8c9d763f377396', SU.R163: SU.R163_MD5, SU.R164: SU.R164_MD5, SU.R165: SU.R165_MD5,
        f'{PRE}/FILED_SURFACE3_EXT.md': None}
R_PF0, R_PF0_MD5 = f'{PRE}/FILED_HUG_PF0_EXT.md', 'af0c28a129fe229f4df3f722ed7dbe4e'          # the test rules: PF0_HUG YES with HUG1s deciding, FLATS beside, the meter cross-fitted
SP_PATH, SP_MD5, SP_FN = f'{LB}/surface/hugpaint.py', '276eb3e26bc4b199a5daeac5bbaa628c', 'delta'          # (167)(b) / (168)(a): lab surface's ONE shared sub-layer painter (the checker CHECKED), pinned when posted; delta(Xc, Kc, w, s, c, rho, prof, offs, mode='sub')
PL_ARMS, SM_ARMS = ('FLAT1', 'MR2', 'HUG1', 'HUGW1'), ('HUG1s', 'FLATS'); ARMS = PL_ARMS + SM_ARMS; VER = ('BARE',) + ARMS + ('REAL',); DEC = 'HUG1s'; CELLS, ALL8 = P3.CELLS, P3.ALL8
CLIPMAX, POINT_BAR, INTACT, MR2GATE = .01, .006, .025, .0149
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    for f, m in PINS.items(): m is None or E.md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}')
    E.md5f(R_PF0) == R_PF0_MD5 or stop('the test rules is not af0c28a1')
    M2.pins(); T2.pins()
def ruled(): (R_PF0_MD5 and os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5) or stop('the judge\'s test rules on PF0_HUG is not pinned')
_SP = []
def painter():
    if not _SP:
        (SP_MD5 and os.path.exists(SP_PATH) and E.md5f(SP_PATH) == SP_MD5) or os.environ.get('HUG_DRY_UNPINNED') == '1' or stop('the shared sub-layer painter is not pinned')
        SP_MD5 or print(f'DRY ONLY: painter {SP_PATH} UNPINNED ({E.md5f(SP_PATH)}); nothing made with it is filed', flush=True)
        import importlib.util as IU; sp = IU.spec_from_file_location('hugpaint', SP_PATH); mod = IU.module_from_spec(sp); sp.loader.exec_module(mod); _SP.append(getattr(mod, SP_FN))
    return _SP[0]
def host_canvas(V, p, k, s):
    """Plants.edits' own canvas, w and rho0 (the bare host's relief against the CORE mean, SIG 2, full h), recomputed the same way"""
    H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32)
    din = cv2.distanceTransform(np.pad(Kc, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; rho0, _ = SU.relief(Xc, din > 4, int(round(s)), 2., False); return (y0, y1, x0, x1), Xc, Kc, w, rho0
def all_edits(plants, V, p, k, s):
    """Plants.edits (FLAT1, MR2, HUG1, HUGW1, ...) + the painter's HUG1s (rho0) and FLATS (rho0 = 0), same w, rendered as Plants (plant3.render on w > 0); None if Plants refuses"""
    ev = plants.edits(V, p, k, s)
    if ev is None: return None
    (y0, y1, x0, x1), Xc, Kc, w, rho0 = host_canvas(V, p, k, s); f = painter(); sel = w > 0
    for nm, rh in (('HUG1s', rho0), ('FLATS', np.zeros_like(rho0))):
        D = np.asarray(f(Xc, Kc, w, s, 1., rh, SU.HUG_S, SU.OFFS, mode='sub'), np.float32); ii, jj, val, *_ = P3.render(Xc, D, sel); ev[nm] = (y0 + ii, x0 + jj, val)
    return ev
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_HUG.txt does not name this code {me}'); return me
# ---------------------------------------------------------------- letters and hosts
def letters():
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); np.array_equal(sel, np.load(SU.RW)['ok']) or stop('letters differ from RW.npz ok')
    ix = np.flatnonzero(sel); GHm = json.load(open(SU.GH))['place_half']; place = np.array([str(z['place'][q]) for q in ix]); all(p in GHm for p in place) or stop('a place is not in GHALVES')
    return z, K, ix, place, np.array([GHm[p] for p in place])
def regions_at(p, k, H):
    """the scored regions at site p (tplant.canvas / plane_masks, as tplant.versions builds info['regions']); Placement if the asserts refuse"""
    (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, H); _, RG, _ = T.plane_masks(Kc, Wq); return {r: (y0 + np.nonzero(M_)[0], x0 + np.nonzero(M_)[1]) for r, M_ in RG.items()}
def site(V, z, K, q):
    """-> (NEAR 1 or None, own, s, k, why)"""
    H = V.shape[1]; k = K[q]; s = float(z['surf'][q]); own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
    nc = [p for p in near if not TR.regions(k, p, H)[2]]
    if not nc: return None, own, s, k, 'no NEAR not cut'
    if not P3.eligible(s): return None, own, s, k, 'round(s) + 4 > 16'
    try: T.in_tile(nc[0], k, H)
    except T.Placement: return None, own, s, k, 'NEAR 1 placement'
    return nc[0], own, s, k, ''
def real_ok(own, k, H):
    try: T.in_tile(own, k, H); return True
    except T.Placement: return False
# ---------------------------------------------------------------- reader-free checks
def hug_check(V, p, k, s, ev):
    """every changed voxel at its allowed layers: FLAT1 / MR2 at round(s) + o; HUG1 at round(s) + rint(rho0) + {1, 2}; HUGW1 at round(s) + rint(rho0) + o (per pixel). -> (violations per arm, moved share of K px, clip share per arm)"""
    (y0, y1, x0, x1), Xc, Kc, w, rho0 = host_canvas(V, p, k, s); r = int(round(s)); dz = np.rint(rho0).astype(int); fz = np.floor(rho0).astype(int)
    allowed = {'HUG1s': lambda yy, xx: [r + fz[yy, xx] + o for o in (1, 2, 3)], 'FLATS': lambda yy, xx: [r + o + 0 * yy for o in (1, 2)],'FLAT1': lambda yy, xx: [r + int(o) + 0 * yy for o in SU.OFFS], 'MR2': lambda yy, xx: [r + int(o) + 0 * yy for o in SU.OFFS],
               'HUG1': lambda yy, xx: [r + dz[yy, xx] + o for o in (1, 2)], 'HUGW1': lambda yy, xx: [r + dz[yy, xx] + int(o) for o in SU.OFFS]}
    viol, clip = {}, {}
    for a in ARMS:
        wy, wx, val = ev[a]; orig = np.asarray(V[:, wy, wx]); ch = val != orig; ok = np.zeros_like(ch); yy, xx = wy - y0, wx - x0
        for zl in allowed[a](yy, xx): m_ = (zl >= 0) & (zl < 17); ok[zl[m_], np.flatnonzero(m_)] = True
        viol[a] = int((ch & ~ok).sum()); clip[a] = float(((val == 0) | (val == 255))[ch].mean()) if ch.any() else 0.
    core = w >= 1; mass = {}
    for a in ('HUG1', 'HUG1s', 'FLATS'):
        wy, wx, val = ev[a]; add = (val.astype(np.float64) - np.asarray(V[:, wy, wx], np.float64)).sum(0); mass[a] = float(add[core[wy - y0, wx - x0]].mean())
    return viol, float((dz[Kc] != 0).mean()), clip, mass
def items(a):
    pins(); z, K, ix, place, half = letters(); P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(z['w'][q])] for q in ix]); PH.windows(P); plants = SU.Plants(); t0 = time.time()
    n = len(ix); NEAR = np.full((n, 2), -1); OWN = np.array([tuple(int(v) for v in z['own'][q]) for q in ix]); use = np.zeros(n, bool); rok = np.zeros(n, bool); why = [''] * n
    nrint, brint = 0, 0; VI = {a: np.zeros(n, int) for a in ARMS}; CLp = {a: np.full(n, np.nan) for a in ARMS}; MOV = np.full(n, np.nan); MS = {a: np.full(n, np.nan) for a in ('HUG1', 'HUG1s', 'FLATS')}
    for i, q in enumerate(ix):
        V = P.sv[int(z['w'][q])]; p, own, s, k, why[i] = site(V, z, K, q); rok[i] = real_ok(own, k, V.shape[1])
        if p is None: continue
        ev = all_edits(plants, V, p, k, s)
        if ev is None: why[i] = 'Plants refused'; continue
        use[i] = True; NEAR[i] = p; v_, MOV[i], c_, ms = hug_check(V, p, k, s, ev)
        if nrint < 40:          # the painter's 'rint' mode must equal surface.py's CHECKED HUG1 (hug_delta) byte for byte
            (y0, y1, x0, x1), Xc, Kc, w, rho0 = host_canvas(V, p, k, s); D = np.asarray(painter()(Xc, Kc, w, s, 1., rho0, SU.HUG_S, SU.OFFS, mode='rint'), np.float32); ii, jj, val, *_ = P3.render(Xc, D, w > 0)
            nrint += 1; brint += 0 if all(np.array_equal(u, v) for u, v in zip((y0 + ii, x0 + jj, val), ev['HUG1'])) else 1
        for a_ in ARMS: VI[a_][i] = v_[a_]; CLp[a_][i] = c_[a_]
        for a_ in MS: MS[a_][i] = ms[a_]
    from collections import Counter
    print(f'HUG items: {n} letters, {len(set(place))} places; usable hosts {int(use.sum())} ({len(set(place[use]))} places; P1 {int((use & (half == 1)).sum())}, P2 {int((use & (half == 2)).sum())}); REAL scorable {int((use & rok).sum())}; '
          f'not usable: {dict(Counter(w_ for w_ in why if w_))}; {time.time() - t0:.0f} s', flush=True)
    print('  HUG PLACEMENT (changed voxels outside their allowed layers; must be 0): ' + ', '.join(f'{a_} {int(VI[a_].sum())}' for a_ in ARMS))
    print(f'  PAINTER BRIDGE: the shared painter in rint mode == surface.py\'s HUG1 (hug_delta), byte for byte, on {nrint} hosts: {nrint - brint} equal')
    print(f'  relief on NEAR 1 (SIG 2, full h, rint): share of K px whose layer moves: mean {np.nanmean(MOV):.3f}, median {np.nanmedian(MOV):.3f}')
    rel = {a_: np.nanmean(MS[a_]) / np.nanmean(MS['HUG1']) - 1 for a_ in ('HUG1s', 'FLATS')}
    print(f'  MASS (grey added per core px, summed over layers, mean over hosts): HUG1 {np.nanmean(MS["HUG1"]):.3f}, HUG1s {np.nanmean(MS["HUG1s"]):.3f}, FLATS {np.nanmean(MS["FLATS"]):.3f}; relative to HUG1 '
          + ', '.join(f'{a_} {v:+.3%}' for a_, v in rel.items()) + ' (must be within 5 %)')
    any(abs(v) > .05 for v in rel.values()) and print('  MASS CHECK MISSED')
    for a_ in ARMS: print(f'  edited voxels at 0 / 255, {a_}: mean {np.nanmean(CLp[a_]):.4%}; hosts over 1 %: {int((CLp[a_] > CLIPMAX).sum())}')
    fail = [a_ for a_ in ARMS if VI[a_].sum()] + (['mass'] if any(abs(v) > .05 for v in rel.values()) else []) + (['painter rint bridge'] if brint else [])
    # paint bridges: on 20 of (iii)'s eligible TPLANT hosts, Plants' FLAT1 / MR2 edits equal mr.py's MR_1 and mr2.py's MR2_1 byte for byte
    zt, H_ = T.load_items(); _, Kt = E.load_props(type('A', (), dict(out=M2.EF))); GF, GM = M2.gains(); nb, bad = 0, 0
    for h in [h for h in H_ if P3.eligible(h['s'])][:20]:
        V = P.sv[h['hw']]; k = Kt[h['q']]; ev2, _, _, _ = M2.versions_mr2(V, h, k, GF, GM); ep = plants.edits(V, h['at'], k, h['s']); nb += 1
        for x_, y_ in (('FLAT1', 'MR_1'), ('MR2', 'MR2_1')): bad += 0 if all(np.array_equal(u, v) for u, v in zip(ep[x_], ev2[y_])) else 1
    print(f'  PAINT BRIDGES on {nb} TPLANT hosts: Plants FLAT1 == mr.py MR_1 and Plants MR2 == mr2.py MR2_1, byte for byte: {2 * nb - bad} of {2 * nb} equal'); bad and fail.append('paint bridge')
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/HUG_ITEMS.npz' if SP_MD5 else f'{OUT}/HUG_ITEMS_DRY.npz'
    np.savez(f, ix=ix, place=place, half=half, use=use, rok=rok, near=NEAR, own=OWN, mov=MOV, clip=np.stack([CLp[a_] for a_ in ARMS]), meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), fail=fail, why=why)))
    print(f'saved {f} md5 {E.md5f(f)}; peak {YC.foot()}', flush=True); fail and stop(f'CHECK FAILED: {fail}'); print('ITEMS CHECKS PASSED.')
def load_items():
    zi = np.load(f'{OUT}/HUG_ITEMS.npz'); m = json.loads(str(zi['meta'])); m['code'] == E.md5f(os.path.abspath(__file__)) or stop('HUG_ITEMS of other code'); m['fail'] and stop('items check failed'); return zi
# ---------------------------------------------------------------- scoring (tplant.score_regions, unchanged)
def wstate(px, torch, P, m, nm, w, cache_file):
    D_ = type('D', (), dict(V=staticmethod(lambda n_: P.sv[P.names.index(n_)]), P=staticmethod(lambda n_: P.pap[P.names.index(n_)])))
    st = px.norm_stats(D_, [P.names[w]], {})[0]; c = np.load(cache_file(nm, w)); np.allclose(c['st'], st) or stop('cache of another normalisation')
    S = [(torch.from_numpy(c['mu'][k_]), torch.from_numpy(c['var'][k_])) for k_ in (0, 1)]; V = np.asarray(P.sv[w]); G = FI.stem_map(m, FI.prep(V, st), S); return V, st, S, G, c['sb']
def score_at(px, m, V, st, S, G, sb, p, k, e):
    H = V.shape[1]; return T.score_regions(px, m, V, st, S, G, sb, T.tile_at(dict(at=p), k, H), e, regions_at(p, k, H))[0]
def score_reader(px, torch, P, m, nm, z, K, zi, plants, only=None):
    ix = zi['ix']; use = zi['use']; rok = zi['rok']; X = np.full((len(VER), len(ix)), np.nan); todo = np.flatnonzero(use) if only is None else only
    for w in sorted(set(int(z['w'][ix[i]]) for i in todo)):
        V, st, S, G, sb = wstate(px, torch, P, m, nm, w, PH.cache_file)
        for i in [i for i in todo if int(z['w'][ix[i]]) == w]:
            q = ix[i]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); ev = all_edits(plants, V, p, k, s); ev is None and stop('Plants refused a usable host')
            X[0, i] = score_at(px, m, V, st, S, G, sb, p, k, None)
            for a_ in ARMS: X[VER.index(a_), i] = score_at(px, m, V, st, S, G, sb, p, k, ev[a_])
            if rok[i]: X[VER.index('REAL'), i] = score_at(px, m, V, st, S, G, sb, tuple(int(v) for v in zi['own'][i]), k, None)
        del G
    return X
def setup(names):
    px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); nms, load = T.readers(px, a2, torch, names); return px, torch, P, nms, load
def bridge(a):
    """the scorer: on 10 of (iii)'s eligible TPLANT hosts, BARE / Plants FLAT1 / Plants MR2 scored here == MR2 gate (a)'s saved BARE / MR_1 / MR2_1 (s131, s121), exactly"""
    pins(); px, torch, P, nms, load = setup([CELLS[0][0], CELLS[1][0]]); plants = SU.Plants(); zt, H_ = T.load_items(); _, Kt = E.load_props(type('A', (), dict(out=M2.EF))); T.assert_split(P, sorted(set(int(x) for x in zt['hw'])))
    el = [i for i, h in enumerate(H_) if P3.eligible(h['s'])][:10]; worst = 0.
    for nm in nms:
        m = load(nm); sv = np.load(f'{M2.OUT}/MR2__{nm}.npz')['X']
        for w in sorted(set(H_[i]['hw'] for i in el)):
            V, st, S, G, sb = wstate(px, torch, P, m, nm, w, T.cache_file)
            for i in [i for i in el if H_[i]['hw'] == w]:
                h = H_[i]; k = Kt[h['q']]; ep = plants.edits(V, h['at'], k, h['s'])
                for e, v2 in ((None, 'BARE'), (ep['FLAT1'], 'MR_1'), (ep['MR2'], 'MR2_1')): worst = max(worst, abs(score_at(px, m, V, st, S, G, sb, h['at'], k, e) - sv[M2.VER.index(v2), i]))
            del G
    txt = f'SCORER BRIDGE: {len(el)} TPLANT hosts x 3 versions x {nms}: largest |d| vs MR2 gate (a)\'s saved scores {worst:.3g} -> {"EXACT" if worst == 0 else "STOP"}'
    print(txt, flush=True); os.makedirs(OUT, exist_ok=True); open(f'{OUT}/BRIDGE.txt', 'w').write(txt + f'\ncode {E.md5f(os.path.abspath(__file__))}\n'); worst == 0 or stop('scorer bridge failed')
def smoke(a):
    pins(); zi = load_items(); z, K, *_ = letters(); px, torch, P, nms, load = setup([CELLS[0][0]]); plants = SU.Plants(); n = int(os.environ.get('HUG_SMOKE', '6'))
    X = score_reader(px, torch, P, load(nms[0]), nms[0], z, K, zi, plants, only=np.flatnonzero(zi['use'])[:n]); print(f'smoke ok: {n} hosts x {len(VER)} versions, finite {int(np.isfinite(X).sum())} (no score printed)', flush=True)
def run(a):
    me = checked(); pins(); ruled(); zi = load_items(); z, K, *_ = letters(); rd = [n for n in ALL8 if n.split('__')[-1][1:] in os.environ['HUG_READERS'].split(',')]; px, torch, P, nms, load = setup(rd); plants = SU.Plants()
    for nm in nms:
        f = f'{OUT}/HUG__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        t = time.time(); X = score_reader(px, torch, P, load(nm), nm, z, K, zi, plants)
        np.savez(f + '.tmp.npz', X=X, meta=json.dumps(dict(reader=nm, code=me, items=E.md5f(f'{OUT}/HUG_ITEMS.npz'), sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {time.time() - t:.0f} s, peak {YC.foot()} (scores not printed)', flush=True)
def recheck(a):
    checked(); pins(); zi = load_items(); z, K, *_ = letters(); px, torch, P, nms, load = setup([CELLS[0][0]]); plants = SU.Plants()
    f = f'{OUT}/HUG__{nms[0]}.npz'; sv = np.load(f)['X']; X = score_reader(px, torch, P, load(nms[0]), nms[0], z, K, zi, plants); d = np.abs(X - sv); fin = np.array_equal(np.isfinite(X), np.isfinite(sv)); nd = int((d[np.isfinite(d)] > 0).sum())
    txt = f'RECHECK {nms[0]} alone, all {len(VER)} versions: largest difference {np.nanmax(d):.3g}; {nd} of {int(np.isfinite(d).sum())} scores differ; same scores present: {fin} -> {"EXACT" if nd == 0 and fin else "STOP"}'
    print(txt, flush=True); open(f'{OUT}/RECHECK.txt', 'w').write(txt + f'\nsaved scores md5 {E.md5f(f)}\n')
# ---------------------------------------------------------------- the one reading
def lines(a):
    me = checked(); pins(); ruled(); import proof3d as Q; zi = load_items(); os.path.exists(f'{OUT}/LINES_READ') and stop('read once already')
    rc = open(f'{OUT}/RECHECK.txt').read() if os.path.exists(f'{OUT}/RECHECK.txt') else ''; 'EXACT' in rc or stop('alone re-score missing or not exact'); f'saved scores md5 {E.md5f(f"{OUT}/HUG__{CELLS[0][0]}.npz")}' in rc or stop('RECHECK.txt of another file')
    'EXACT' in open(f'{OUT}/BRIDGE.txt').read() or stop('scorer bridge not exact')
    itm = E.md5f(f'{OUT}/HUG_ITEMS.npz'); MT = {n: json.loads(str(np.load(f'{OUT}/HUG__{n}.npz')['meta'])) for n in ALL8}; all(m['items'] == itm and m['code'] == me for m in MT.values()) or stop('scores of other items / code')
    open(f'{OUT}/LINES_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    X = {n: np.load(f'{OUT}/HUG__{n}.npz')['X'] for n in ALL8}; place, half, use, rok = zi['place'], zi['half'], zi['use'].astype(bool), zi['rok'].astype(bool); CL = zi['clip']
    keep = use & np.all([np.isfinite(X[n][:VER.index('REAL')]).all(0) for n in ALL8], 0); over = {a_: CL[j] > CLIPMAX for j, a_ in enumerate(ARMS)}
    def est_of(x, kp, lv):
        pl = place[kp]; x = x[:, kp]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl); kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1)
        d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); return Q.est(n, {'R': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]}, lv=lv)
    dl = lambda v, who=ALL8: np.stack([X[n][VER.index(v)] - X[n][0] for n in who])
    ln = lambda e: f'{e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}] ({e[2]:.1f} eff.)'
    def words(kp, tag, A=DEC):
        e = est_of(dl(A), kp, .995); seen = 'HUG SEEN' if e[0] - e[1] > 0 and e[0] >= POINT_BAR else ('SEEN BUT UNDER +.006' if e[0] - e[1] > 0 else 'NOT SEEN')
        ec = [est_of(dl(A, CELLS[c]), kp, .975) for c in (0, 1)]; sp = 'NO SPLIT' if all(x[0] - x[1] > 0 for x in ec) else 'SPLIT (' + ', '.join(f'cell {("1B", "1A")[c]} {"above 0" if ec[c][0] - ec[c][1] > 0 else "not above 0"}' for c in (0, 1)) + ')'
        out = [f'{A} - BARE {ln(e)} -> {seen}', f'cells (95 %): 1B {ln(ec[0])}, 1A {ln(ec[1])} -> {sp}']
        for y in ('FLAT1', 'MR2'):
            b = est_of(dl(A) - dl(y), kp, .995); nmy = 'MR' if y == 'FLAT1' else 'MR2'
            out.append(f'{A} - {y} (paired) {ln(b)} -> ' + (f'HUG BEATS {nmy}' if b[0] - b[1] > 0 else f'{nmy} BEATS HUG' if b[0] + b[1] < 0 else 'NO DIFFERENCE SHOWN'))
        print(f'  [{tag}] ' + ' | '.join(out), flush=True); return [o.split('-> ')[-1] for o in out]
    print(f'lab hug (A) READERS: {int(keep.sum())} hosts (NEAR 1 of TR2 (i) letters), {len(set(place[keep]))} places; P1 {int((keep & (half == 1)).sum())} / P2 {int((keep & (half == 2)).sum())}; 8 readers as seeds; mode W on K; proof3d.est, places resampled')
    print(f'  controls: {rc.splitlines()[0]}; {open(f"{OUT}/BRIDGE.txt").read().splitlines()[0]}')
    W0 = words(keep, 'POOLED, DECIDING, HUG1s'); clipped = keep & np.any([over[a_] for a_ in (DEC, 'FLAT1', 'MR2')], 0); W1 = words(keep & ~clipped, f'HUG1s pooled without {int(clipped.sum())} hosts > 1 % at 0 / 255')
    W2 = words(keep, 'HUG1 (rint), beside', 'HUG1')
    print('  WORDS (HUG1s): ' + '; '.join(W0) + ('' if W0 == W1 else '  [CLIP-SENSITIVE: ' + '; '.join(W1) + ']') + ('' if W0 == W2 else '  [RINT-SENSITIVE: HUG1 reads ' + '; '.join(W2) + ']'))
    for hf in (1, 2): words(keep & (half == hf), f'P{hf} (no word)')
    kr = keep & np.all([np.isfinite(X[n][VER.index('REAL')]) for n in ALL8], 0); er = est_of(dl('REAL'), kr, .995)
    print(f'  beside (99 %): REAL - BARE (own site vs NEAR 1, {int(kr.sum())} hosts) {ln(er)}; constants: real faint INTACT +{INTACT} (EDIT-FREE), MR2 gate (a) +{MR2GATE}')
    for a_ in ARMS:
        e = est_of(dl(a_), keep, .995); e2 = est_of(dl(a_), kr, .995); print(f'  beside: {a_} - BARE {ln(e)}; share of REAL - BARE on the {int(kr.sum())} REAL hosts {e2[0] / er[0]:+.2f}; P1 {ln(est_of(dl(a_), keep & (half == 1), .995))}; P2 {ln(est_of(dl(a_), keep & (half == 2), .995))}')
    for x_, y_ in (('HUG1s', 'FLATS'), ('HUGW1', 'FLAT1'), ('HUG1s', 'HUG1'), ('FLATS', 'FLAT1'), ('MR2', 'FLAT1')): print(f'  beside: {x_} - {y_} (paired) {ln(est_of(dl(x_) - dl(y_), keep, .995))}')
    for c in (0, 1): print(f'  cell {("1B", "1A")[c]} alone (95 %): ' + '; '.join(f'{v} - BARE {ln(est_of(dl(v, CELLS[c]), keep if v != "REAL" else kr, .975))}' for v in ARMS + ('REAL',)))
    print('  each reader (mean over hosts): ' + ' | '.join(f'{n.split("__")[-1]}: ' + ' '.join(f'{v} {np.nanmean(dl(v, [n])[0, keep if v != "REAL" else kr]):+.4f}' for v in ARMS + ('REAL',)) for n in ALL8))
    print(f'  code {me}; one reading ({open(f"{OUT}/LINES_READ").read().strip()})')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['items', 'bridge', 'smoke', 'run', 'recheck', 'lines']); a = p.parse_args(); dict(items=items, bridge=bridge, smoke=smoke, run=run, recheck=recheck, lines=lines)[a.cmd](a)
