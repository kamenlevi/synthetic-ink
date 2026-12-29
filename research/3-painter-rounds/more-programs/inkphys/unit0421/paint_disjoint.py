"""lab inkphys paint_disjoint.py: task (b), painted v2 (c2off) / v3 (cmb7sc) letters read by lab p4method's DISJOINT recipe on P4A, beside its real P4A rows (T_P4A_J.json 0dbc17c4). Existing crops only: no painter build, no k draw.
Each painted crop is located in its own P4A host window (exact voxel match on px no paint can reach), its paint (px <= 12 from K) is pasted into that window, and the letter goes through methodB.table (NEAR 1-3, D, filed surface, l4) and disjoint.prep_common
(pick NEAR 2 + 3, divisor NEAR 1, basics.real), all imported unchanged. Painted 'component' = K's largest 8-connected piece (other pieces = other ink). Held-out control on the SAME letters, sites and surface: the host BEFORE the paint at the letter's spot (bare; must read 0).
"""
import os, sys, json, time
FH = 'LABS/fe3host'; IK = 'LABS/inkphys'; sys.path.insert(0, FH)
import disjoint as DJ
import numpy as np, cv2
MB, BS, T2, stop, md5f = DJ.MB, DJ.BS, DJ.T2, DJ.stop, DJ.md5f; OUT = f'{IK}/unit0421/out'; SRC = DJ.OUT; DJ.OUT = OUT; cv2.setNumThreads(1); C, NP = 48, 3          # every file DJ writes now lands in this lab's folder
CR = dict(v2=(f'{IK}/out/crops/PAINT_v2c2off_B.npz', '3736f80233ae1a25e99b07dca39de199'), v3=(f'{IK}/out/crops/PAINT_v3cmb7sc_B.npz', '6e81021d5de7d97e7a2025dd8ed23e3c')); JR = {'P4A': '0dbc17c4', 'P4B': '4a189d9f'}
EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); dil = lambda m: cv2.dilate(m.astype(np.uint8), EL).astype(bool); sdout = lambda K: cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def own(K):
    n, c, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); return c == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
def crops(tag): f, m = CR[tag]; md5f(f) == m or stop(f + ' md5'); return np.load(f)
def wins(): W = MB.windows('P4A'); return W, {w['win']: i for i, w in enumerate(W)}
def locate(tag):
    Z = crops(tag); X, K, BR, VA, H = Z['X'], Z['K'], Z['bare'], Z['valid'], Z['host'].astype(str); W, ix = wins(); yx = np.full((len(X), 2), 9999, int); why = dict(not_P4A=0, few_px=0, no_exact_match=0)
    for h in sorted(set(H)):
        if h not in ix: why['not_P4A'] += int((H == h).sum()); continue
        sv = np.asarray(np.load(W[ix[h]]['sv'], mmap_mode='r')); L8 = np.pad(sv[8], 96).astype(np.float32)
        for q in np.flatnonzero(H == h):
            m = VA[q] & (sdout(K[q]) > 12) & ~dil(~BR[q] & VA[q] & (sdout(K[q]) > 3))
            if m.sum() < 300: why['few_px'] += 1; continue
            R = cv2.matchTemplate(L8, X[q][8].astype(np.float32), cv2.TM_SQDIFF, mask=m.astype(np.float32)); _, _, (bx, by), _ = cv2.minMaxLoc(R); y, x = by - 96, bx - 96; P = np.pad(sv, ((0, 0), (96, 96), (96, 96)))[:, by:by + 96, bx:bx + 96] if min(y, x) < 0 or max(y, x) + 96 > sv.shape[1] else sv[:, y:y + 96, x:x + 96]
            if (P[:, m] == X[q][:, m]).mean() > .999: yx[q] = y, x
            else: why['no_exact_match'] += 1
    np.savez(f'{OUT}/LOC_{tag}.npz', yx=yx); print(f'{tag}: located {int((yx[:, 0] < 9999).sum())} of {len(X)}; {why}; {md5f(f"{OUT}/LOC_{tag}.npz")}', flush=True)
class Lazy:
    def __init__(s, n, fn): s.n, s.fn, s.k = n, fn, None
    def __len__(s): return s.n
    def __getitem__(s, i):
        if s.k != i: s.v, s.k = s.fn(int(i)), i
        return s.v
class PView:
    """one 'window' per painted letter = its host window with this letter's paint pasted in (painted=True) or untouched (False)"""
    def __init__(s, tag, V, painted=True, part=(0, 1)):
        Z = crops(tag); X, K, VA, H = Z['X'], Z['K'], Z['valid'], Z['host'].astype(str); yx = np.load(f'{OUT}/LOC_{tag}.npz')['yx']; ix = {n: i for i, n in enumerate(V.names)}; Q = np.flatnonzero(yx[:, 0] < 9999); Q = Q[np.argsort(H[Q], kind='stable')]; Q = np.array_split(Q, part[1])[part[0]]; X = {int(q): X[q] for q in Q}; h = [ix[H[q]] for q in Q]
        s.q, s.names, s.segs, s.w, s.comp = Q, [V.names[i] for i in h], [V.segs[i] for i in h], [V.w[i] for i in h], V.comp; host = Lazy(len(V.names), lambda i: np.asarray(V.sv[i])); nid = [int(V.lab[i].max()) + 1 for i in range(len(V.names))]
        def full(q, m): o = np.zeros((1024 + 192, 1024 + 192), bool); y, x = yx[q] + 96; o[y:y + 96, x:x + 96] = m; return o[96:-96, 96:-96]
        def sv(i):
            a = host[h[i]]
            if not painted: return a
            q = Q[i]; m = full(q, VA[q] & (sdout(K[q]) <= 12)); a = a.copy(); b = np.zeros((17, 1216, 1216), np.uint8); y, x = yx[q] + 96; b[:, y:y + 96, x:x + 96] = X[q]; a[:, m] = b[:, 96:-96, 96:-96][:, m]; return a
        def lab(i): q = Q[i]; a = V.lab[h[i]].copy(); k = own(K[q]); a[full(q, K[q] & ~k & VA[q])] = nid[h[i]] + 1; a[full(q, k & VA[q])] = nid[h[i]]; return a
        s.sv, s.lab, s.t, s.pap = Lazy(len(Q), sv), Lazy(len(Q), lab), [V.t[i] for i in h], [V.pap[i] for i in h]; s.comps = np.array([(i, nid[h[i]]) for i in range(len(Q))])
def prep(tag, i=0, n=1):          # part i of n: letters are independent, so parts only split the list
    MB.pins(True); t = time.time(); px = MB.E.A.frozen()[1]; V = MB.View(MB.windows('P4A'), 'VC'); P = PView(tag, V, part=(i, n)); pt = f'{tag}_{i}'; z, K, Cn, drop = MB.table(px, P); print(f'{tag}: selection {Cn}; tr2 drops {drop}; {time.time() - t:.0f} s', flush=True)
    DJ.prep_common(f'PAINT_{pt}', P, P, z, K, z['l4'], None)
def host(tag):
    """the same letters and sites on the UNTOUCHED host windows (amendment 3): all five site profiles, so the control runs the whole recipe on papyrus without paint"""
    MB.pins(True); t = time.time(); px = MB.E.A.frozen()[1]; V = MB.View(MB.windows('P4A'), 'VC')
    for i in range(NP):
        L, _ = MB.letters(px, PView(tag, V, part=(i, NP))); Z = np.load(f'{OUT}/PREP_PAINT_{tag}_{i}.npz'); z = dict(w=np.array([l['w'] for l in L]), own=np.array([l['own'] for l in L]), near=np.array([(l['near'] + [(-1, -1)] * 3)[:3] for l in L]), D=np.array([l['D'] if l['D'] is not None else (-1, -1) for l in L])); K = [l['k'] for l in L]
        np.array_equal(z['own'], Z['own']) and np.array_equal(z['w'], Z['w']) or stop('letters differ from prep'); a, b = DJ.profiles(PView(tag, V, painted=False, part=(i, NP)), z, K); eq = lambda c: bool(np.array_equal(b[:, c], Z['P64'][:, c], equal_nan=True)); eq(4) or stop('site D touches paint')
        print(f'{tag} part {i}: {len(L)} letters; D equal before / after paint: True; letters whose NEAR 1 / 2 / 3 hold some own paint: {[int((np.nan_to_num(b[:, c]) != np.nan_to_num(Z["P64"][:, c])).any(1).sum()) for c in (1, 2, 3)]}; {time.time() - t:.0f} s', flush=True); np.savez(f'{OUT}/HOST0_{tag}_{i}.npz', P32=a, P64=b)
def ident(n=60):
    """REAL letters through the painted path's one-letter-per-window route: rows must equal T_P4A_J.json exactly"""
    MB.pins(True); px = MB.E.A.frozen()[1]; V = MB.View(MB.windows('P4A'), 'VC'); z0, K0, _ = DJ_table(); R = np.load(f'{SRC}/PREP_P4A.npz'); J = json.load(open(f'{SRC}/T_P4A_J.json'))['basics']; idx = R['idx']; pick = np.random.default_rng(3).choice(len(idx), n, replace=False); cmp_ = [int(idx[i]) for i in pick]
    P = type('P', (), {})(); w = [int(z0['w'][q]) for q in cmp_]; P.names, P.segs, P.w, P.comp = [V.names[i] for i in w], [V.segs[i] for i in w], [V.w[i] for i in w], V.comp; P.sv, P.lab, P.t, P.pap = Lazy(n, lambda i: np.asarray(V.sv[w[i]])), Lazy(n, lambda i: V.lab[w[i]]), [V.t[i] for i in w], [V.pap[i] for i in w]
    P.comps = np.array([(i, int(V.comps[int(z0['j'][q] if 'j' in z0 else -1), 1])) if 'j' in z0 else (i, comp_at(V.lab[w[i]], z0['own'][q], K0[q])) for i, q in enumerate(cmp_)]); z, K, Cn, _ = MB.table(px, P); P32, P64 = DJ.profiles(P, z, K); s = DJ.pick(P32, (2, 3)); got = DJ.ratio(P64, 0, 1, s); bad = 0
    for i, q in zip(range(len(K)), z['w']): r = np.array([np.nan if v is None else v for v in J[int(pick[int(q)])]['depth']], float); bad += not (np.array_equal(np.isnan(r), np.isnan(got[i])) and np.nanmax(np.abs(r - got[i])) < 1e-9)
    print(f'ident: {len(K)} of {n} real letters selected again; rows differing from T_P4A_J: {bad}', flush=True); (bad or len(K) != n) and stop('identity FAIL'); print('ident PASS')
def DJ_table():
    q = np.load(f'{SRC}/TABLE_P4A.npz', allow_pickle=True); return {k[2:]: q[k] for k in q.files if k.startswith('z_')}, [np.unpackbits(np.asarray(p, np.uint8))[:int(np.prod(s))].reshape(s).astype(bool) for p, s in zip(q['Kp'], q['Ks'])], None
def comp_at(lab, o, k): ys, xs = np.nonzero(k); return int(lab[o[0] + ys[0], o[1] + xs[0]])
def wdraw(v, pl, U, idx):
    """difftable.est_draws' estimator on a shared list of place draws: sqrt(n)-weighted place means"""
    v = np.asarray(v, float); ok = np.isfinite(v); g = np.searchsorted(U, np.asarray(pl)[ok]); n = np.bincount(g, minlength=len(U)); pv = np.bincount(g, v[ok], len(U)) / np.maximum(n, 1); s = np.sqrt(n); W = np.zeros((len(idx), len(U))); np.add.at(W, (np.arange(len(idx))[:, None], idx), 1); return float((s * pv).sum() / s.sum()), (W * s * pv).sum(1) / np.maximum((W * s).sum(1), 1e-12), int((n > 0).sum()), int(ok.sum())
def read():
    from scipy.stats import t as td
    f = f'{OUT}/PAINT_DISJOINT.json'; os.path.exists(f) and stop('exists: one reading'); J = {h: json.load(open(f'{SRC}/T_{h}_J.json')) for h in JR}; [md5f(f'{SRC}/T_{h}_J.json').startswith(m) or stop('real rows md5') for h, m in JR.items()]; O = DJ.OFFS; num = lambda x: np.nan if x is None else float(x)
    rows = {f'o{o:+d}': (lambda r, p, j=O.index(o): num(r[p + 'depth'][j])) for o in (1, 2, -1, 0, 3, 4)}; rows['core dose'] = lambda r, p: num(r[p + 'dose']); rows.update({f'edge {BS.BN[j]}': (lambda r, p, j=j: num(r[p + 'edge'][j])) for j in range(9)}); rows['grey s+1 CORE'] = lambda r, p: num(r['grey_core_mean']) if p == '' else np.nan
    PRIM = ('o+1', 'o+2', 'core dose'); real = J['P4A']['basics']; rp = np.array([r['place'] for r in real]); R = dict(code=md5f(os.path.abspath(__file__)), disjoint=md5f(DJ.__file__), T_P4A_J=md5f(f'{SRC}/T_P4A_J.json'), sets={})
    def ci(p, d, G, a=.975): h = float(td.ppf(a, G - 1)) * float(np.std(d, ddof=1)) * np.sqrt(G / (G - 1)); return p, p - h, p + h, h
    s3 = lambda c: f'{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]'
    for tag in ('v2', 'v3'):
        PT = [f'{tag}_{i}' for i in range(NP)]; all(os.path.exists(f'{OUT}/HOST0_{p}.npz') for p in PT) or stop(f'{tag}: a part is missing'); pa = sum([json.load(open(f'{OUT}/T_PAINT_{p}_J.json'))['basics'] for p in PT], []); pp = np.array([r['place'] for r in pa]); U = np.array(sorted(set(rp) | set(pp))); idx = np.random.default_rng(59).integers(0, len(U), (4000, len(U))); z_ = [np.load(f'{OUT}/PREP_PAINT_{p}.npz') for p in PT]; Z = {k: np.concatenate([q_[k] for q_ in z_]) for k in ('s_disjoint', 'P64', 'place')}; of = np.cumsum([0] + [len(q_['surf']) for q_ in z_]); S, sJ = np.concatenate([q_['idx'] + o_ for q_, o_ in zip(z_, of)]), Z['s_disjoint']; h_ = [np.load(f'{OUT}/HOST0_{p}.npz') for p in PT]; P0, Q0 = (np.concatenate([q_[k] for q_ in h_]) for k in ('P64', 'P32')); s0 = DJ.pick(Q0, (2, 3)); s0[~DJ.inside(s0)] = np.nan; hb = DJ.ratio(P0, 0, 1, s0)[S]; pn = DJ.ratio(Z['P64'], 0, 1, sJ)[S]
        print(f'\n===== {tag}: painted {len(pa)} letters, {len(set(pp))} places; real {len(real)}, {len(set(rp))} places (P4A, disjoint recipe on both); 95 % t intervals, places resampled together'); q = {}; ctl = []
        for o in (1, 2, -1, 0, 3, 4): p, d, G, n = wdraw(hb[:, O.index(o)], Z['place'][S], U, idx); c = ci(p, d, G); p2, d2, G2, _ = wdraw((pn - hb)[:, O.index(o)], Z['place'][S], U, idx); q[f'host before paint o{o:+d}'] = c; q[f'true paint o{o:+d}'] = ci(p2, d2, G2); print(f'  control o{o:+d}: same spot BEFORE the paint {s3(c)} | the paint itself (after - before) {s3(ci(p2, d2, G2))}'); o in (1, 2) and ctl.append(abs(c[0]) <= DJ.BAR and c[1] <= 0 <= c[2])
        gate = all(ctl); print(f'  CONTROL (bar {DJ.BAR}, o+1 and o+2, interval includes 0): {"PASS" if gate else "FAIL: NO WORD"}')
        for nm, fn in rows.items():
            a, da, Ga, na = wdraw([fn(r, '') for r in real], rp, U, idx); b, db, Gb, nb = wdraw([fn(r, '') for r in pa], pp, U, idx); G = min(Ga, Gb); D = ci(b - a, db - da, G); D3 = ci(b - a, db - da, G, 1 - .025 / 3); w = '' if nm not in PRIM else 'NO WORD' if not gate else 'PAINTED HIGHER' if D3[1] > 0 else 'PAINTED LOWER' if D3[2] < 0 else 'NOT SHOWN DIFFERENT'
            q[nm] = dict(real=ci(a, da, Ga), painted=ci(b, db, Gb), diff=D, diff_983=D3, word=w, mde80=2.8 * float(np.std(db - da, ddof=1))); print(f'  {nm:14s} real {s3(q[nm]["real"])} | painted {s3(q[nm]["painted"])} | painted - real {s3(D)} {w}')
        R['sets'][tag] = dict(n=len(pa), places=len(set(pp)), control_pass=gate, rows=q)
    b_ = J['P4B']['basics']; bp = np.array([r['place'] for r in b_]); U = np.array(sorted(set(bp))); idx = np.random.default_rng(59).integers(0, len(U), (4000, len(U))); print('\nP4B real rows, UNVALIDATED, NOT A TARGET (the recipe failed its control there); no painted reading against them:'); R['P4B_unvalidated_not_a_target'] = {}
    for nm in PRIM: p, d, G, n = wdraw([rows[nm](r, '') for r in b_], bp, U, idx); R['P4B_unvalidated_not_a_target'][nm] = ci(p, d, G); print(f'  {nm:10s} {s3(ci(p, d, G))}')
    DJ.dump(f, DJ.ser(R))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; os.makedirs(OUT, exist_ok=True)
    locate(a[1]) if a[:1] == ['locate'] else prep(a[1], int(a[2]), NP) if a[:1] == ['prep'] else host(a[1]) if a[:1] == ['host'] else ident() if a == ['ident'] else read() if a == ['read'] else sys.exit(__doc__)
