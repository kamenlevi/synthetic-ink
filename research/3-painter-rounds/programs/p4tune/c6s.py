"""
THE DIAL, apply(ink, T, mode), run right AFTER the host remap and BEFORE pool0 (mirror: a pass-through wrapper around mbuild.remap_m; tonight's cell: called after train3p4f.remap in this file's copy of its lines):
  mode 'flat'  ((268) 1 identity): for every route B faint item i, D[i] -> flat(D[i]) on its own outline and halo; outline, halo, label, host, ids unchanged.
  FLAT is TWO-ZONE: the item's per-layer mean column over its own K, and over its halo minus K. The delta enters FE3 twice: (a) gate4.Ink.use rescales e to a drawn real-ink level t by level(i, e) = mean over
  K & M of (q0 @ e) / iqr[w] (arm 'S', kind[0] = 1), and (b) fe3's k = F x mean over m of the column sums of E / KREF_H. Both are linear means over K-columns and over all M-columns, so the two-zone flat keeps both.
  K-MATCH (v4, (269) Q2): see kmatch(): each C6S item's e is scaled after the level rescale so that its outline / delta SHAPE factor S / level_raw equals its route B item's (level_raw without the host iqr).
  So k = (route B item's k shape) x the host law (k ~ iqr of the host painted on) for view a AND view b. (v3 matched the old host's iqr too, which left view b's iqr ratio mixing old / new hosts: skeptic 00:1x.)
  K-PRESERVING (v2): on a NEW outline the halo-zone column is scaled by g so that the full-halo mean column sum equals the route B item's own (so (b) keeps the item's k for every uncut halo); g = 1 on its own outline
  (|g - 1| < 1e-9 -> 1.0, its float residue), g >= 0. LIMIT: view b's partner halo can be cut by the tile edge after the move; that partial mean is not kept (the (268) 1 identity shows it on view b only).
  mode 'c6s'   : for item i = T.rb[t]: lab[i] = T.lab[t] (P4B outline labelled on its P4B host by main4so.Ink's lines), M[i] = T.Mp[t] (the P4B halo), K[i] = packbits(lab == 1) (= T >= 128, the outline level() reads),
                 D[i] = two-zone flat of route B D[i] laid on the NEW outline / halo,
                 w[i] = T.host[t], I[i, 7:9] = (T.ty, T.tx), I[i, 2] = 10**6 + T.src[t] (so ids keep two route B items that share one P4B outline from pairing); iqr gets T's host windows (asserted equal where shared).
                 Kept (route B's): t[i] (the depth draw), I[:, 0] (bins), sc, every rng: ink.use()'s draws never read D, M or lab, so the stream stays aligned.
CHECK (one variant per run, so one world in memory): train3p4fm 90eac3cc build() for ARM:SEED on --cell P4A (the mirror), or train3p4f dc2cce03's lines for --cell tonight. Variants: ref | flat | c6s.
  Per run, over batches k < K: slot md5s (x and y, as check_p4n) -> identity is ref == flat, compared by compare(); audit_p4t c64e7381's draw / summary (G5, G6 q_frag, G8, quartiles, paint share);
  G6 by BASICS' real definition ((265) 4): basics.real's lines on the paint: d_K_other_ink finite iff the window label (the paint pool's labels as built, BEFORE (255f) strict) has a px > 0 outside dilate(K, 5)
    inside K's bbox +- 24 px clipped to the window (K placed at the item's tile in its host window);
  probe (pass-through wrappers): k-strength sE = mean over m of the column sums of E per painted view (k = F x sE / KREF_H), and ink.use calls per accepted pair (partner-fit acceptance);
  crop audit ((255f) as audit_p4f 939154c2): every pair's (ea | eb) & dil((T >= 64) | ~P, 8)[tile] == 0, every host a kit window of the training half; c6s: every C6S item's labels off that BD as well.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); NX = 'LABS/first_painters/code/proxy4/next'; MR = 'LABS/p4mirror/code'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{HERE}/audit_p4t.py': 'c64e7381051fd8bc0768ec492a720f51', f'{NX}/train3p4f.py': 'dc2cce0382a953c206605679209bc3e9', f'{NX}/train3arms15.py': 'ebc6a6be7d5ffe8c0af8f39e4d5925c3'}
FM_MD5 = '90eac3cc63b530ce6b7e972fc022aced'      # train3p4fm.py as lab p4mirror exposed build() (22:5x); re-pinned to the frozen, the checker-checked md5 before any filed check
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
sys.path[:0] = [HERE, NX]
import numpy as np, cv2
h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
def slots(b): return [(h(b[0][j]), h(b[1][j])) for j in range(len(b[0]))]
def flat(D, K0, M0, K1, M1):
    """TWO-ZONE flat delta: route B item's mean column over its own K (inside its halo M0) and over M0 - K0, laid on the new halo M1 by K1 (columns in halo order)"""
    D = np.asarray(D, np.float64); k0 = K0[M0]; ck, co = D[:, k0].mean(1), (D[:, ~k0].mean(1) if (~k0).any() else D[:, k0].mean(1)); k1 = K1[M1]; nK, nO = int(k1.sum()), int((~k1).sum())
    S0 = D.sum(0).mean(); sk, so = ck.sum(), co.sum(); g = (S0 * (nK + nO) - nK * sk) / (nO * so) if nO and so != 0 else 1.0      # k-preserving halo scale: full-halo mean column sum = the route B item's own
    g = 1.0 if abs(g - 1) < 1e-9 else max(float(g), 0.0); FLAT_G.append(g)                                                                # on its own outline g = 1 exactly in exact arithmetic
    O = np.empty((D.shape[0], nK + nO), np.float64); O[:, k1] = ck[:, None]; O[:, ~k1] = (g * co)[:, None]; return O
FLAT_G = []
KMATCH = True; KM_A = []
def kmatch(ink, OLD):
    """(269) Q2's fix, v3: a per-item scalar a on e AFTER gate4.Ink.use's level rescale (a scalar on D would cancel in that rescale), so each C6S item's k equals its route B item's k on that item's own
    T1R0 host: a = [S(e_old) / level_old] / [S(e_new) / level_new], S = mean over the halo of the column sums, level = mean over K & M of (q0 @ e) / iqr[host] (gate4's line), e_old / e_new = f x mv(D / 128, k)
    with the SAME f, k that use() drew (t cancels; the rescale's clip to [0, 12] is the only path not kept). Wraps ink.use (instance attribute); draws untouched."""
    import importlib; mod = next(importlib.import_module(c.__module__) for c in type(ink).__mro__ if 'use' in c.__dict__ and hasattr(importlib.import_module(c.__module__), 'mv')); mv = mod.mv; q0 = ink.q0; orig = ink.use
    un = lambda q: np.unpackbits(q).reshape(160, 160).astype(bool)
    def lvl(e, K, M, iq): return float((q0 @ e)[K[M]].mean() / iq)
    def use(r, mix, cm):
        i, e, k, f = orig(r, mix, cm)
        if i in OLD and not mix:
            D0, K0, M0, i0 = OLD[i]; eo = f * mv(D0 / 128., k); en = f * mv(np.asarray(ink.D[i]) / 128., k); Kn, Mn = un(ink.K[i]), un(ink.M[i])
            so, sn, lo, ln = eo.sum(0).mean(), en.sum(0).mean(), lvl(eo, K0, M0, 1.0), lvl(en, Kn, Mn, 1.0)      # v4: shape only (no host iqr): each view keeps the paint's own host law, as T1R0
            a = (so / lo) / (sn / ln) if sn != 0 and lo != 0 and ln != 0 else 1.0; KM_A.append(float(a)); e = np.asarray(e) * a
        return i, e, k, f
    ink.use = use
def apply(ink, T, mode):
    """the dial; returns a record. T = np.load(ITEMS_C6S.npz) for 'c6s'"""
    I0 = np.array(ink.I); fz = np.flatnonzero(I0[:, 0] == 0); un = lambda q: np.unpackbits(q).reshape(160, 160).astype(bool)
    if mode == 'flat':
        for i in fz: K0, M0 = un(ink.K[i]), un(ink.M[i]); ink.D[i] = flat(ink.D[i], K0, M0, K0, M0)
        return dict(mode='flat', items=len(fz))
    mode == 'c6s' or sys.exit('REFUSED: mode'); rb = np.asarray(T['rb']); len(rb) == len(fz) and (rb == fz).all() or sys.exit('REFUSED: the C6S table does not cover exactly the route B faint items')
    I = I0.copy(); w = list(ink.w); lab = np.array(ink.lab); TI = json.loads(str(T['iqr'])); iq = dict(ink.iqr); iq0 = dict(ink.iqr); w0 = [ink.w[int(i)] for i in rb]
    D0 = [np.array(ink.D[int(i)]) for i in rb]; K0 = [np.array(ink.K[int(i)]) for i in rb]; M0 = [np.array(ink.M[int(i)]) for i in rb]
    for q, v in TI.items(): (q not in iq or abs(iq[q] - v) < 1e-9) or sys.exit(f'REFUSED: iqr of {q} differs'); iq[q] = v
    for t, i in enumerate(rb):
        M = un(T['Mp'][t]); K1 = T['lab'][t] == 1; ink.D[i] = flat(ink.D[i], un(ink.K[i]), un(ink.M[i]), K1, M); ink.M[i] = np.array(T['Mp'][t]); ink.K[i] = np.packbits(K1); lab[i] = T['lab'][t]; w[i] = str(T['host'][t]); I[i, 7], I[i, 8] = int(T['ty'][t]), int(T['tx'][t]); I[i, 2] = 10 ** 6 + int(T['src'][t])
    OLD = {int(i): (np.array(D0[t_]), un(K0[t_]), un(M0[t_]), float(iq0[w0[t_]])) for t_, i in enumerate(rb)}
    ink.I, ink.w, ink.lab, ink.iqr, ink.al = I, w, lab, iq, None
    if KMATCH: kmatch(ink, OLD)
    return dict(mode='c6s', kmatch='v4 per-item post-rescale shape scalar (269) Q2' if KMATCH else None, halo_scale=dict(q=[float(np.percentile(FLAT_G, x)) for x in (5, 25, 50, 75, 95)], zero=int(sum(x == 0 for x in FLAT_G))), items=len(rb), p4b_outlines=len(set(np.asarray(T['src']).tolist())), host_windows=len(set(str(x) for x in T['host'])), rec=json.loads(str(T['rec'])))
class Probe:
    def __init__(s, X15, ink): s.X, s.ink, s.sE, s.calls, s.n, s.vw = X15, ink, [], 0, 0, []
    def install(s):
        P = s; s._f, s._u = s.X.fe2x, s.ink.use
        def fe2x(B, E, m, s_, K):
            mm = np.asarray(m, bool); v = 'ab'[P.n % 2]; P.n += 1          # duo_fe2 calls fe2x for view a then view b (no other caller at P_FE3 = 0)
            if mm.any() and s_ >= 0: P.sE.append(float(np.asarray(E, np.float64)[:, mm].sum(0).mean())); P.vw.append(v)
            return P._f(B, E, m, s_, K)
        def use(*a, **k): P.calls += 1; return P._u(*a, **k)
        s.X.fe2x = fe2x; s.ink.use = use
    def uninstall(s): s.X.fe2x = s._f; s.ink.use = s._u
class Rec:
    """batch source pass-through: records slot md5s of every at(k)"""
    def __init__(s, z): s.z, s.H = z, []
    def at(s, k): b = s.z.at(k); s.H.append(slots(b)); return b
def g6_real(e, view, ink, WL):
    """basics.real's d_K_other_ink rule on one painted view: K placed in its host window at the item's tile; canvas = K's bbox +- 24 clipped to the window; other = label > 0 outside dilate(K, 5)"""
    K = np.asarray(e['Ka'] if view == 'a' else e['Kb'], bool); i = int(e['i']); w = str(e['w']); L = WL[w]; ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); Hh, Ww = L.shape
    Kw = np.zeros((Hh, Ww), bool); Kw[ty:ty + 160, tx:tx + 160] = K; ys, xs = np.nonzero(Kw); y0, y1, x0, x1 = max(ys.min() - 24, 0), min(ys.max() + 25, Hh), max(xs.min() - 24, 0), min(xs.max() + 25, Ww)
    Kc = Kw[y0:y1, x0:x1]; oth = (L[y0:y1, x0:x1] > 0) & ~cv2.dilate(Kc.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); return bool(oth.any())
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'todo', 'variant', 'out')]; p.add_argument('--cell', required=True, choices=['P4A', 'tonight'])
    p.add_argument('--cfile', default=None); p.add_argument('--afile', default=None); p.add_argument('--items-c6s', default=None); p.add_argument('--k', type=int, default=200); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); a.variant in ('ref', 'flat', 'c6s') or sys.exit('REFUSED: variant')
    (a.variant != 'c6s' or (a.cell == 'P4A' and a.items_c6s)) or sys.exit('REFUSED: c6s runs on the mirror cell with --items-c6s'); T = np.load(a.items_c6s, allow_pickle=False) if a.variant == 'c6s' else None
    import audit_p4t as AU
    _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4f as F; sys.argv = _argv
    P4, X15, T3, A, M, L = F.P4, F.X15, F.T3, F.A, F.M, F.L; arm, s = a.todo.split(':'); s = int(s); c = '0B'; t0 = time.time(); cgx, px, a2, run = A.frozen(); T3.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split))
    REC, WL = {}, {}; _strict = F.strict
    def strict_snap(pp, DP):
        for i, w in enumerate(pp.w): WL[w] = np.array(pp.lab[i])
        return _strict(pp, DP)
    F.strict = strict_snap
    if a.cell == 'P4A':
        sys.path.insert(0, MR); md5f(f'{MR}/train3p4fm.py') == FM_MD5 or sys.exit(f'REFUSED: train3p4fm.py is not {FM_MD5[:8]}'); _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4fm as FM; import mbuild as MB; sys.argv = _argv
        _rm = MB.remap_m
        def remap_hook(ink, hosts, cell): r = _rm(ink, hosts, cell); REC['dial'] = apply(ink, T, a.variant) if a.variant != 'ref' else dict(mode='ref'); return r
        MB.remap_m = remap_hook; a.cell_ = a.cell; z, info = FM.build(a, px, a2, c, s, sp, 'P4A'); ink, Fv, DP, WP = info['ink'], info['F'], info['DP'], info['WP']
        'dial' in REC or sys.exit('REFUSED: the remap hook was not called')
    else:
        D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)
        DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); hr = F.remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
        REC['dial'] = apply(ink, T, a.variant) if a.variant != 'ref' else dict(mode='ref')
        X15.MODE = 'FE3'; X15.F_FE3 = Fv = F.f_fe3(arm, F.CF[0]); pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = F.strict(pp, DP); z = X15.MixB(real, X15.swapped(pp, ink, px, M.ts(c, s)), M.ts(c, s))
    F.strict = _strict; print('built', a.cell, arm, s, a.variant, 'F_FE3', round(Fv, 6), REC['dial'].get('items'), round(time.time() - t0), 's', flush=True)
    pr = Probe(X15, ink); pr.install(); R = Rec(z); rows, share = AU.draw(R, X15, a.k, range(12, 16), 2); pr.uninstall(); S = AU.summary(rows)
    # crop audit and BASICS-real G6, from a second LOG pass over the same batches (pure: at(k) is re-drawn identically; asserted by the slot md5s)
    import items3; cg5 = items3.cg5; BAD = {}; nbad = npairs = 0; g6r = []; again = []
    def bad(w):
        if w not in BAD: BAD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8)
        return BAD[w]
    for k in range(a.k):
        X15.LOG = []; b = z.at(k); E = X15.LOG; X15.LOG = None; again.append(slots(b))
        for e in E:
            i = int(e['i']); w = str(e['w']); w in WP or sys.exit(f'REFUSED: host {w} is not a training-half kit window'); ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); npairs += 1
            nbad += int(((np.asarray(e['ea'], bool) | np.asarray(e['eb'], bool)) & bad(w)[ty:ty + 160, tx:tx + 160]).sum()); g6r += [g6_real(e, 'a', ink, WL), g6_real(e, 'b', ink, WL)]
    again == R.H or sys.exit('REFUSED: the second pass drew different batches')
    item_bad = 0
    if a.variant == 'c6s':
        for t, i in enumerate(np.asarray(T['rb'])): w = str(ink.w[i]); ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); item_bad += int(((np.asarray(ink.lab[i]) != 255) & bad(w)[ty:ty + 160, tx:tx + 160]).sum())
    sE = np.array(pr.sE); O = dict(tool='c6s.py', cell=a.cell, arm=arm, seed=s, variant=a.variant, k=a.k, F_FE3=Fv, dial=REC['dial'], slot_md5=R.H, summary=S, paint_share=share,
             G6_basics_real=dict(v=float(np.mean(g6r)), n=len(g6r), rule='label > 0 (pre-strict paint-pool label) outside dilate(K, 5) in K bbox +- 24 clipped to the window'), G6_qfrag=S['G6'],
             k_strength=dict(n=len(sE), q=[float(np.percentile(sE, x)) for x in (25, 50, 75)], mean=float(sE.mean()), by_view={v: [float(np.percentile(sE[np.array(pr.vw) == v], x)) for x in (25, 50, 75)] for v in 'ab'}), partner=dict(use_calls=pr.calls, pairs=npairs, calls_per_pair=pr.calls / max(npairs, 1)),
             crop_audit=dict(pairs=npairs, pair_bad_px=nbad, item_bad_px=item_bad, PASS=nbad == 0 and item_bad == 0), code={'c6s.py': md5f(os.path.abspath(__file__)), 'train3p4fm.py': FM_MD5 if a.cell == 'P4A' else None} | AU.code() | {os.path.basename(f): m for f, m in PIN.items()},
             items_c6s=md5f(a.items_c6s) if a.items_c6s else None, kmatch_scale=dict(n=len(KM_A), q=[float(np.percentile(KM_A, x)) for x in (5, 25, 50, 75, 95)]) if KM_A else None, sec=time.time() - t0)
    json.dump(O, open(a.out + '.tmp', 'w'), default=str); os.replace(a.out + '.tmp', a.out)
    print('C6S', a.cell, a.variant, 'G5', round(S['G5'], 1), 'G6 q_frag', round(S['G6'], 4), 'G6 real', round(O['G6_basics_real']['v'], 4), 'G8', round(S['G8'], 5), 'share', round(share['share'], 4), 'sE q', [round(x, 3) for x in O['k_strength']['q']],
          'calls/pair', round(O['partner']['calls_per_pair'], 2), 'crop', O['crop_audit']['PASS'], a.out, md5f(a.out), flush=True)
