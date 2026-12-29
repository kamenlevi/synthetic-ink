"""lab bench DIFFERENCE TRANSPLANT (0814): PF0_TRANSPLANT.md. Which part of a real letter's ink signal do frozen real-ink readers use?
Edit only the ink signal: D = letter - Bl (Bl = the bare papyrus under it, a smooth estimate from a bare ring around it). At the bare target
place, R's px become Bt + X, Bt = the target's own smooth estimate (its coarse papyrus is kept; its fine texture is replaced by X's).
Why not target + D: the ring cannot predict fine papyrus texture (on bare made-up sites about 30 grey levels rms against ink of 1-3), so D is
mostly the letter site's own texture, and adding it doubles the host's texture (the dry run's made-up letter: -0.38). So the null D0 (the same
estimator on the letter's bare DONOR place) carries a texture of the same kind, and every reading is a contrast against it.
Readers: 1B RP s131-s134 (RP_SEAL 45164a08), mode W (yard/yard_cause.py score_W + yard/fixin.py; one set of numbers per window, the untouched
window's own; YARD stage 1's window caches are reused; TARGET and TGTINK are re-scored and must equal YARD's saved scores).
Letters: YARD stage 1's 392 H1A same-window 0814 letters (PAIRS_P2 43088090, fold 1; RP 1B never trained on their windows) minus the 16
FZ_SEEN16 letters ((105) 2a). Real letters are refused unless a test rules file naming this study is given ((105) 2c).
Estimator (per layer): normalised Gaussian convolution of the bare RING (6-20 px from the stroke K; papyrus, no ink label, >= 8 px from other
ink labels) on R = the px within 5 px of K; px with ring weight < 1e-3 take 2, 4, 8 x the width. The width is picked on the bare TARGET places
(their own CT under R hidden), from SIGS, by the median rms error; letters are not looked at for it.
Versions at the target place (R := Bt + X; 8 bit, rounded and clipped like main4so):
  TARGET (bare, untouched) | TGTINK (YARD's MOVED, replay) | D | D0 | A_D and A_D0 for each linear ablation A, applied alike to D and D0:
  LOW6 detail under 6.3 px removed (Gaussian, half power at 6.3 px, cut at R) | HIGH6 = X - LOW6 (only that detail) |
  LOW25 detail under 25 px removed (judge's BUMP filter) | SEP X projected onto the letter's mean depth law wL = mean over K of D (rank 1:
  px-by-px depth variation removed) | PAINTZ each px's layer sum of X spread over the layers by the paint's mean depth law (judge items' e) |
  FILL K x X's mean over K per layer (in-plane structure and the rim R minus K removed)
Lines (proof3d.est by place, readers as seeds): INK = D - D0; NULL = D0 - TARGET; A's loss = (D - D0) - (A_D - A_D0).
Score: mean over K of the rank of the smoothed map among the window's blank px (YARD's), at the target place.
Commands
  items OUT  no reader: letters, width, D / D0 / Bt / target error per letter -> OUT/TX_ITEMS.npz (needs --test rules: reads real letters' CT)
  dry OUT    made-up input only, on a judge item's window (1A training; no H1A window, no real letter): estimator recovery of a planted made-up
             letter at bare sites, the ablations' algebra, NULL on bare made-up sites, W path vs a full forward, timing, peak
  run OUT    needs CHECKED_EXT2_TRANSPLANT.txt and --test rules; one reader after another; saves scores, prints only the replay check
  lines OUT  once, after all four readers
CPU only: nice 17, 4 threads, <= 6 GB (the lead tonight); no launch-time taskpolicy -b."""
import argparse, json, os, sys, time, hashlib
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'
sys.path[:0] = [f'{LB}/yard', NX, f'{FA}/code/proxy4']
import numpy as np, cv2
from scipy import ndimage as ndi
import yard_cause as YC
FI, T3, A, cg5, AS = YC.FI, YC.T3, YC.A, YC.cg5, YC.AS
TE = f'{FA}/data/teach'; PACK, SPLIT = f'{FA}/data/cgen5/pack', f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json'
WTS, SEAL, DEV, PAIRS, FZ = f'{TE}/rp_set', f'{TE}/RP_SEAL.json', f'{TE}/away/DEVLIST.json', f'{TE}/away/PAIRS_P2.npz', f'{TE}/FZ_SEEN16.json'
YOUT = f'{LB}/yard/out'; JITEMS = f'{LB}/judge/items'; CHECKED = f'{HERE}/CHECKED_EXT2_TRANSPLANT.txt'
PINS = {SEAL: '45164a0887a10515c2ed91a689d6707f', DEV: '996ed568ca8b5f0dd0bbf4bf7a1e4365', SPLIT: '9a50c243ad3e181ed336c78768dbcb63', PAIRS: '430880904b5ddf7fbf5dec4229f95ae8',
        FZ: 'c0ee6b72dab78f3b587ae1c318e3423b', f'{NX}/proof3d.py': 'fddc56d974d5c896005980e5b3b3e774', f'{NX}/gate4.py': 'f65f8a9f7351662741c9b5b0db5af9b8', f'{FA}/code/proxy4/main4so.py': 'b6b71b14d1dc5dd9dcffcff5b8d74fc3',
        f'{LB}/yard/yard_cause.py': '7cf7de0986bf7f873d6863bbbad3904e', f'{LB}/yard/fixin.py': '72b3efeb156c2e4d2625e540e5568f55', f'{LB}/judge/judge.py': 'd05697833564172ed407b1e3ff955df0'}
T0, RIN, RING, SIGS, MINRING, WMIN = 160, 5, (6, 20), (2., 3., 5., 8.), 200, 1e-3
SIG63 = 6.3 * np.sqrt(np.log(2)) / (2 * np.pi)          # half power at 6.3 px (as judge.py's 25 px -> 3.31)
SIG25 = 25 * np.sqrt(np.log(2)) / (2 * np.pi)
ABL = ('LOW6', 'HIGH6', 'LOW25', 'SEP', 'PAINTZ', 'FILL'); VER = ('TARGET', 'TGTINK', 'D', 'D0') + tuple(f'{x}_{y}' for x in ABL for y in ('D', 'D0'))
def stop(x): sys.exit('REFUSED / STOP: ' + x)
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def pins():
    for f, m in PINS.items(): m is None or md5f(f) == m or stop(f'{os.path.basename(f)} is not at its pinned md5')
def filed_ok(a):
    """(105) 2c: real 0814 letters only with a test rules that names this study: the file must exist under the judge's preregs, have the md5 given, and name TRANSPLANT"""
    (a.filed and a.filed_md5) or stop('real letters need --test rules FILE --filed_md5 MD5 ((105) 2c)')
    a.filed.startswith('LABS/checks/work/deliver_v8/preregs/') or stop('the test rules is not an the judge test rules file')
    md5f(a.filed) == a.filed_md5 or stop('the test rules file is not at the md5 given'); 'TRANSPLANT' in open(a.filed).read().upper() or stop('the test rules does not name this study')
def q8(x): return np.clip(np.rint(x), 0, 255).astype(np.uint8)
def dist_to(Kc): return cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
# ---------------------------------------------------------------- estimator
def canvas(at, H, m=28):
    y, x = at; return max(0, y - m), min(H, y + T0 + m), max(0, x - m), min(H, x + T0 + m)
def geom(at, K, H):
    """window box of the canvas around the tile at 'at', the stroke K on it, the distance to K, R (<= RIN px)"""
    y0, y1, x0, x1 = canvas(at, H); Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[at[0] - y0:at[0] - y0 + T0, at[1] - x0:at[1] - x0 + T0] = K; d = dist_to(Kc)
    return (y0, y1, x0, x1), Kc, d, d <= RIN
def estimate(V, okring, at, K, sig):
    """bare papyrus under R from the ring only: per layer sum(G * V * ring) / sum(G * ring); R px whose ring weight is under WMIN take 2, 4, 8 x the width.
    -> (R's window rows, cols, the estimate (17, nR) float64, the true CT (17, nR), ring px, R px left without an estimate, R px that took a wider width).
    okring: the window's px allowed in a ring (bare papyrus)."""
    H = V.shape[1]; (y0, y1, x0, x1), Kc, d, R = geom(at, K, H); ring = (d >= RING[0]) & (d <= RING[1]) & okring[y0:y1, x0:x1]
    Vc = np.asarray(V[:, y0:y1, x0:x1], np.float64); B = np.full((Vc.shape[0], int(R.sum())), np.nan); need = np.ones(int(R.sum()), bool); nfb = 0
    for k, sg in enumerate((sig, 2 * sig, 4 * sig, 8 * sig)):      # cascade: R px with ring weight < WMIN at one width take the next width (counted)
        if not need.any(): break
        w = ndi.gaussian_filter(ring.astype(np.float64), sg, mode='constant', truncate=4.)[R]; use = need & (w >= WMIN)
        if use.any(): B[:, use] = np.stack([ndi.gaussian_filter(v * ring, sg, mode='constant', truncate=4.)[R][use] for v in Vc]) / w[use]; nfb += int(use.sum()) * (k > 0)
        need &= ~use
    ii, jj = np.nonzero(R); return y0 + ii, x0 + jj, B, Vc[:, R], int(ring.sum()), int(need.sum()), nfb
def okring_of(P, w, own=None):
    """bare-ring px of window w: papyrus, no ink label (t >= 64) itself, and >= 8 px from any ink label other than 'own' (the letter's own footprint, dilated 2 px)"""
    t = P.t[w]; ink = t >= 64
    if own is not None: ink = ink & ~cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    far = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8; return far & P.pap[w] & (t < 64)
# ---------------------------------------------------------------- ablations (D: (17, nR) on R's px; R as a mask on its canvas)
def to_canvas(X, R): Z = np.zeros((X.shape[0],) + R.shape); Z[:, R] = X; return Z
def ablate(X, R, KR, wL, wP):
    """the six linear ablations of X (17, nR); KR: which of R's px are in K; wL: the letter's mean depth law; wP: the paint's"""
    Xc = to_canvas(X, R); lo = lambda sg: np.stack([ndi.gaussian_filter(z, sg, mode='constant', truncate=6.) for z in Xc])[:, R]; l6 = lo(SIG63)
    return dict(LOW6=l6, HIGH6=X - l6, LOW25=lo(SIG25), SEP=np.outer(wL, (wL @ X) / max(wL @ wL, 1e-12)), PAINTZ=np.outer(wP / wP.sum(), X.sum(0)), FILL=np.where(KR[None], X[:, KR].mean(1)[:, None], 0.))
def paint_law():
    """the paint's mean depth law: per judge item (arm S, today's paint), e's mean over the stroke, unit layer sum; then the mean over items"""
    z = np.load(f'{JITEMS}/ITEMS.npz'); un = lambda x: np.unpackbits(x).reshape(160, 160).astype(bool); L = []
    for q in range(len(z['i'])):
        M, K = un(z['M'][q]), un(z['K'][q]); e = np.load(f'{JITEMS}/e/e_{q:03d}.npy'); p = e[:, K[M]].mean(1); L.append(p / p.sum())
    L = np.array(L); return L.mean(0), L
# ---------------------------------------------------------------- letters
def letters(P, sp):
    """YARD stage 1's letters (row order of its saved scores) minus FZ_SEEN16: [(row, window, (y, x), K, donor (dy, dx), target (ty, tx), place, comp index)]"""
    Q = np.load(PAIRS); Y = np.load(f'{YOUT}/YC1__T3__RP__1B__s131.npz'); fz = set(json.load(open(FZ))['letters']); tb = set(sp['cells']['1B']['train']); L = []
    for i in Y['row']:
        i = int(i)
        if i in fz: continue
        f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, Q['rows'][i]); (str(Q['set'][i]) == 'H1A' and f == 1 and tw == w) or stop('not an H1A same-window fold-1 letter')
        d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or stop('letter differs from the list')
        P.names[w] == str(Q['win'][i]) or stop('window differs'); P.names[w] in tb and stop('a scored window is in 1B training')
        L.append(dict(row=i, w=w, at=(y, x), K=K, dn=(dy, dx), tg=(ty, tx), comp=str(Q['comp'][i]), j=j))
    return L
def own_fp(P, w, j):
    i, c = map(int, P.comps[j, :2]); i == w or stop('component in another window'); return (P.lab[w] == c) | (P.hal[w] == c)
def items(a):
    filed_ok(a); pins(); sp = json.load(open(SPLIT)); P = cg5.Pack(PACK, 1, 'train'); t0 = time.time(); L = letters(P, sp); wP, _ = paint_law()
    ok = {w: okring_of(P, w) for w in sorted({l['w'] for l in L})}
    # 1. width, on the bare TARGET places only (their own CT under R hidden from the estimator); letters are not looked at
    err = {s: [] for s in SIGS}
    for l in L:
        for s in SIGS:
            yy, xx, B, T, nr, lo, fb = estimate(P.sv[l['w']], ok[l['w']], l['tg'], l['K'], s); err[s].append(np.sqrt(((T - B) ** 2).mean()) if nr >= MINRING and not lo else np.nan)
    ev = np.array([err[s] for s in SIGS]); kv = np.isfinite(ev).all(0); med = {s: float(np.median(ev[q, kv])) for q, s in enumerate(SIGS)}; sig = min(SIGS, key=lambda s: med[s])
    print(f'estimator width on the {len(L)} bare target places (median rms error over R, grey levels): ' + ', '.join(f'{s:g} px {med[s]:.3f}' for s in SIGS) + f' -> {sig:g} px ({int(kv.sum())} targets usable at every width)', flush=True)
    # 2. D, D0, Bt and the target's own error per letter
    nfb = nRall = 0; out, drop = [], {'letter ring': 0, 'donor ring': 0, 'target ring': 0, 'R cut by the window edge at the target': 0}
    same = lambda a_, b_, o1, o2: len(a_[0]) == len(b_[0]) and (a_[0] - o1[0] == b_[0] - o2[0]).all() and (a_[1] - o1[1] == b_[1] - o2[1]).all()
    for l in L:
        w = l['w']; V = P.sv[w]; H = V.shape[1]
        yy, xx, B, T, nr, lo, fb = estimate(V, okring_of(P, w, own_fp(P, w, l['j'])), l['at'], l['K'], sig)
        if nr < MINRING or lo: drop['letter ring'] += 1; continue
        dy_, dx_, B0, T0_, nr0, lo0, fb0 = estimate(V, ok[w], l['dn'], l['K'], sig)
        if nr0 < MINRING or lo0: drop['donor ring'] += 1; continue
        ty_, tx_, Bt, Tt, nrt, lot, fbt = estimate(V, ok[w], l['tg'], l['K'], sig)
        if nrt < MINRING or lot: drop['target ring'] += 1; continue
        if not same((ty_, tx_), (yy, xx), l['tg'], l['at']): drop['R cut by the window edge at the target'] += 1; continue
        same((dy_, dx_), (yy, xx), l['dn'], l['at']) or stop('the donor R differs from the letter R')
        nfb += fb + fb0 + fbt; nRall += 3 * len(yy); KR = geom(l['at'], l['K'], H)[1][geom(l['at'], l['K'], H)[3]]
        out.append(dict(l, D=(T - B).astype(np.float32), D0=(T0_ - B0).astype(np.float32), Bt=Bt.astype(np.float32), Et=(Tt - Bt).astype(np.float32), ty=ty_, tx=tx_, KR=KR))
    rmsK = lambda key: np.array([np.sqrt((o[key][:, o['KR']] ** 2).mean()) for o in out]); mK = lambda key: np.array([o[key][:, o['KR']].mean() for o in out])
    prof = lambda key: np.mean([o[key][:, o['KR']].mean(1) for o in out], 0)
    print(f'estimator: {nfb} of {nRall} R px ({nfb / max(nRall, 1):.2%}) over letter, donor and target took a wider width (cascade)', flush=True)
    print(f'letters {len(out)} of {len(L)} (dropped: {drop}); windows {len({o["w"] for o in out})}, places {len({o["comp"] for o in out})}', flush=True)
    print(f'inside K, rms over layers and px (grey levels), median over letters: D {np.median(rmsK("D")):.2f}; D0 {np.median(rmsK("D0")):.2f}; target error (bare, hidden) {np.median(rmsK("Et")):.2f}', flush=True)
    print(f'inside K, mean (grey levels), mean over letters: D {mK("D").mean():+.3f}; D0 {mK("D0").mean():+.3f}; target error {mK("Et").mean():+.3f} (bias); letters with mean D > mean D0: {(mK("D") > mK("D0")).mean():.0%}', flush=True)
    print(f'mean depth profile inside K, D - D0 (layers 0-16): {np.round(prof("D") - prof("D0"), 2).tolist()}; paint depth law (judge items, unit sum): {np.round(wP, 3).tolist()}', flush=True)
    os.makedirs(a.out, exist_ok=True); dump = {k: np.array([o[k] for o in out]) for k in ('row', 'w', 'comp', 'at', 'tg', 'dn')}; dump['nR'] = np.array([len(o['ty']) for o in out])
    dump['off'] = np.concatenate([[0], np.cumsum(dump['nR'])]); dump['K'] = np.stack([np.packbits(o['K']) for o in out])
    for k in ('ty', 'tx', 'KR'): dump[k] = np.concatenate([o[k] for o in out])
    for k in ('D', 'D0', 'Bt', 'Et'): dump[k] = np.concatenate([o[k] for o in out], 1)
    dump['wP'] = wP; dump['meta'] = json.dumps(dict(code=md5f(os.path.abspath(__file__)), sig=sig, med=med, drop=drop, sec=time.time() - t0, foot=YC.foot()))
    np.savez(f'{a.out}/TX_ITEMS.tmp.npz', **dump); os.replace(f'{a.out}/TX_ITEMS.tmp.npz', f'{a.out}/TX_ITEMS.npz')
    print(f'saved {a.out}/TX_ITEMS.npz md5 {md5f(a.out + "/TX_ITEMS.npz")}; {time.time() - t0:.0f} s; peak {YC.foot()}', flush=True)
def load_items(a):
    z = np.load(f'{a.out}/TX_ITEMS.npz'); m = json.loads(str(z['meta'])); m['code'] == md5f(os.path.abspath(__file__)) or stop('TX_ITEMS saved by other code'); return z, m
def signals(z, q, H):
    """-> target rows, cols, Bt, and X per version name (None for TARGET / TGTINK)"""
    s = slice(z['off'][q], z['off'][q + 1]); K = np.unpackbits(z['K'][q]).reshape(160, 160).astype(bool); _, Kc, _, R = geom(tuple(z['at'][q]), K, H); KR = z['KR'][s]
    (Kc[R] == KR).all() or stop('R differs from the saved one'); D, D0 = z['D'][:, s].astype(np.float64), z['D0'][:, s].astype(np.float64); wL = D[:, KR].mean(1); wP = z['wP']
    X = dict(D=D, D0=D0); aD, a0 = ablate(D, R, KR, wL, wP), ablate(D0, R, KR, wL, wP)
    for k in ABL: X[f'{k}_D'], X[f'{k}_D0'] = aD[k], a0[k]
    return z['ty'][s], z['tx'][s], z['Bt'][:, s].astype(np.float64), X, K
# ---------------------------------------------------------------- readers and scores
def readers(px, a2, torch):
    Z = json.load(open(SEAL)); DV = json.load(open(DEV)); nm = {n: h for n, h in Z['weights'].items() if n.split('__')[2] == '1B'}
    for n in nm: (n.split('__')[1] == 'RP' and n not in DV['weights']) or stop(f'{n}: not a real-ink reader, or a declared paint reader')
    sorted(nm) == [f'T3__RP__1B__s{s}' for s in (131, 132, 133, 134)] or stop('not the four sealed 1B RP readers')
    def load(n):
        md5f(f'{WTS}/{n}.pt') == nm[n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{WTS}/{n}.pt', map_location='cpu', weights_only=True)); return m.eval()
    return sorted(nm), load
def frozen():
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); return px, a2, torch
def wcache(px, m, P, w, nm, torch, st):
    """YARD stage 1's window cache (the untouched window's statistics and blank reference), as yard_cause.score reads it"""
    z = np.load(f'{YOUT}/cache/W__{nm}__{w}.npz'); S = [(torch.from_numpy(z['mu'][k]), torch.from_numpy(z['var'][k])) for k in (0, 1)]
    V = np.asarray(P.sv[w]); return V, S, FI.stem_map(m, FI.prep(V, st), S), z['sb']
def run(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_TRANSPLANT.txt'); filed_ok(a); px, a2, torch = frozen(); pins(); P = cg5.Pack(PACK, 1, 'train'); z, mt = load_items(a); n = len(z['row'])
    nms, load = readers(px, a2, torch); wins = sorted(set(z['w'].tolist()))
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    for nm in nms:
        f = f'{a.out}/TX__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        Y = np.load(f'{YOUT}/YC1__{nm}.npz'); yv = list(Y['ver']); yr = {int(r): q for q, r in enumerate(Y['row'])}
        m = load(nm); X = np.full((len(VER), n), np.nan); CL = np.zeros((n, len(VER)), int); rep = []; t = time.time()
        for w in wins:
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, sb = wcache(px, m, P, w, nm, torch, st)
            for q in np.nonzero(z['w'] == w)[0]:
                at, tg = tuple(z['at'][q]), tuple(z['tg'][q]); ty, tx, Bt, Xs, K = signals(z, q, V.shape[1])
                for v, name in enumerate(VER):
                    if name == 'TARGET': e = None
                    elif name == 'TGTINK': e = YC.edit(V, K, tg, 8, at)
                    else: raw = Bt + Xs[name]; CL[q, v] = int(((raw < -.5) | (raw > 255.5)).sum()); e = (ty, tx, q8(raw))
                    X[v, q] = YC.score_W(px, m, V, st, S, G, sb, K, tg, e)
                k = yr[int(z['row'][q])]; rep.append((X[0, q] - Y['X'][yv.index('target'), k], X[1, q] - Y['X'][yv.index('tgtink'), k]))
            del G
        rp = np.abs(np.array(rep)); print(f'{nm}: replay against YARD stage 1 (TARGET, TGTINK): max |d| {rp.max(0)[0]:.2e} {rp.max(0)[1]:.2e} (must be < 1e-4)', flush=True)
        rp.max() < 1e-4 or stop(f'{nm}: the replay against YARD stage 1 fails; nothing saved')
        np.savez(f + '.tmp.npz', X=X, ver=np.array(VER), row=z['row'], comp=z['comp'], clip=CL, meta=json.dumps(dict(reader=nm, code=md5f(os.path.abspath(__file__)), items=md5f(f'{a.out}/TX_ITEMS.npz'), pins=PINS, sec=time.time() - t, foot=YC.foot(), replay=rp.max(0).tolist())))
        os.replace(f + '.tmp.npz', f); print(f'SAVED {nm}: {n} letters, {time.time() - t:.0f} s (scores not printed)', flush=True)
def bare_sites(ok, K, H, n, seed):
    """the first n sites of a seeded 16 px grid order where R and the ring lie wholly on bare px, pairwise >= 160 px apart"""
    c = [(y, x) for y in range(32, H - T0 - 31, 16) for x in range(32, H - T0 - 31, 16)]; S = []
    for q in np.random.default_rng(seed).permutation(len(c)):
        (y0, y1, x0, x1), Kc, d, R = geom(c[q], K, H)
        if ok[y0:y1, x0:x1][d <= RING[1]].all() and all(max(abs(c[q][0] - u[0]), abs(c[q][1] - u[1])) >= T0 for u in S): S.append(c[q])
        if len(S) == n: break
    return S
def dry(a):
    """made-up input only, on judge items' windows (cell 1A training; no H1A window, no real letter), at wholly bare sites"""
    px, a2, torch = frozen(); pins(); P = cg5.Pack(PACK, 1, 'train'); t0 = time.time(); J = np.load(f'{JITEMS}/ITEMS.npz'); wP, _ = paint_law(); yy, xx = np.mgrid[:160, :160]
    shapes = [((np.abs(yy - 80) < 6) & (np.abs(xx - 80) < 40)) | ((np.abs(xx - 60) < 6) & (np.abs(yy - 80) < 40)), (np.abs(np.hypot(yy - 80, xx - 80) - 30) < 5), (np.abs((yy - 80) - (xx - 80)) < 6) & (np.abs(xx - 80) < 35)]
    nms, load = readers(px, a2, torch); m = load(nms[0]); D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    wins = list(dict.fromkeys(str(x) for x in J['w']))[:3]; rec, alg, sc, chk, tv = [], [], [], [], []
    for wi, wn in enumerate(wins):
        w = P.names.index(wn); V = np.array(P.sv[w]); H = V.shape[1]; ok = okring_of(P, w); st = px.norm_stats(D_, [wn], {})[0]
        t = time.time(); X5 = FI.prep(V, st); S = FI.stats(m, X5); G = FI.stem_map(m, X5, S); sb = np.sort(px.smooth(FI.body_tiled(m, G))[px.allow_of(P.t[w], P.pap[w])]); del X5; tw = time.time() - t
        for k, K in enumerate(shapes):
            st3 = bare_sites(ok, K, H, 9, [9901, wi, k])
            for u in range(0, len(st3) - 2, 3):
                at, dn, tg = st3[u:u + 3]; (y0, y1, x0, x1), Kc, d, R = geom(at, K, H); ii, jj = np.nonzero(R); KR = Kc[R]; z_ = np.arange(17)[:, None]
                surf = 8 + 3 * (jj - jj.mean()) / max(np.ptp(jj), 1); amp = np.clip(1 - d[R] / (RIN + 1), 0, 1) * np.where(KR, 1, .3); Dtrue = 6. * amp[None] * np.exp(-(z_ - surf[None]) ** 2 / 4.)
                Vp = V.astype(np.float64); Vp[:, y0 + ii, x0 + jj] += Dtrue; Vp = q8(Vp)      # a made-up letter: +6 grey levels at its peak, depth law on a tilted surface
                _, _, B, T, nr, lo, fb = estimate(Vp, ok, at, K, 3.); D = T - B; _, _, B0, T0_, _, _, _ = estimate(V, ok, dn, K, 3.); D0 = T0_ - B0; ty, tx, Bt, Tt, _, _, _ = estimate(V, ok, tg, K, 3.)
                rec.append((np.corrcoef((D - D0)[:, KR].mean(1), Dtrue[:, KR].mean(1))[0, 1], (D - D0)[:, KR].mean() / Dtrue[:, KR].mean(), np.sqrt(((Tt - Bt)[:, KR] ** 2).mean())))
                wL = D[:, KR].mean(1); aD, a0 = ablate(D, R, KR, wL, wP), ablate(D0, R, KR, wL, wP)
                alg.append(max(np.abs(aD['LOW6'] + aD['HIGH6'] - D).max(), np.abs(aD['PAINTZ'].sum(0) - D.sum(0)).max(), np.abs(aD['FILL'][:, ~KR]).max(), float(np.linalg.matrix_rank(aD['SEP'], 1e-6) != 1)))
                e = lambda X: (ty, tx, q8(Bt + X)); t = time.time()
                r = [YC.score_W(px, m, V, st, S, G, sb, K, tg, x) for x in (None, e(D), e(D0), e(aD['LOW6']), e(a0['LOW6']), e(aD['SEP']), e(a0['SEP']), e(aD['FILL']), e(a0['FILL']))]; tv.append((time.time() - t) / len(r)); sc.append(r)
                if len(chk) < 2:
                    p_, s_ = YC.map_W(m, V, st, S, G, tg, e(D)); by0, by1, bx0, bx1, s2 = YC.box(tg); cr = np.array(V[:, by0:by1, bx0:bx1]); cr[:, ty - by0, tx - bx0] = e(D)[2]; chk.append(float(np.abs(p_[s_] - FI.forward(m, cr, st, S)[s2]).max()))
        del G; print(f'  window {wn}: prep {tw:.0f} s; {len(sc)} made-up triples so far', flush=True)
    rec, sc = np.array(rec), np.array(sc); f = lambda x: f'{x.mean():+.3f} (sd {x.std():.3f})'
    print(f'{len(sc)} made-up letters (3 shapes) on bare sites of {len(wins)} 1A training windows; each with a bare donor and a bare target of the same window', flush=True)
    print(f'estimator (width 3 px): mean depth profile inside K, (D - D0) vs planted: corr median {np.median(rec[:, 0]):.2f}, gain median {np.median(rec[:, 1]):.2f}; bare target error rms median {np.median(rec[:, 2]):.1f} grey levels', flush=True)
    print(f'ablation algebra: max |LOW6 + HIGH6 - X|, |PAINTZ layer sums - X\'s|, |FILL outside K|, SEP rank != 1: {max(alg):.1e} (must be < 1e-6)', flush=True)
    print(f'scores (reader {nms[0]}): NULL D0 - TARGET {f(sc[:, 2] - sc[:, 0])}; made-up INK D - D0 {f(sc[:, 1] - sc[:, 2])}; LOW6 loss {f((sc[:, 1] - sc[:, 2]) - (sc[:, 3] - sc[:, 4]))}; SEP loss {f((sc[:, 1] - sc[:, 2]) - (sc[:, 5] - sc[:, 6]))}; FILL loss {f((sc[:, 1] - sc[:, 2]) - (sc[:, 7] - sc[:, 8]))}', flush=True)
    print(f'beside: D - TARGET {f(sc[:, 1] - sc[:, 0])}; LOW6_D0 - TARGET {f(sc[:, 4] - sc[:, 0])}; FILL_D0 - TARGET {f(sc[:, 8] - sc[:, 0])}', flush=True)
    print(f'W path vs a full forward on the edited crop: max |d| {max(chk):.2e} (must be < 1e-4); a version {np.mean(tv):.2f} s; total {time.time() - t0:.0f} s; footprint {YC.foot()} (peak)', flush=True)
    max(chk) < 1e-4 and max(alg) < 1e-6 or stop('the dry checks failed')
def lines(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_TRANSPLANT.txt'); import proof3d as Q
    Z = [np.load(f'{a.out}/TX__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]; meta = [json.loads(str(z['meta'])) for z in Z]
    all(m['code'] == md5f(os.path.abspath(__file__)) for m in meta) or stop('saved by other code'); all((z['row'] == Z[0]['row']).all() for z in Z) or stop('readers read other letters'); len({m['items'] for m in meta}) == 1 or stop('other TX_ITEMS')
    comp = Z[0]['comp']; P_ = sorted(set(comp)); g_ = np.searchsorted(P_, comp); ver = list(Z[0]['ver']); LV = (.975, 1 - .025 / len(ABL))
    ln = lambda e: f'{e[0]:+.3f} [{e[0] - e[1]:+.3f}, {e[0] + e[1]:+.3f}] ({e[2]:.1f} effective places)'
    def line(c, lv):
        """c: {version: weight}; the per-letter contrast sum(weight * score), by place, readers as seeds"""
        x = np.stack([sum(wt * z['X'][ver.index(v)] for v, wt in c.items()) for z in Z]); k = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[k], 0), 1)
        d = np.stack([np.bincount(g_[k], weights=r[k], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); d = np.where(n[:, 0] > 0, d, np.nan)[:, :, None]; return Q.est(n, {'1B': d}, lv=lv)
    lo = lambda e: e[0] - e[1]; hi = lambda e: e[0] + e[1]
    print(f'DIFFERENCE TRANSPLANT (0814): frozen 1B RP s131-s134, mode W; {len(Z[0]["row"])} H1A letters; at the bare target place R := its own smooth papyrus + X; places resampled; controls 95 %, ablations {LV[1]:.2%} (6 lines, Bonferroni)')
    INK, NULL = line({'D': 1, 'D0': -1}, LV[0]), line({'D0': 1, 'TARGET': -1}, LV[0]); pos, null = lo(INK) > 0, lo(NULL) <= 0 <= hi(NULL)
    print(f'  INK  = D - D0:      {ln(INK)}  -> positive control {"PASS" if pos else "FAIL"} (lower end > 0)')
    print(f'  NULL = D0 - TARGET: {ln(NULL)}  -> null control {"PASS" if null else "FAIL"} (takes in 0)')
    N = {x: line({'D': 1, 'D0': -1, f'{x}_D': -1, f'{x}_D0': 1}, LV[1]) for x in ABL}
    for x in ABL:
        wd = ('NECESSARY' if lo(N[x]) > 0 else 'not shown necessary') if pos and null else 'no word (controls)'
        print(f'  {x} loss = INK - ({x}_D - {x}_D0): {ln(N[x])} -> {wd}   | beside: {x}_D - {x}_D0 {ln(line({f"{x}_D": 1, f"{x}_D0": -1}, LV[0]))}')
    if pos and null:
        nec = [x for x in ABL if lo(N[x]) > 0]; print('WORD: ' + (f'NECESSARY: {", ".join(nec)}; the largest loss among them: {max(nec, key=lambda x: N[x][0])}' if nec else 'NO ABLATION SHOWN NECESSARY'))
    else: print('WORD: CONTROLS FAILED, no word on the ablations')
    print(f'beside, never deciding: D - TARGET {ln(line({"D": 1, "TARGET": -1}, LV[0]))}; TGTINK (YARD\'s MOVED, re-scored; replay max |d| {max(max(m["replay"]) for m in meta):.1e}) - TARGET {ln(line({"TGTINK": 1, "TARGET": -1}, LV[0]))}')
    print('  ranking of the losses: ' + ', '.join(f'{x} {N[x][0]:+.3f}' for x in sorted(ABL, key=lambda x: -N[x][0])) + ' | each ablation on bare papyrus, A_D0 - TARGET: ' + ', '.join(f'{x} {line({f"{x}_D0": 1, "TARGET": -1}, LV[0])[0]:+.3f}' for x in ABL))
    cl = Z[0]['clip']; print('disclosed: voxels clipped at 0/255, summed over letters: ' + (', '.join(f'{v} {int(cl[:, i].sum())}' for i, v in enumerate(ver) if cl[:, i].sum()) or 'none'))
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['items', 'dry', 'run', 'lines']); p.add_argument('out'); p.add_argument('--test rules'); p.add_argument('--filed_md5'); a = p.parse_args()
    dict(items=items, dry=dry, run=run, lines=lines)[a.cmd](a)
