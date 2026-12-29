"""lab sim2 route 3: signal-level proxies of a trained reader, on the crop bank of gen.py (the painter lab's own crops, training half of one cell). No reader is trained or run.
(a) PIXEL LINEAR IDEAL OBSERVER (LDA): features per pixel = the 17 layers blurred at sigma 0, 1, 2, 4, 8, 16 px (102 numbers); class 1 = ink px of painted crops, class 0 = blank px of
    painted crops + the pool's ordinary blank crops ('usual' recipe) or + every labelled px of the unpainted twin ('paired' recipe). Fitted on the places of one part, read on the
    other part (2-fold by place, seeded), with the painter lab's own gain: AUC inside a crop with paint minus AUC of the same crop without it (ink 1 vs blank 0, 255 ignored).
    Each crop's AUCs use a fixed seeded sample of its px (up to PX ink + PX blank, stratified, the same px with and without paint): unbiased for the crop's AUC.
(b) LETTER MATCHED FILTER, signal known exactly: p = mean over the letter's ink px K minus mean over blank px 8-30 px from K, per layer; s = q . p with the painter lab's depth weights q
    (diag_ct.lean(unit.npy)); d' = mean(s painted - s same spot unpainted) / sd(s unpainted). Also optimal depth weights (Hotelling over 17 layers, fitted on the other part).
(c) REAL INK (arm R, no unpainted twin): the same observer fitted on real-ink crops, read against a MOVED-LABEL control (labels turned 180 deg inside the crop); the same moved-label
    gain is printed for paint, like for like. Transfer lines (report-only): paint-fitted observer read on real ink, real-fitted observer read on paint.
CROSS READS: every fitted observer is also read on the L (.068) and H (.170) crops of the other part (mixed strengths are read on .068, as MIX_READ).
95 % ranges: places resampled (2000 draws). Report-only; DRY outputs are labelled DRY.
"""
import os, sys, json, time, argparse, hashlib
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
NX = 'LABS/first_painters/code/proxy4/next'
SIG = (0, 1, 2, 4, 8, 16)
def auc(p, y):
    a, b = p[y == 1], p[y == 0]
    if len(a) == 0 or len(b) == 0: return np.nan
    r = rankdata(np.concatenate([a, b])); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def norm(x, st): return (np.asarray(x, np.float32) - np.float32(st[0])) / np.float32(st[1])
def feats(x, ix=None):
    """(17,128,128) normalised -> (102, n px) float32 at the flat px ix (all px if None)"""
    out = [x] + [ndi.gaussian_filter(x, (0, s, s), mode='reflect') for s in SIG[1:]]; F = np.concatenate([o.reshape(17, -1) for o in out], 0); return F if ix is None else F[:, ix]
class Acc:
    """class means + pooled covariance, each class weighing one half"""
    def __init__(s, d): s.n = [0, 0]; s.m = [np.zeros(d), np.zeros(d)]; s.c = [np.zeros((d, d)), np.zeros((d, d))]
    def add(s, F, k):
        if F.shape[1] == 0: return
        F = np.asarray(F, np.float64); s.n[k] += F.shape[1]; s.m[k] += F.sum(1); s.c[k] += F @ F.T
    def lda(s, lam=1e-3):
        mu = [m / n for m, n in zip(s.m, s.n)]; C = sum(.5 * (c / n - np.outer(u, u)) for c, n, u in zip(s.c, s.n, mu)); d = len(mu[0]); C += lam * np.trace(C) / d * np.eye(d); return np.linalg.solve(C, mu[1] - mu[0])
def sub(ix, k, rng): return ix if len(ix) <= k else np.sort(rng.choice(ix, k, replace=False))
def boot(v, g, n=2000, seed=4):
    """mean and 95 % range, places resampled (v per crop, g place label) -> mean, lo, hi, places, crops"""
    v = np.asarray(v, float); ok = np.isfinite(v); v, g = v[ok], np.asarray(g)[ok]
    if len(v) == 0: return (float('nan'),) * 3 + (0, 0)
    u, gi = np.unique(g, return_inverse=True); k = len(u); s, c = np.bincount(gi, v, k), np.bincount(gi, None, k); w = np.random.default_rng(seed).integers(0, k, (n, k))
    m = s[w].sum(1) / np.maximum(c[w].sum(1), 1); return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int(k), int(len(v))
def split(places):
    up = np.unique(places); part = {p: int(np.random.default_rng([9917, 77, int(hashlib.md5(p.encode()).hexdigest()[:8], 16)]).random() < .5) for p in up}
    if len(set(part.values())) < 2: part = {p: i % 2 for i, p in enumerate(sorted(up))}
    return part
def pxset(y, PX, seed):
    """fixed px sample of a crop: up to PX ink + PX blank px, plus up to PX/2 of each class of the labels turned 180 deg (moved-label control)"""
    r = np.random.default_rng(seed); y = y.ravel(); yr = np.rot90(y.reshape(128, 128), 2).ravel()
    ix = np.unique(np.concatenate([sub(np.flatnonzero(y == 1), PX, r), sub(np.flatnonzero(y == 0), PX, r), sub(np.flatnonzero(yr == 1), PX // 2, r), sub(np.flatnonzero(yr == 0), PX // 2, r)])); return ix, y[ix], yr[ix]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('bank'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=0); ap.add_argument('--dry', action='store_true'); ap.add_argument('--px', type=int, default=1200); ap.add_argument('--variants', default='L,H,V10,V13,M,W'); a = ap.parse_args()
    t0 = time.time(); B = a.bank; log = lambda *z: print(time.strftime('%H:%M:%S'), f'{time.time() - t0:6.0f}s', *z, flush=True)
    sys.path.insert(0, NX); import diag_ct as Q1; q = np.asarray(Q1.lean(np.load('LABS/first_painters/data/teach/dials/unit.npy'))[0], np.float64); assert q.shape == (17,)
    m1 = np.load(f'{B}/meta1.npz'); N = len(m1['place']) if not a.n else min(a.n, len(m1['place'])); st1, pl1 = m1['st'][:N], m1['place'][:N]
    Y = np.load(f'{B}/Y.npy', mmap_mode='r')[:N]; X0 = np.load(f'{B}/X0.npy', mmap_mode='r')[:N]
    part_of = split(m1['place']); P1 = np.array([part_of[p] for p in pl1]); log('crops', N, 'places', len(set(pl1)), 'part sizes (crops)', np.bincount(P1, minlength=2).tolist(), 'places a part', [len({p for p in set(pl1) if part_of[p] == k}) for k in (0, 1)])
    S = [pxset(Y[j], a.px, [9917, 5, j]) for j in range(N)]
    rng = np.random.default_rng(9917)
    def letter_p(x, y):
        K = y == 1; D = ndi.distance_transform_edt(~K); Nr = (y == 0) & (D >= 8) & (D <= 30)
        if K.sum() < 10 or Nr.sum() < 10: return np.full(17, np.nan)
        return x[:, K].mean(1) - x[:, Nr].mean(1)
    F0 = []; p0 = np.zeros((N, 17))
    for j in range(N): x = norm(X0[j], st1[j]); F0.append(feats(x, S[j][0]).astype(np.float16)); p0[j] = letter_p(x, Y[j])
    log('unpainted features done')
    nbl = 0; FBL = []; PBL = np.zeros(0, int)
    if os.path.exists(f'{B}/X_BL.npy') and os.path.exists(f'{B}/metaBL.npz'):
        XBL = np.load(f'{B}/X_BL.npy', mmap_mode='r'); YBL = np.load(f'{B}/YBL.npy', mmap_mode='r'); mBL = np.load(f'{B}/metaBL.npz'); nbl = min(len(XBL), N)
        PBL = np.array([part_of.get(p, -1) for p in mBL['place'][:nbl]]); rb = np.random.default_rng([9917, 6])
        for j in range(nbl): ix = sub(np.flatnonzero(np.asarray(YBL[j]).ravel() == 0), a.px, rb); FBL.append(feats(np.asarray(XBL[j], np.float32), ix).astype(np.float16))
    log('blank crops', nbl, 'in parts', np.bincount(PBL[PBL >= 0], minlength=2).tolist() if nbl else '-')
    R = dict(cell=os.path.basename(B.rstrip('/')), N=N, places=len(set(pl1)), dry=a.dry, px=a.px, variants={}, cross={}); PC = dict(place=pl1, part=P1)
    def fit(Fp, parts, part, recipe, labels):
        acc = Acc(102)
        for j in np.flatnonzero(parts == part):
            y = labels[j]; acc.add(Fp[j][:, y == 1], 1); acc.add(Fp[j][:, y == 0], 0)
            if recipe == 'paired': acc.add(F0[j][:, y != 255], 0)
        if recipe == 'usual':
            for j in np.flatnonzero(PBL == part): acc.add(FBL[j], 0)
        return acc.lda()
    def gain(w, Fp, Fz, j, s):
        _, y, yr = s; sp = w @ Fp[j].astype(np.float32); m = y != 255; mr = yr != 255
        return auc(sp[m], y[m]) - (auc((w @ Fz[j].astype(np.float32))[m], y[m]) if Fz is not None else np.nan), auc(sp[m], y[m]) - auc(sp[mr], yr[mr])
    VAR = [v for v in a.variants.split(',') if os.path.exists(f'{B}/X_{v}.npy')]; KEEP = {}; WF = {}; lab1 = [s[1] for s in S]     # B is run on its own view of the bank (its own letters: XB0 / YB / metaB); KEEP = {}; WF = {}; lab1 = [s[1] for s in S]
    for v in VAR:
        Xv = np.load(f'{B}/X_{v}.npy', mmap_mode='r')[:N]; Fv = []; dp = np.zeros((N, 17))
        for j in range(N): x = norm(Xv[j], st1[j]); Fv.append(feats(x, S[j][0]).astype(np.float16)); dp[j] = letter_p(x, Y[j]) - p0[j]
        out = {}
        for recipe in ('usual', 'paired'):
            G, GM, OWN = (np.full(N, np.nan) for _ in range(3))
            for part in (0, 1):
                w = fit(Fv, P1, part, recipe, lab1); WF[v, recipe, part] = w
                for j in range(N):
                    g, gm = gain(w, Fv, F0, j, S[j])
                    if P1[j] != part: G[j], GM[j] = g, gm
                    else: OWN[j] = g
            out[recipe] = dict(heldout=boot(G, pl1), own=boot(OWN, pl1), moved_label=boot(GM, pl1)); PC[f'held {v} {recipe}'] = G; PC[f'moved {v} {recipe}'] = GM
        s0 = p0 @ q; ds = dp @ q; sd0 = float(np.nanstd(s0)); hot = []
        for part in (0, 1):
            ok = np.isfinite(ds) & np.isfinite(s0); tr, te = (P1 == part) & ok, (P1 != part) & ok; Cn = np.cov(p0[tr].T) + 1e-6 * np.eye(17); wd = np.linalg.solve(Cn, dp[tr].mean(0)); z0 = p0[te] @ wd; hot.append(float(((dp[te] @ wd).mean()) / z0.std()))
        out['letter'] = dict(strength_realised=boot(ds, pl1), dprime_q=boot(ds / sd0, pl1), dprime_opt_cv=float(np.mean(hot)), sd_bare_s=sd0); PC[f'letter_ds {v}'] = ds; PC['letter_s0'] = s0
        R['variants'][v] = out
        log(v, 'usual held %+.4f [%+.4f, %+.4f]' % out['usual']['heldout'][:3], '| paired held %+.4f' % out['paired']['heldout'][0], '| own %+.4f' % out['usual']['own'][0],
            '| moved-label %+.4f' % out['usual']['moved_label'][0], "| strength %.4f d'(q) %.2f d'(opt,cv) %.2f" % (out['letter']['strength_realised'][0], out['letter']['dprime_q'][0], out['letter']['dprime_opt_cv']))
        if v in ('L', 'H'): KEEP[v] = Fv
        for t in ('L', 'H'):
            if t in KEEP and v != t:
                for recipe in ('usual',):
                    G = np.full(N, np.nan)
                    for part in (0, 1):
                        for j in np.flatnonzero(P1 != part): G[j] = gain(WF[v, recipe, part], KEEP[t], F0, j, S[j])[0]
                    R['cross'][f'fit {v} read {t}'] = boot(G, pl1); PC[f'cross fit {v} read {t}'] = G; log(f'  cross: fitted on {v}, read on {t}: %+.4f [%+.4f, %+.4f]' % R['cross'][f'fit {v} read {t}'][:3])
        if v not in ('L', 'H'): del Fv
    if 'H' in KEEP and ('L', 'usual', 0) in WF:
        for t, v in (('H', 'L'),):
            G = np.full(N, np.nan)
            for part in (0, 1):
                for j in np.flatnonzero(P1 != part): G[j] = gain(WF[v, 'usual', part], KEEP[t], F0, j, S[j])[0]
            R['cross'][f'fit {v} read {t}'] = boot(G, pl1); PC[f'cross fit {v} read {t}'] = G; log(f'  cross: fitted on {v}, read on {t}: %+.4f [%+.4f, %+.4f]' % R['cross'][f'fit {v} read {t}'][:3])
    if os.path.exists(f'{B}/X_R.npy') and os.path.exists(f'{B}/metaR.npz'):
        mR = np.load(f'{B}/metaR.npz'); XR = np.load(f'{B}/X_R.npy', mmap_mode='r')[:N]; YR = np.load(f'{B}/YR.npy', mmap_mode='r')[:N]; plR = mR['place'][:N]; pR = split(mR['place']); PR = np.array([pR[p] for p in plR])
        SR = [pxset(YR[j], a.px, [9917, 7, j]) for j in range(N)]; FR = [feats(norm(XR[j], mR['st'][j]), SR[j][0]).astype(np.float16) for j in range(N)]; GM = np.full(N, np.nan); TR = {}; TP = {}
        for part in (0, 1):
            w = fit(FR, PR, part, 'usual', [s[1] for s in SR])
            for j in np.flatnonzero(PR != part): GM[j] = gain(w, FR, None, j, SR[j])[1]
            for v in ('L', 'H'):
                if (v, 'usual', part) in WF:
                    x = TR.setdefault(f'paint {v} fitted, read on real ink (moved-label gain)', np.full(N, np.nan))
                    for j in np.flatnonzero(PR != part): x[j] = gain(WF[v, 'usual', part], FR, None, j, SR[j])[1]
                if v in KEEP:
                    x = TP.setdefault(f'real fitted, read on paint {v} (paint gain)', np.full(N, np.nan))
                    for j in np.flatnonzero(P1 != part): x[j] = gain(w, KEEP[v], F0, j, S[j])[0]
        R['real'] = dict(moved_label=boot(GM, plR), places=len(set(plR)), **{k: boot(x, plR) for k, x in TR.items()}, **{k: boot(x, pl1) for k, x in TP.items()}); PC['real moved'] = GM; PC['real place'] = plR; PC['real part'] = PR
        log('REAL ink, moved-label gain %+.4f [%+.4f, %+.4f]' % R['real']['moved_label'][:3], '|', ' | '.join(f'{k} {x[0]:+.4f}' for k, x in R['real'].items() if k not in ('moved_label', 'places')))
    R['sec'] = time.time() - t0; R['code'] = {'observer.py': hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()}
    json.dump(R, open(a.out, 'w'), indent=1); np.savez(a.out[:-5] + '_percrop.npz', **PC); log('wrote', a.out, 'DRY, not a result' if a.dry else '')
if __name__ == '__main__': main()
