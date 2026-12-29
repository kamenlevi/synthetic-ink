"""lab why T6: a NON-LINEAR local observer, places held out. Gradient-boosted trees on ~100 per-pixel features of a crop as the reader sees it ((raw - median) / IQR).
Train on painted crops of part-1 places (+ the pool's blank crops of part-1 places as negatives, as a batch has them), read on part-2 places, swap, average.
Gain per crop = AUC(painted crop) - AUC(same crop unpainted), labels Y (the painter lab's measure). Linear baseline = logistic regression on the 85 linear features (F1-like).
Also: NO-PAINT probe (trained on the unpainted twins X0 with the letter labels + blanks): within-crop AUC - .5 at held-out places (label cues that need no memory).
Modes: main (T6) | t7i (0139 trained on 0814's number of places) | t7ii SHIFT (paint moved SHIFT layers, rescaled to the same q0 level, both cells).
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, cv2
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from why_common import Bank, auc, boot, boot_diff, place_split, q0, md5f, fmt, SCROLL
cv2.setNumThreads(1)
G = lambda a, s: a if s == 0 else cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)
Q = q0(); Z = np.linspace(-1, 1, 17, dtype=np.float32)[:, None, None]; NLIN = 85


def feats(Xn):
    """(17,128,128) normalised -> (F, 16384) float32: 85 linear (17 layers x blur 0,1,2,4,8) + non-linear"""
    f = [G(Xn[l], s) for s in (0, 1, 2, 4, 8) for l in range(17)]; img = np.tensordot(Q, Xn, 1).astype(np.float32)
    for s in (2, 4, 8): m = G(img, s); f.append(np.sqrt(np.maximum(G(img * img, s) - m * m, 0)))
    for s in (1, 2, 4): g = G(img, s); f.append(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8)
    g = G(img, 1); gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    for s in (2, 4): a, b, c = G(gx * gx, s), G(gy * gy, s), G(gx * gy, s); f.append(np.sqrt((a - b) ** 2 + 4 * c * c) / (a + b + 1e-6))
    am = np.argmax(np.stack([G(Xn[l], 2) for l in range(17)]), 0).astype(np.float32); f += [am, am - np.median(am)]
    for s in (8, 16): m = G(img, s); sd = np.sqrt(np.maximum(G(img * img, s) - m * m, 0)); f.append((img - m) / (sd + .05))
    d = G(img, 1) - G(img, 2); f.append(G(d * d, 4)); f += [G(img, s) for s in (0, 2, 4)]
    return np.stack(f).reshape(len(f), -1).astype(np.float32)


def aug(Xn, r):
    g, o, tl = r.standard_normal(3) * .1; return Xn * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * Z


def mv(d, k):
    o = np.zeros_like(d)
    if k == 0: return d.copy()
    if abs(k) < len(d): o[max(k, 0):len(d) + min(k, 0)] = d[max(-k, 0):len(d) - max(k, 0)]
    return o


class Painted:
    """painted version of crop i: the bank's (H / L) or the paint moved by `shift` layers and rescaled to the same q0 level over the ink px (the painter lab's rescale rule, clip 0..12)"""
    def __init__(s, B, arm, shift=0): s.B, s.X, s.shift = B, (B.XH if arm == 'H' else B.XL), shift

    def raw(s, i):
        if s.shift == 0: return np.asarray(s.X[i])
        x0 = np.asarray(s.B.X0[i]).astype(np.float32); d = np.asarray(s.X[i]).astype(np.float32) - x0; ink = np.asarray(s.B.Y[i]) == 1; lv = lambda e: float(Q @ e[:, ink].mean(1)); e = mv(d, s.shift); f = np.clip(lv(d) / max(lv(e), 1e-2), 0, 12)
        return np.clip(np.rint(x0 + f * e), 0, 255).astype(np.uint8)


def rows(B, P, crops, places_bl, npx, rng, no_paint=False):
    """training rows: ink px of the part's crops, blank px of the part's crops and blank crops in proportion to their counts"""
    pos, neg = [], []; Yc = {i: np.asarray(B.Y[i]).ravel() for i in crops}; bl = [k for k in range(len(B.XBL)) if B.placeBL[k] in places_bl]
    nb_p, nb_b = sum(int((Yc[i] == 0).sum()) for i in crops), sum(int((np.asarray(B.YBL[k]) == 0).sum()) for k in bl); kp = int(np.ceil(npx / len(crops))); kn_p = int(np.ceil(npx * nb_p / (nb_p + nb_b) / len(crops))); kn_b = int(np.ceil(npx * nb_b / (nb_p + nb_b) / max(len(bl), 1)))
    for i in crops:
        x = P.raw(i) if not no_paint else np.asarray(B.X0[i]); F = feats(aug(B.norm([x], 0, st=B.st[[i]]), rng)); y = Yc[i]; a, b = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        pos.append(F[:, rng.choice(a, min(kp, len(a)), replace=False)]); neg.append(F[:, rng.choice(b, min(kn_p, len(b)), replace=False)])
    for k in bl:
        F = feats(np.asarray(B.XBL[k], np.float32)); b = np.flatnonzero(np.asarray(B.YBL[k]).ravel() == 0)
        if len(b): neg.append(F[:, rng.choice(b, min(kn_b, len(b)), replace=False)])
    P_, N_ = np.concatenate(pos, 1).T, np.concatenate(neg, 1).T; P_, N_ = P_[rng.permutation(len(P_))[:npx]], N_[rng.permutation(len(N_))[:npx]]
    return np.concatenate([P_, N_]), np.r_[np.ones(len(P_)), np.zeros(len(N_))], dict(pos=len(P_), neg=len(N_), blank_crops=len(bl), neg_share_blank_crops=nb_b / (nb_p + nb_b))


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    g = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, max_leaf_nodes=31, l2_regularization=1., early_stopping=False, random_state=0).fit(X, y)
    l = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=500)).fit(X[:, :NLIN], y); return g, l


def pxset(y, i):
    """AMENDMENT 1 (before any real-data run, for CPU time): AUC on a seeded subset of a crop's px: all ink px up to 1,500 and 4,000 blank px; the same px for both versions"""
    r = np.random.default_rng([5151, int(i)]); a, b = np.flatnonzero(y == 1), np.flatnonzero(y == 0); return np.sort(np.r_[r.choice(a, min(1500, len(a)), replace=False), r.choice(b, min(4000, len(b)), replace=False)])


def read(B, P, crops, g, l, no_paint=False, chunk=40):
    """same numbers as one crop at a time; predictions batched per chunk of crops (speed only)"""
    o = []
    for c0 in range(0, len(crops), chunk):
        C = crops[c0:c0 + chunk]; Ys, F0s, F1s = [], [], []
        for i in C:
            y = np.asarray(B.Y[i]).ravel(); k = pxset(y, i); Ys.append(y[k]); F0s.append(feats(B.norm(B.X0, i))[:, k].T)
            if not no_paint: F1s.append(feats(B.norm([P.raw(i)], 0, st=B.st[[i]]))[:, k].T)
        cut = np.cumsum([len(y) for y in Ys])[:-1]; F0 = np.concatenate(F0s); p0 = np.split(g.predict_proba(F0)[:, 1], cut)
        if not no_paint: F1 = np.concatenate(F1s); p1 = np.split(g.predict_proba(F1)[:, 1], cut); q0_ = np.split(l.decision_function(F0[:, :NLIN]), cut); q1_ = np.split(l.decision_function(F1[:, :NLIN]), cut)
        for j, i in enumerate(C):
            r = dict(i=int(i), place=str(B.place[i]), auc0=auc(p0[j], Ys[j]))
            if not no_paint: r |= dict(auc1=auc(p1[j], Ys[j]), lin0=auc(q0_[j], Ys[j]), lin1=auc(q1_[j], Ys[j]))
            o.append(r)
    return o


def condition(c, arm, npx, limit, shift=0, keep_places=None, seed=0, no_paint=False):
    B = Bank(c); n = B.n if limit is None else min(limit, B.n); part = place_split(B.place[:n]); P = Painted(B, arm, shift); out = []; info = []
    for f in (0, 1):
        tr = [i for i in range(n) if part[i] == f]; te = [i for i in range(n) if part[i] != f]; pl_tr = sorted({B.place[i] for i in tr})
        if keep_places: kp = set(np.random.default_rng([seed, f]).permutation(pl_tr)[:keep_places[f]]); tr = [i for i in tr if B.place[i] in kp]; pl_tr = sorted(kp)
        rng = np.random.default_rng([4848, seed, f]); X, y, nfo = rows(B, P, tr, set(pl_tr), npx, rng, no_paint); g, l = fit(X, y); out += read(B, P, te, g, l, no_paint); info.append(nfo | dict(train_crops=len(tr), train_places=len(pl_tr), read_crops=len(te)))
    return out, info, B


def summary(o, no_paint=False):
    pl = np.array([r['place'] for r in o]); a0 = np.array([r['auc0'] for r in o])
    if no_paint: return dict(nopaint_auc_minus_half=boot(a0 - .5, pl)[0])
    a1, l0, l1 = (np.array([r[k] for r in o]) for k in ('auc1', 'lin0', 'lin1')); return dict(gain=boot(a1 - a0, pl)[0], gain_linear=boot(l1 - l0, pl)[0], auc_unpainted=boot(a0 - .5, pl)[0], _g=a1 - a0, _pl=pl)


def main(a):
    t0 = time.time(); O = dict(code=md5f(__file__), common=md5f(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'why_common.py')), mode=a.mode, npx=a.npx, results={}); S = {}
    if a.mode == 'main':
        for c in SCROLL:
            for arm in ('H', 'L'):
                o, info, _ = condition(c, arm, a.npx, a.limit); s = summary(o); S[f'{arm}-{c}'] = s; O['results'][f'{arm}-{c}'] = {k: v for k, v in s.items() if not k.startswith('_')} | dict(info=info)
                print(f"{time.time() - t0:6.0f}s {arm}-{c}: probe gain {fmt(s['gain'])} | linear {fmt(s['gain_linear'])} | probe AUC on unpainted held-out crops - .5 {fmt(s['auc_unpainted'])}", flush=True)
            o, info, _ = condition(c, 'H', a.npx, a.limit, no_paint=True); s = summary(o, True); O['results'][f'NOPAINT-{c}'] = s | dict(info=info); print(f"{time.time() - t0:6.0f}s NO-PAINT probe {c}: within-crop AUC - .5 at held-out places {fmt(s['nopaint_auc_minus_half'])}", flush=True)
        h0, h1, l0, l1 = (S[k] for k in ('H-0B', 'H-1B', 'L-0B', 'L-1B')); d = boot_diff(h0['_g'], h0['_pl'], h1['_g'], h1['_pl']); ratio = h0['gain'][0] / h1['gain'][0] if h1['gain'][0] > 0 else np.inf
        ctl = [boot_diff(S[f'H-{c}']['_g'], S[f'H-{c}']['_pl'], S[f'L-{c}']['_g'], S[f'L-{c}']['_pl']) for c in SCROLL]; ok = all(x[1] > 0 for x in ctl)
        rule = 'UNINFORMATIVE (probe control failed)' if not ok else 'CANNOT-SEE (less visible on 0814)' if ratio >= 2 and d[1] > 0 else 'EQUALLY VISIBLE' if ratio <= 1.5 or d[1] <= 0 <= d[2] else 'OPEN'
        O |= dict(H0B_minus_H1B=d, ratio_H0B_H1B=float(ratio), control_H_minus_L={c: x for c, x in zip(SCROLL, ctl)}, rule_T6=rule)
        print(f'H-0B minus H-1B probe gain {fmt(d)}; ratio {ratio:.2f} | control H - L: ' + ', '.join(f'{c} {fmt(x)}' for c, x in zip(SCROLL, ctl)) + f' | RULE T6: {rule}')
    elif a.mode == 't7i':
        B1 = Bank('1B'); p1 = place_split(B1.place); k = [len({B1.place[i] for i in range(B1.n) if p1[i] == f}) for f in (0, 1)]; G_ = []
        for sd in range(5): o, info, _ = condition('0B', 'H', a.npx, a.limit, keep_places=k, seed=sd); s = summary(o); G_.append(s); print(f"{time.time() - t0:6.0f}s 0139 at .170 trained on {k} places (0814's count), draw {sd}: probe gain {fmt(s['gain'])}", flush=True)
        g = np.mean([x['_g'] for x in G_], 0); O['results']['H-0B_21places'] = dict(gain=boot(g, G_[0]['_pl'])[0], places=k, draws=5, each=[x['gain'] for x in G_]); print('mean over draws:', fmt(O['results']['H-0B_21places']['gain']))
    elif a.mode == 't7ii':
        for c, sh in (('0B', a.shift), ('1B', -a.shift)):
            o, info, _ = condition(c, 'H', a.npx, a.limit, shift=sh); s = summary(o); O['results'][f'H-{c}_shift{sh:+d}'] = {k: v for k, v in s.items() if not k.startswith('_')} | dict(info=info); print(f"{time.time() - t0:6.0f}s H-{c} paint moved {sh:+d} layers: probe gain {fmt(s['gain'])} | linear {fmt(s['gain_linear'])}", flush=True)
    json.dump(O, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['main', 't7i', 't7ii']); p.add_argument('out'); p.add_argument('--shift', type=int, default=0); p.add_argument('--limit', type=int); p.add_argument('--npx', type=int, default=30000); main(p.parse_args())
