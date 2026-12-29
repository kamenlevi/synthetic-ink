# lab scale, 17 Dec: EXPLORATORY, POST-HOC diagnostic (not in PREDICTIONS.md; report-only, unproven).
# Question: is the ink-minus-blank depth profile p(z) (17 layers) more like "the sheet is brighter" (ink adds
# density on the sheet) or like "the sheet sits a little deeper" (a geometry change)? Fit, per scroll,
#   p(z) = a * g(z) + b * (f(z) - mean f) + c
# with f = that scroll's own bare-papyrus depth profile (IQR units, mean over bare host crops), g = -df/dz
# (a shift of the sheet by +a layers toward deeper layers gives a * g to first order), b = sheet brightening
# (share of the sheet's own contrast), c = flat offset. Places redrawn (public: the painter lab places; 0211: 512-px blocks).
# Inputs: only this folder's own outputs (out/PUB2.npz, out/O211.npy); no new data read.
#
import sys, json, hashlib, time
import numpy as np

NB = 2000


def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()


def fit(p, f):
    g = -np.gradient(f); X = np.stack([g, f - f.mean(), np.ones_like(f)], 1)
    coef, *_ = np.linalg.lstsq(X, p, rcond=None); res = p - X @ coef; r2 = 1 - (res ** 2).sum() / ((p - p.mean()) ** 2).sum()
    # one-template fits, for comparison (each with its own offset)
    r2s = []
    for k in (0, 1):
        Xk = X[:, [k, 2]]; ck, *_ = np.linalg.lstsq(Xk, p, rcond=None); rk = p - Xk @ ck; r2s.append(1 - (rk ** 2).sum() / ((p - p.mean()) ** 2).sum())
    return coef, r2, r2s


def boot_fit(D, F, places, seed):
    """D: per-item profiles (n,17); F: per-item papyrus profiles (m,17) pooled for the template (same scroll);
    places: per-item place ids. Template f re-estimated in each redraw from the items' own host papyrus."""
    u, inv = np.unique(places, return_inverse=True); G = [np.flatnonzero(inv == i) for i in range(len(u))]; rr = np.random.default_rng(seed)
    est = fit(D.mean(0), F.mean(0)); bs = []
    for _ in range(NB):
        idx = np.concatenate([G[j] for j in rr.integers(len(G), size=len(G))]); bs.append(fit(D[idx].mean(0), F[idx].mean(0))[0])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); return est, lo, hi


def main(pubf, o211f, outp):
    L = []; say = lambda *a: L.append(' '.join(str(x) for x in a)); J = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), code_md5=md5f(__file__), inputs={'PUB': (pubf, md5f(pubf)), 'O211': (o211f, md5f(o211f))}, kind='EXPLORATORY post-hoc diagnostic, report-only, unproven', fits={})
    A = dict(np.load(pubf)); sc, pl = A['sc'], A['place']
    R = np.load(o211f, allow_pickle=True).item()   # pickle: our own scale.py output in this folder (trusted), md5 recorded above
    say('== EXPLORATORY (post hoc, not pre-registered; report-only, unproven): is the ink-minus-blank depth profile a BRIGHTER sheet or a DEEPER sheet? ==')
    say('   p(z) = a * (-df/dz) + b * (f - mean f) + c; f = the scroll\'s own bare-papyrus depth profile; a in layers (+ = sheet sits deeper at the ink), b = sheet brightening (share of the sheet\'s own contrast)')
    say('   R2 both templates | R2 shift only | R2 brighter only; 95 % ranges: places redrawn, 2,000 draws')
    sets = []
    for s in ('PHerc0139', 'PHerc0814'):
        ix = np.flatnonzero(sc == s); ok = np.isfinite(A['pap_layer_mean'][ix]).all(1); ix = ix[ok]
        sets.append((s, A['real'][ix] - A['bare'][ix], A['pap_layer_mean'][ix], pl[ix]))
        for hv in (0, 1):
            jx = ix[A['half'][ix] == hv]; sets.append((f'{s} half {hv}', A['real'][jx] - A['bare'][jx], A['pap_layer_mean'][jx], pl[jx]))
    def o211(names, v='M'):
        D, F, P = [], [], []
        for nm in names:
            for p in R[nm]['pieces']:
                b = [h[f'bare_{v}'] for h in p['hosts'] if f'bare_{v}' in h and np.all(np.isfinite(h[f'bare_{v}']))]
                fp = [h['pap']['layer_mean'] for h in p['hosts'] if h.get('pap') is not None and np.all(np.isfinite(h['pap']['layer_mean']))]
                rv = p.get(f'real_{v}')
                if not b or not fp or rv is None or not np.all(np.isfinite(rv)): continue
                D.append(np.asarray(rv) - np.mean(b, 0)); F.append(np.mean(fp, 0)); P.append(f'{nm}|{int(p["cy"]) // 512}|{int(p["cx"]) // 512}')
        return np.array(D), np.array(F), np.array(P)
    for lab, names in (('PHerc0211 POOLED (PLACE_E + PLACE_Dm)', ['PLACE_E', 'PLACE_Dm']), ('0211 PLACE_E', ['PLACE_E']), ('0211 PLACE_Dm', ['PLACE_Dm']), ('0211 PLACE_F (re-render of papyrus 1)', ['PLACE_F']), ('0211 PLACE_D (re-render of papyrus 2)', ['PLACE_D'])):
        D, F, P = o211(names)
        if len(D) >= 5: sets.append((lab, D, F, P))
    for i, (lab, D, F, P) in enumerate(sets):
        (coef, r2, r2s), lo, hi = boot_fit(D, F, P, seed=300 + i)
        J['fits'][lab] = dict(items=int(len(D)), places=int(len(np.unique(P))), shift_layers=[float(coef[0]), float(lo[0]), float(hi[0])], brighter=[float(coef[1]), float(lo[1]), float(hi[1])], offset=[float(coef[2]), float(lo[2]), float(hi[2])], r2_both=float(r2), r2_shift_only=float(r2s[0]), r2_brighter_only=float(r2s[1]))
        say(f'  {lab:38s} shift a {coef[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] layers | brighter b {coef[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] | offset c {coef[2]:+.3f} [{lo[2]:+.3f}, {hi[2]:+.3f}] | R2 {r2:.2f} / {r2s[0]:.2f} / {r2s[1]:.2f} | {len(D)} items, {len(np.unique(P))} places')
    say('  READ: 0139 should come out "brighter" (b > 0) if the test means anything; caveats: post hoc, smooth 17-point profiles fit templates easily,')
    say('  a sub-layer shift is also what a mesh that follows the sheet slightly differently at reader-found places would give; readers chose the 0211 pieces.')
    open(outp + '.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(outp + '.json', 'w'), indent=1); print('\n'.join(L))


if __name__ == '__main__':
    main(*sys.argv[1:4])
