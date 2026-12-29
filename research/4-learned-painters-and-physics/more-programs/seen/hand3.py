""""""
import sys, os; mode = sys.argv[1]; av3 = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['LABS/fine/code', 'LABS/learned/code']
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '1'
import hand as HD; from hand import *; import glob, time
SEEN = 'LABS/seen'; NC = 4; QS = np.linspace(.005, .995, 100); s96 = slice(16, 112); USE = ('H', 'K')
def scale(v, Pp): a, m, b = np.percentile(v[:, ::8, ::8][:, Pp[::8, ::8]], [25, 50, 75]); return float(m), float(max(b - a, 1))          # the training rule
def rate(ms, o, t, st):
    """(readers, 4 crops, 4 px groups, 100) quantiles of the smoothed map: all core px, and core px by teacher value"""
    import torch; core = ((o['sd'] <= -2) & cen(BOX))[s96, s96]; tt = t[s96, s96]; G_ = [core, core & (tt >= 208), core & (tt >= 128) & (tt < 208), core & (tt < 128)]; x = (torch.from_numpy(o['X'][:, :, s96, s96].astype(np.float32)) - st[0]) / st[1]; R = np.full((len(ms), 4, 4, 100), np.nan, np.float32)
    for r, (m, sm) in enumerate(ms):
        with torch.no_grad(): p = np.concatenate([torch.sigmoid(m(q)).numpy() for q in x.split(2)])
        for a in range(4):
            q = sm(p[a])
            for g, k in enumerate(G_):
                if k.sum() >= 60: R[r, a, g] = np.quantile(q[k], QS)
    return R
def go(ch):
    os.path.exists(f'{SEEN}/EXT_YES_HAND.txt') or stop('no the judge yes on file'); import torch, proof as P; torch.set_num_threads(1); t0 = time.time(); ms = [(lambda q: (q[0], q[1].smooth))(P.reader(s)) for s in (511, 512, 513)]; K = LB.Kit(HALF['B']); sv = rows(f'{K.kit}/sv_0.npy'); W = sorted(LB.windows(HALF['B']), key=lambda w: (w['seg'], w['win'])); O = {a: ([], []) for a in USE}
    for wi, w in list(enumerate(W))[ch::NC]:
        ink, sup = hand(w)
        if sup.mean() < .01 or not ink.any(): continue
        t, Pp = K.get(w); assert ink.shape == t.shape; v = sv(K.st[w['win']][1]); st = scale(v, Pp); out = {a: [] for a in ARM}; window(v, t, Pp, ink, sup, wi, out)
        for a in USE: [(O[a][0].append(rate(ms, o, tt, st)), O[a][1].append(w['place'])) for o, tt in out[a]]
    np.savez(f'{SEEN}/out/H3_{ch}.npz', **{f'{a}_r': np.array(O[a][0]).reshape(-1, 3, 4, 4, 100) for a in USE}, **{f'{a}_p': np.array(O[a][1], dtype=str) for a in USE}); print('chunk', ch, {a: len(O[a][1]) for a in USE}, f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def ranks(r):
    """(n, readers, crops, groups, 100) -> mean rank (n, crops, groups) in the pool of this arm's own bare core px"""
    E = []
    for s in range(r.shape[1]): pool = np.sort(r[:, s, 1:4, 0][np.isfinite(r[:, s, 1:4, 0]).all(-1)].ravel()); q = np.nan_to_num(r[:, s]); e = (np.searchsorted(pool, q, 'left') + np.searchsorted(pool, q, 'right')).mean(-1) / 2 / len(pool); e[~np.isfinite(r[:, s]).all(-1)] = np.nan; E.append(e)
    return np.mean(E, 0)
def report(R):
    E = {a: ranks(R[a][0]) for a in USE}; pl = {a: R[a][1] for a in USE}; D = {a: E[a][:, 0, 0] - E[a][:, 1, 0] for a in USE}; both = sorted(set(pl['H'][np.isfinite(D['H'])]) & set(pl['K'][np.isfinite(D['K'])])); f = lambda x: '%+.3f [%+.3f, %+.3f]' % x[:3]
    for a in USE: B = RC.Boot(pl[a]); print(a, len(pl[a]), 'patches', len(set(pl[a])), 'places | real - near', f(B(D[a])), '| near - far', f(B(E[a][:, 1, 0] - E[a][:, 2:4, 0].mean(1))))
    B = RC.Boot(pl['H']); [print('  H, px where the teacher says', n, '|', int(np.isfinite(E['H'][:, 0, g] - E['H'][:, 1, g]).sum()), 'patches |', f(B(E['H'][:, 0, g] - E['H'][:, 1, g]))) for g, n in ((1, '208 or more'), (2, '128 to 208'), (3, 'under 128'))]
    S = {a: np.array([[np.nansum(D[a][pl[a] == p]), np.isfinite(D[a][pl[a] == p]).sum()] for p in both]) for a in USE}; share = lambda i: (S['H'][i, 0].sum() / S['H'][i, 1].sum()) / (S['K'][i, 0].sum() / S['K'][i, 1].sum()); g = np.random.default_rng(920000); d = [share(g.integers(0, len(both), len(both))) for _ in range(4000)] if both else [0]; v, lo, hi = share(np.arange(len(both))) if both else np.nan, *np.quantile(d, (.025, .975)); pb = max(abs(np.nanmean(E[a][:, 1, 0] - E[a][:, 2:4, 0].mean(1))) for a in USE)
    w = 'TOO FEW' if len(both) < 15 else 'NO WORD: bare spots differ' if pb >= .1 else 'MOSTLY INK' if lo > .75 else 'PART CHOICE, OR ROUGH OUTLINES' if hi < .75 else 'UNCLEAR'; print(f'kept share = H / K over {len(both)} shared places: {v:.2f} [{lo:.2f}, {hi:.2f}] | {w}'); return w
def read():
    F = [f'{SEEN}/out/H3_{c}.npz' for c in range(NC)]; all(map(os.path.exists, F)) or stop('pieces missing'); Z = [np.load(q) for q in F]; report({a: (np.concatenate([z[f'{a}_r'] for z in Z]), np.concatenate([z[f'{a}_p'] for z in Z])) for a in USE})
def test():
    g = np.random.default_rng(5); ok = []; ink = np.zeros((1024, 1024), bool)
    for k in range(4): ink[180 + 170 * k:210 + 170 * k, 150:480] = True
    n = np.stack([cv2.GaussianBlur(g.normal(0, 1, ink.shape).astype(np.float32), (0, 0), 1.) for _ in range(17)]); v = np.clip(100 + 12 * n / n.std() + 30 * ink, 1, 255).astype(np.uint8); t = np.where(ink, 230, 0).astype(np.uint8); t[180:210] = 0; sup = np.zeros(ink.shape, bool); sup[:, 80:960] = True; out = {a: [] for a in ARM}; window(v, t, np.ones(ink.shape, bool), ink, sup, 0, out); st = scale(v, np.ones(ink.shape, bool)); ms = [(lambda x: x[:, 9] - 1.5, lambda p: p)]; R = {a: np.array([rate(ms, o, tt, st) for o, tt in out[a]]) for a in USE}; e = {a: ranks(R[a]) for a in USE}
    ok += [('hand arm keeps the stroke the teacher missed', len(out['H']) > len(out['K']) > 0), ('a reader that sees brightness ranks both arms near the top', all(np.nanmean(e[a][:, 0, 0]) > .95 for a in USE)), ('px under 128 only in the hand arm', np.isfinite(e['H'][:, 0, 3]).any() and not np.isfinite(e['K'][:, 0, 3]).any())]
    def made(h, k, far=0., np_=30): pl = np.array([f'p{i % np_}' for i in range(120)]); m = lambda up: np.clip(g.normal(.5, .02, (120, 3, 4, 4, 100)) + np.array([up, 0, far, far])[None, None, :, None, None] * np.ones((120, 1, 1, 1, 1)), 0, 1); return dict(H=(m(h), pl), K=(m(k), pl))
    for nm, a, want in (('equal', (.3, .3), 'MOSTLY INK'), ('hand ink scores nothing', (.0, .3), 'PART CHOICE, OR ROUGH OUTLINES'), ('bare spots differ', (.3, .3, .1), 'NO WORD: bare spots differ'), ('ten places', (.3, .3, 0., 10), 'TOO FEW')): ok.append((f'planted: {nm} -> {want}', report(made(*a)) == want))
    [print('PASS' if b else 'FAIL', q) for q, b in ok]; sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': dict(go=lambda: go(int(av3[1])), read=read, test=test)[mode]()
