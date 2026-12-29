"""lab ink0211 read_twin.py: the words of the test page. Same letters, same outlines, two scans: arm order letter / near / far1 / far2."""
import os, sys, glob
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1); sys.path.insert(0, 'LABS/fine/code'); from meas import G, SIG, NB
H = 'LABS/ink0211'; F = 'LABS/fine/big'; NZ = 109; GOOD = .6
def one(X, core, deep, ring):
    """X (17, H, W) -> fine^2 (17), bands (8, 17), mean core / deep / ring (3, 17), fine px (core, 17)"""
    x = np.moveaxis(X, 0, -1).astype(np.float32); g = [x] + [G(x, s) for s in SIG]; f = x - g[4]; av = lambda k: x[k].mean(0) if k.sum() >= 40 else np.full(17, np.nan); return (f[core] ** 2).mean(0), np.stack([((g[i] - g[i + 1])[core] ** 2).mean(0) for i in range(NB)]), np.stack([av(core), av(deep), av(ring)]), f
def stats(TD=f'{H}/big/twin', out=f'{H}/out/TWIN.npz'):
    M = np.load(f'{F}/FM_clearS.npz'); Z = np.load(f'{F}/F_clearS.npy', mmap_mode='r'); sdA, badA = M['sd'], M['bad']; box = np.zeros((128, 128), bool); box[32:96, 32:96] = True; O = {k: [] for k in ('idx', 'fine', 'band', 'mean', 'corr', 'shift', 'prof')}
    for fn in sorted(glob.glob(f'{TD}/T_*.npz')):
        T = np.load(fn); XX = T['X']
        for n, i in enumerate(T['idx']):
            sd = sdA[i]; core = (sd <= -2) & box; core = core if core.sum() >= 40 else (sd <= 0) & box; deep = sd <= -9; ring = (sd > 5) & (sd <= 16) & ~badA[i]; r = [[], [], [], []]
            for a in range(4): p, q = one(np.array(Z[i, a]), core, deep, ring), one(XX[n, a], core, deep, ring); r[0].append([p[0], q[0]]); r[1].append([p[1], q[1]]); r[2].append([p[2], q[2]]); u, v = p[3][core], q[3][core]; u, v = u - u.mean(0), v - v.mean(0); r[3].append((u * v).sum(0) / np.sqrt((u * u).sum(0) * (v * v).sum(0) + 1e-9))
            for k, v in zip(('fine', 'band', 'mean', 'corr'), r): O[k].append(v)
            O['idx'].append(i); O['shift'].append(T['shift'][n]); O['prof'].append(T['prof'][n])
    i = np.array(O['idx']); np.savez(out, **{k: np.array(v, np.float32) for k, v in O.items() if k != 'idx'}, idx=i, place=M['place'][i].astype(str), scroll=M['scroll'][i].astype(str), win=M['win'][i].astype(str)); print('patches', len(i))
class Boot:
    def __init__(s, place, n=2000): u, ix = np.unique(place, return_inverse=True); g = np.random.default_rng(930020); s.W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(n)]).astype(float)
    def __call__(s, v): k = np.isfinite(v); w = s.W[:, k]; b = (w @ v[k]) / np.maximum(w.sum(1), 1); return float(v[k].mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))
def seg(v, win):
    """mean of segment means, t interval"""
    from scipy.stats import t as T; k = np.isfinite(v); g = np.array([w.split('_')[2] for w in win])[k]; m = np.array([v[k][g == u].mean() for u in np.unique(g)]); n = len(m); h = T.ppf(.975, n - 1) * m.std(ddof=1) / n ** .5 if n > 1 else np.inf; return float(m.mean()), float(m.mean() - h), float(m.mean() + h), n
t = lambda q, d=3: f'{q[0]:+.{d}f} [{q[1]:+.{d}f}, {q[2]:+.{d}f}]'; SC = ('0211-type scan', 'fine scan')
def table(Z, scroll):
    sc_ = Z['scroll'] == scroll; print(f"\n{scroll}: line-up under {GOOD}: " + ', '.join(f"{n} {(Z['shift'][sc_][:, a, 0] < GOOD).sum()} of {sc_.sum()}" for a, n in enumerate(('letters', 'near bare', 'far 1', 'far 2')))); ok = sc_ & (Z['shift'][:, :2, 0].min(1) >= GOOD); z = {k: Z[k][ok] for k in ('fine', 'band', 'mean', 'corr', 'shift', 'prof', 'place', 'win')}; B = Boot(z['place']); print(f"\n## {scroll}: {ok.sum()} of {(Z['scroll'] == scroll).sum()} patches lined up (correlation of the two scans {GOOD} or more), {len(set(z['place']))} places; median correlation {np.median(z['shift'][..., 0]):.2f}")
    lr = lambda e, c, l: .5 * np.log(z[e][:, 0, c][..., l].mean(-1) / z[e][:, 1, c][..., l].mean(-1)); A = {}
    for nm, l in (('4-7', slice(4, 8)), ('8-12', slice(8, 13)), ('13-16', slice(13, 17))):
        v = [lr('fine', c, l) for c in (0, 1)]; A[nm] = [B(x) for x in v] + [B(v[1] - v[0])]; S_ = [seg(x, z['win']) for x in v] + [seg(v[1] - v[0], z['win'])]; A[nm + 's'] = S_; print(f'   by segment ({S_[0][3]}): {SC[0]} {t(S_[0])} | {SC[1]} {t(S_[1])} | fine minus 0211-type {t(S_[2])}'); pb = [B(.5 * np.log(z['fine'][:, 2, c][:, l].mean(-1) / z['fine'][:, 3, c][:, l].mean(-1))) for c in (0, 1)]; print(f'FINE letter / bare, layers {nm}: {SC[0]} {t(A[nm][0])} | {SC[1]} {t(A[nm][1])} | fine minus 0211-type {t(A[nm][2])} | far spot against far spot {t(pb[0])}, {t(pb[1])}')
    for b in range(NB): print(f'  band {([0] + SIG)[b]}-{SIG[b]} px, 8-12: ' + ' | '.join(f'{SC[c]} {t(B(lr("band", c, slice(8, 13))[:, b] if lr("band", c, slice(8, 13)).ndim == 2 else lr("band", c, slice(8, 13))))}' for c in (0, 1)))
    m = z['mean']; sc = [np.ptp(np.nanmean(m[:, 1:, c, 0], (0, 1))) for c in (0, 1)]; print('bare sheet, brightest minus darkest layer:', [round(float(x), 1) for x in sc], 'grey; below, brightness is given in % of it'); print('layer | letter - near: 0211-type | fine scan || letter against its own ring, minus bare: 0211-type | fine')
    for l in range(17): f = lambda c: (m[:, 0, c, 0, l] - m[:, 1, c, 0, l]) / sc[c] * 100; g = lambda c: ((m[:, 0, c, 0, l] - m[:, 0, c, 2, l]) - np.nanmean(m[:, 1:, c, 0, l] - m[:, 1:, c, 2, l], 1)) / sc[c] * 100; print(f'{l:2d} | {t(B(f(0)), 0)} | {t(B(f(1)), 0)} || {t(B(g(0)), 0)} | {t(B(g(1)), 0)}')
    c = z['corr'][:, 1:]; print('do the two scans show the same fine detail on bare papyrus? px correlation per layer', np.nanmean(c, (0, 1)).round(2).tolist(), '| on letters', np.nanmean(z['corr'][:, 0], 0).round(2).tolist())
    # depth at 2.4 um, layers counted in the 0211-type scan's own index
    p = z['prof']; dz = z['shift'][..., 1]; ax = np.arange(0, 17, .25); q = np.full(p.shape[:3] + (len(ax),), np.nan)
    for i in range(len(p)):
        for a in range(4): pos = NZ / 2 + (ax + 6 - 13.5 + dz[i, a]) * 9.362 / 2.399 - .5; q[i, a] = [np.interp(pos, np.arange(NZ), r) if np.isfinite(r).all() else np.full(len(ax), np.nan) for r in p[i, a]]
    print('at 2.4 um depth steps: layer | bare | letter against own ring minus bare, % of the sheet contrast | FINE letter / bare'); s2 = np.ptp(np.nanmean(q[:, 1:, 0], (0, 1)))
    for j in range(0, len(ax), 2): g = ((q[:, 0, 0, j] - q[:, 0, 2, j]) - np.nanmean(q[:, 1:, 0, j] - q[:, 1:, 2, j], 1)) / s2 * 100; print(f'{ax[j]:5.2f} | {np.nanmean(q[:, 1:, 0, j]):.0f} | {t(B(g), 0)} | {t(B(.5 * np.log(q[:, 0, 3, j] / q[:, 1, 3, j])))}')
    return A
def word(A):
    hid, low = A[1][1] > 0 and A[2][1] > 0, A[1][2] < .10; return 'SMALL (there, but under +.10)' if hid and low else 'THE SCAN HIDES IT' if hid else 'IT IS THE SCROLL' if low else "CAN'T TELL"
def test():
    """known answers on real coarse patches: (1) the 'fine scan' is the coarse one itself: every difference 0, px correlation 1; (2) letters' fine detail raised by 15 % in the core, brightness +5 at layers 8-12: found back"""
    import tempfile; M = np.load(f'{F}/FM_clearS.npz'); Z = np.load(f'{F}/F_clearS.npy', mmap_mode='r'); d = tempfile.mkdtemp(); I = np.flatnonzero(M['scroll'] == 'PHerc0139')[::3]; X = np.array(Z[I]); s1 = np.ones((len(I), 4, 4)); pr = np.full((len(I), 4, 4, NZ), np.nan)
    for tag in ('same', 'planted'):
        if tag == 'planted':
            for n, i in enumerate(I): x = np.moveaxis(X[n, 1], 0, -1).astype(np.float32); f = x - G(x, 2.); k = (M['sd'][i] <= 0)[..., None]; lay = (np.arange(17) >= 8) & (np.arange(17) <= 12); X[n, 0] = np.moveaxis(np.clip(np.rint(x + .165 * f * k + 5. * k * lay), 0, 255), -1, 0)
        np.savez(f'{d}/T_x.npz', X=X, shift=s1, idx=I, prof=pr); stats(d, f'{d}/T.npz'); print('----', tag); table(dict(np.load(f'{d}/T.npz')), 'PHerc0139')
if __name__ == '__main__':
    if sys.argv[1] == 'stats': stats()
    elif sys.argv[1] == 'test': test()
    else:
        Z = dict(np.load(f'{H}/out/TWIN.npz')); R = table(Z, 'PHerc0139'); w = [word(R[k]) for k in ('8-12', '8-12s')]; print('\nWORD (0139, the test page 2d370420 + Amendment 1): places', w[0], '| segments', w[1], '| final:', w[0] if w[0] == w[1] else "CAN'T TELL"); table(Z, 'PHerc0814'); print('0814: 2 places, no word')
