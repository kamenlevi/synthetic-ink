""""""
import sys; AE = sys.argv[1:]; sys.argv = ['x', 'none']; exec(open('LABS/seen/code/cracks.py').read().rsplit('if __name__ ==', 1)[0]); LL = range(4, 14, 1); T_ = np.arange(-5, 6); yy, xx = np.meshgrid(T_, T_, indexing='ij'); KL, KS = [], []
for a in range(8): t = np.pi * a / 8; u, v = xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t); e = np.exp(-v ** 2 / 2 / .8 ** 2 - u ** 2 / 2 / 2. ** 2); l = (1 - v ** 2 / .64) * e; s = v * e; KL.append(((l - l.mean()) / np.abs(l - l.mean()).sum()).astype(np.float32)); KS.append(((s - s.mean()) / np.abs(s - s.mean()).sum()).astype(np.float32))
NM = ['bright lines, strongest 1 %', 'dark lines, strongest 1 %', 'steps, strongest 1 %', 'bright lines, typical', 'dark lines, typical', 'steps, typical', 'strong lines lying across the fibres (over 45 degrees)', 'dark lines same place in next layer']
def st9(X, k):
    o = []; prev = None; W = k[14:114, 14:114]
    for l in LL:
        x = X[14:114, 14:114, l].astype(np.float32); f = (x - g_(x, 2.))[W].std() + 1e-3; L_ = np.stack([cv2.filter2D(x, -1, q) for q in KL]) / f; S_ = np.abs(np.stack([cv2.filter2D(x, -1, q) for q in KS])).max(0) / f; br, dk = L_.max(0), (-L_).max(0); an = np.abs(L_).argmax(0) * np.pi / 8; b = g_(x, 2.); gy, gx = np.gradient(b); J = [g_(z, 4.) for z in (gy * gy, gx * gx, gy * gx)]; th = .5 * np.arctan2(2 * J[2], J[1] - J[0]) + np.pi / 2; am = np.abs(L_).max(0); top = W & (am >= np.quantile(am[W], .9)); cr = np.cos(2 * (an[top] - th[top])) < 0; dn = (dk[W] - dk[W].mean()) / dk[W].std()
        o.append([np.quantile(br[W], .99), np.quantile(dk[W], .99), np.quantile(S_[W], .99), br[W].mean(), dk[W].mean(), S_[W].mean(), cr.mean(), np.nan if prev is None else (dn * prev).mean()]); prev = dn
    return np.nanmean(np.array(o), 0)
if __name__ == '__main__':
    if AE[0] != 'read':
        S = side(); R = []
        for i in S.J[int(AE[0]):int(AE[1])]: n, V, k, M, b = probes(S, i, None); D = dict(zip(n, V)); arms = ['real', 'near', 'far1', 'crack5', 'crack10', 'plate3', 'plate6', 'step3', 'step6', 'bend4', 'half'][:9]; R.append([st9(np.moveaxis(D[a], 0, -1), k) for a in arms])
        np.savez(f'{ROOT}/out/EDGES_{AE[0]}.npz', r=np.array(R), arms=np.array(arms), place=S.place[S.J[int(AE[0]):int(AE[1])]])
    else:
        import glob; Z = [np.load(f) for f in sorted(glob.glob(f'{ROOT}/out/EDGES_*.npz'))]; R = np.concatenate([z['r'] for z in Z]); pl = np.concatenate([z['place'] for z in Z]).astype(str); a = [str(x) for x in Z[0]['arms']]; sys.path[:0] = ['LABS/learned/code']; from read_clear import Boot; B = Boot(pl); print('letters', len(R), 'places', len(set(pl)), '| each minus the near bare spot, in units of the bare spots\' own spread (near and far); everything divided by the fine strength first')
        for s, n in enumerate(NM): u = R[:, [1, 2], s].std(); print(f'  {n:55s} ' + ' | '.join(f'{x} ' + '%+.2f [%+.2f, %+.2f]' % B((R[:, j, s] - R[:, 1, s]) / u)[:3] for j, x in enumerate(a) if x != 'near'))
