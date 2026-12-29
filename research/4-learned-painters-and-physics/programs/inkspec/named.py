"""lab inkspec named.py (the test page): run HALF | read. No reader."""
import sys, time, resource; from build import *
KK = (10, 30, 100, 300); B = 'DISK/Prizes/inkspec'; WL = ((2, 3), (3, 4.5), (4.5, 7), (7, 12), (12, 40)); LY = ((0, 4), (4, 8), (8, 11), (11, 14), (14, 17))
def one(Z, m, b, T):
    X = (Z - HB_(Z, 8.)) / b; P = patchset(X, m).astype(np.float32); r = []
    for key in ('da', 'va'): r.append(((P @ T[key]) ** 2).mean(0))
    w = np.where(m[..., None], (Z - HB_(Z, 20.)) / b, 0)[18:110, 18:110]; F = np.abs(np.fft.fft2(w, axes=(0, 1))) ** 2; f = np.fft.fftfreq(92); q = np.hypot(f[:, None], f[None]); q = 1 / np.maximum(q, 1e-6)
    return np.concatenate(r), np.array([[F[(q >= a) & (q < c)][:, l0:l1].mean() for a, c in WL] for l0, l1 in LY])
def run(h):
    S, J = letters(); T = np.load(f'{B}/PATTERNS_{h}.npz'); T = {k: T[k] for k in T.files}; E, M, I = [], [], []
    for i in J:
        if int(S.tune[i]) != h: continue
        L, N, F, G2 = get(S, i); a, b = S.st[S.win[i]]; m = (S.sd[i] <= 0) & (L > 0).all(-1) & (F > 0).all(-1) & (G2 > 0).all(-1); x = [one(Z, m, b, T) for Z in (L, F, G2)]; E.append([q[0] for q in x]); M.append([q[1] for q in x]); I.append(i)
    np.savez(f'{ME}/out/NAMED_{h}.npz', e=np.array(E), m=np.array(M), idx=I, place=S.place[I], lam=T['lam_d']); print('half', h, len(I), 'letters', round(time.process_time(), 1), 's, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def boot(x, pl, g, n=2000):
    u, k = np.unique(pl, return_inverse=True); s = np.bincount(k, x); c = np.bincount(k); w = g.multinomial(len(u), np.ones(len(u)) / len(u), n); y = (w @ s) / (w @ c); return f'{x.mean():+.2f} [{np.percentile(y, 2.5):+.2f}, {np.percentile(y, 97.5):+.2f}]', np.percentile(y, 2.5), np.percentile(y, 97.5)
def words(D):
    g = np.random.default_rng(910700); w = {}
    for h, Z in D.items():
        e, pl, lam = Z['e'], Z['place'], Z['lam']
        for z, nm in ((0, 'ink'), (2, 'CONTROL other bare')):
            for t, o in (('d', 0), ('v', 300)):
                for K in KK:
                    a, b = e[:, z, o:o + K], e[:, 1, o:o + K]; r = np.log((a / e[:, 1:, o:o + K].mean((0, 1))).mean(1)) - np.log((b / e[:, 1:, o:o + K].mean((0, 1))).mean(1)); A = boot(r, pl, g); R = boot((r > 0).astype(float), pl, g); s = f'half {h} {nm:18s} {t} first {K:3d}: ratio e^{A[0]}, more than its own bare in {R[0]}'
                    if t == 'd': c = 1 - 1 / np.maximum(lam[:K], .2); s0 = lambda q: (q / e[:, 1:, :K].mean((0, 1))) @ c; q = boot((s0(a) > s0(b)).astype(float), pl, g); s += f', odds {q[0]}'; w[h, z, K] = (A, q)
                    print(s)
        x = np.log(Z['m'][:, 0]) - np.log(Z['m'][:, 1]); print('  excess by layers (rows 0-3, 4-7, 8-10, 11-13, 14-16) and wave length 2-3, 3-4.5, 4.5-7, 7-12, 12-40 px'); [print('  ', '  '.join(boot(x[:, r, c], pl, g)[0] for c in range(5))) for r in range(5)]
    ok = all(w[h, 2, 100][0][1] < 0 < w[h, 2, 100][0][2] and w[h, 2, 100][1][1] < .5 < w[h, 2, 100][1][2] for h in D); L = np.log(1.1); v = 'NO WORD' if not ok else 'NAMED' if all(w[h, 0, 100][0][1] > L and w[h, 0, 100][1][1] > .6 for h in D) else 'NOT NAMED' if all(w[h, 0, 100][0][2] < L for h in D) else 'UNCLEAR'; print('WORD:', v); return v
def test():
    g = np.random.default_rng(1)
    def mk(up, bad=0): return {h: dict(e=np.exp(g.normal(0, .3, (60, 3, 1)) + g.normal(0, .3, (60, 3, 600)) + np.array([up, 0, bad])[None, :, None]), m=np.exp(g.normal(0, .2, (60, 3, 5, 5))), place=np.arange(60) // 2, lam=np.full(300, 1.5)) for h in (0, 1)}
    import io, contextlib; r = []
    for a, want in (((.5,), 'NAMED'), ((-.1,), 'NOT NAMED'), ((.5, .5), 'NO WORD')):
        with contextlib.redirect_stdout(io.StringIO()): got = words(mk(*a))
        r.append(got == want); print('PASS' if r[-1] else 'FAIL', want, got)
if __name__ == '__main__': a = sys.argv; run(int(a[2])) if a[1] == 'run' else test() if a[1] == 'test' else words({h: np.load(f'{ME}/out/NAMED_{h}.npz') for h in (0, 1)})
