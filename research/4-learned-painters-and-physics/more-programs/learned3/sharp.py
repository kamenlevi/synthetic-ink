""""""
import sys; s = sys.argv[1]; H3 = 'LABS/learned3'; src = open(f'{H3}/code/fibre.py').read(); exec(src.split("O = []\nfor i in range")[0]); ARMS = ('real', 'near', 'v9', 'sharp', 'half')
def sharp(h, p, sd, m, share=1.):
    """h host, p version 9 (96, 96, 17) -> the coarse part of p with the host's own fine detail turned up to p's fine strength"""
    fh, fp = fine(h), fine(p); a = np.sqrt(fp[m].var(0) / (fh[m].var(0) + 1e-3)); w = np.interp(sd, (-2, 4), (1, 0)).astype(np.float32)[..., None]; d = p - h; y = h + d - share * fine(d) + share * w * (a - 1) * fh; return np.clip(np.rint(y), 1, 255).astype(np.float32)
O = []
for i in range(S.n): X = S.x(i); m = core(S.sd[i])[c, c]; r, h, p = [np.ascontiguousarray(np.moveaxis(a[:, c, c], 0, -1)).astype(np.float32) for a in (X[0], X[1], P[i])]; O.append([f(y, m) for y in (r, h, p, sharp(h, p, S.sd[i][c, c], m), sharp(h, p, S.sd[i][c, c], m, .5))])
O = np.nan_to_num(np.array(O, np.float32)); pl = S.place; import grain as Q; J2 = Q.mine('judge2'); X = J2.prep(O.reshape(S.n, 5, -1)); J1 = Q.mine('judge'); u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng(921500); WW = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(1000)]).astype(float); yy = np.r_[np.zeros(len(pl)), np.ones(len(pl))]; R = {}
for a in (2, 3, 4): sc = J2.judge(X[:, a], X[:, 0], pl)[0]; v = sc.T.ravel(); R[a] = (J1.auc(v, yy), J1.auc(v, yy, np.concatenate([WW, WW], 1)))
np.savez(f'{H3}/big/SHARP_{s}.npz', f=O, place=pl); print(f'side {s}, {S.n} letters, {len(u)} places; same redraws for all arms')
for a in (2, 3, 4):
    d = R[a][1] - R[2][1]; lo, hi = np.quantile(d, (.025, .975)); print(f'  {ARMS[a]:6s} against real: %.3f [%.3f, %.3f]' % (R[a][0], *np.quantile(R[a][1], (.025, .975))), '' if a == 2 else f'| minus version 9 {R[a][0] - R[2][0]:+.3f} [{lo:+.3f}, {hi:+.3f}] | ' + ('BETTER' if hi < 0 else 'WORSE' if lo > 0 else 'NO DIFFERENCE SHOWN'))
for k in (1, 2, 6): print(f'  {NAMES[k]:6s} layers 6-12, minus near:', ' '.join(f'{ARMS[a]} {(O[:, a, k, 6:13] - O[:, 1, k, 6:13]).mean():+.4f}' for a in (0, 2, 3, 4)))
