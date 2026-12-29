"""CHECKER: is the rB (rms B_s - B_t, layers 6..21) trend confounded by source texture contrast? exec's chk_twin_an.py; segment-block CIs; standardised predictors."""
import io, contextlib, numpy as np
ROOT_ = 'LABS/first_painters/'
with contextlib.redirect_stdout(io.StringIO()): exec(open(ROOT_ + 'code/chk_twin_an.py').read())
Z = {}
for r in Tw:
    k = (r['comp'], r['k'])
    if k not in Z:
        x = np.load(ROOT_ + f'data/cbank/c3all_blank_chk/{r["comp"]}.npz')[f'Rb{r["k"]}'][6:22].astype(np.float32); Z[k] = float(np.sqrt((x ** 2)[:, (x != 0).any(0)].mean()))
def reg(y, P, L):
    i = np.array([SI[r['seg']] for r in L]); P = np.c_[np.ones(len(y)), P]; G = np.stack([P[i == j].T @ P[i == j] for j in range(NS)]); h = np.stack([P[i == j].T @ y[i == j] for j in range(NS)]); o = np.linalg.solve(G.sum(0), h.sum(0))
    bs = np.array([np.linalg.lstsq(np.tensordot(c, G, 1), c @ h, rcond=None)[0] for c in CN]); return [(round(float(o[j]), 3), ci(bs[:, j])) for j in range(P.shape[1])]
zs = lambda v: (v - v.mean()) / v.std(); d = np.array([r['s'] - ix['spot'][ky(r)]['s'] for r in Tw]); rB = np.array([r['rB'] for r in Tw]); dB = np.array([r['dB'] for r in Tw]); sd = np.array([Z[(r['comp'], r['k'])] for r in Tw]); sp = np.array([ix['spot'][ky(r)]['s'] for r in Tw])
print('corr rB-source texture rms', round(np.corrcoef(rB, sd)[0, 1], 2)); print('shift ~ rB', reg(d, zs(rB)[:, None], Tw)); print('shift ~ rB + source rms + signed dB + spot score', reg(d, np.c_[zs(rB), zs(sd), zs(dB), zs(sp)], Tw))
P_ = [r for r in Tw if ky(r) in ix['near']]; y = np.array([r['s'] - ix['near'][ky(r)]['s'] for r in P_]); x = np.array([r['rB'] - ix['near'][ky(r)]['rB'] for r in P_])
print('same spot: far - near score ~ (rB far - rB near): n', len(P_), 'intercept, slope per 10 grey', reg(y, x[:, None] / 10, P_))
ne = [r for r in R if r['kind'] == 'near']; v = np.array([r['rB'] for r in ne]); dn = np.array([r['s'] - ix['spot'][ky(r)]['s'] for r in ne]); lo = v <= np.percentile(v, 33); print('near twins, lowest rB third (med %.1f): shift' % np.median(v[lo]), fm(wm(dn[lo], [r for r, q in zip(ne, lo) if q])))
