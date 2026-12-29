"""Reference B split by fold and by scroll: is real ink equally strong in the windows each painter learned from? Same q (B's mean real profile) and unit as absink.py. Places bootstrapped."""
import numpy as np
Z = np.load('LABS/first_painters/data/cgen51/power/REF51.npz'); r = Z['kind'] == 'real'; R = Z['prof'][r].mean(0); ink = Z['prof'][r].mean(0) - Z['prof'][~r].mean(0); s = Z['prof'] @ R / (ink @ R); rng = np.random.default_rng(0); sc = np.array([next((c for c in ('0139', '0814') if c in str(w)), 'other') for w in Z['win']]); same = Z['same'].astype(bool)
def row(nm, m):
    pl = np.unique(Z['place'][m]); g = np.searchsorted(pl, Z['place']); o = []
    if not (m & r).any(): return
    A = [np.bincount(g[k], w, len(pl)) for k in (m & r, m & ~r) for w in (s[k], None)]; f = lambda w: (w @ A[0]) / (w @ A[1]) - (w @ A[2]) / (w @ A[3]); v = f(rng.multinomial(len(pl), np.full(len(pl), 1 / len(pl)), 4000).astype(float)); p = Z['prof'][m & r].mean(0) - Z['prof'][m & ~r].mean(0); print(f'{nm:34s} letters {int((m & r).sum()):5d} places {len(pl):4d}  real ink {f(np.ones(len(pl))):.2f} [{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]  shape corr with the whole {np.corrcoef(p, ink)[0, 1]:.2f}', [round(float(x), 1) for x in p])
al = np.ones(len(s), bool); print('folds', np.unique(Z['fold']).tolist(), 'scrolls', np.unique(sc).tolist()); row('all', al); row('all, same-window blanks', r | same)
for f in np.unique(Z['fold']):
    row(f'fold {f}', Z['fold'] == f)
    for c in np.unique(sc): row(f'fold {f} scroll {c}', (Z['fold'] == f) & (sc == c))
for c in np.unique(sc): row(f'scroll {c}', sc == c)
