"""Report-only: depth shape of the painted ink (w 1, mid + strong, unseen windows) against each scroll's own mean real ink (REF51, real - blank). CI: components of the painted letters and real places, jointly, 2,000 draws. Correlation over 17 layers; also the layer of the painted peak."""
import numpy as np
R = np.load('LABS/first_painters/data/cgen51/power/REF51.npz'); Z = np.load('DISK/prizes_renders/the painter lab/cgen5_deltaw/run/PROFILES.npz'); s = lambda a: np.array([next((c for c in ('0139', '0814') if c in str(w)), 'other') for w in a]); rs, r, rg = s(R['win']), R['kind'] == 'real', np.random.default_rng(0)
def m(P, g, W): u, i = np.unique(g, return_inverse=True); a = np.zeros((len(u), 17)); n = np.zeros(len(u)); np.add.at(a, i, P.astype(float)); np.add.at(n, i, 1); w = np.vstack([np.ones(len(u)), rg.multinomial(len(u), np.full(len(u), 1 / len(u)), W)]); return (w @ a) / (w @ n)[:, None]
def ink(k): return m(R['prof'][k & r], R['place'][k & r], 2000) - m(R['prof'][k & ~r], R['place'][k & ~r], 2000)
def cc(a, b): a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
for f in (0, 1):
    k = (Z['fold'] == f) & (Z['part'] == 'inner') & (Z['st'] != 'faint') & (Z['setting'] == 'w 1'); zs = s(Z['win'])
    for c in ('all', '0139', '0814'):
        j = k & ((zs == c) | (c == 'all')); n = len(set(Z['comp'][j]))
        if n < 2: print(f'model {f} on {c}: {int(j.sum())} letters, {n} component(s): not read'); continue
        D = m(Z['prof'][j], Z['comp'][j], 2000); print(f'model {f} on {c}: {int(j.sum())} letters, {n} comp., painted peak at layer {int(D[0].argmax())} | corr with real ink of ' + ' ; '.join(f'{t} {v[0]:.2f} [{np.percentile(v[1:], 2.5):.2f}, {np.percentile(v[1:], 97.5):.2f}]' for t, q in (('pooled', rs != ''), ('0139', rs == '0139'), ('0814', rs == '0814')) for v in [cc(D, ink(q))]), '| profile', [round(float(x), 1) for x in D[0]])
