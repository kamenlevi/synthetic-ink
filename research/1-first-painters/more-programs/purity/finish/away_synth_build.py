"""lab finish: build the synthetic away3d-format test (dry/away_synth): 60 letters, 12 places, 2 scrolls, 3 RP + 3 XS readers, P = R in distribution. Report-only test input."""
import json, sys, numpy as np
D = sys.argv[1]; r = np.random.default_rng(9301); L = 60
comp = np.array([f'c{i % 12}' for i in range(L)]); b = r.integers(0, 3, L); sample = np.array(['PHerc0814'] * 48 + ['PHerc0139'] * 12); letter = np.arange(100, 100 + L)
pe = {c: r.normal(0, .03) for c in sorted(set(comp))}; tau = np.array([.15 + pe[c] for c in comp]) + r.normal(0, .06, L)
W = {}; truth = {}
for arm, gain in (('RP', 1.0), ('XS', 1.0)):
    for s in (1, 2, 3):
        n = f'T3__{arm}__1B__s{s}'; fill = np.clip(r.normal(.5, .05, L), 0, 1); ink = np.clip(fill + gain * tau + r.normal(0, .03, L), 0, 1)
        X = np.stack([np.clip(r.normal(.6, .05, L), 0, 1), np.clip(r.normal(.5, .05, L), 0, 1), np.clip(r.normal(.5, .05, L), 0, 1), fill, ink]); truth[n] = (ink - fill)
        meta = dict(run=n, weights=f'{arm}{s}' * 4, spots='feedfacefeedfacefeedfacefeedface', scorer='synthetic', dry=True)
        np.savez(f'{D}/AWAY__{n}.npz', X=X, letter=letter, b=b, comp=comp, sample=sample, meta=json.dumps(meta)); W[n] = f'{arm}{s}' * 4
json.dump(dict(weights=W, dry=True, arms=['RP', 'XS']), open(f'{D}/SEAL.json', 'w'))
np.save(f'{D}/truth_RP.npy', np.stack([truth[f'T3__RP__1B__s{s}'] for s in (1, 2, 3)])); print('built', L, 'letters')
