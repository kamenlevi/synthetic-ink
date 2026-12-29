"""Added ink of the finished delta arms against reference B (REF51, 1,333 real letters): per-letter delta profile . q / (mean ink . q), q = B's mean real profile. Reads saved paintings only; never paints (asserts that every batch is on disk)."""
import sys, os, glob; H = 'LABS/first_painters/code/cgen4'; O = 'DISK/prizes_renders/the painter lab/cgen5_delta/run'; PARTS = [tuple(a.split(':')) for a in sys.argv[1:]]; sys.argv = [f'{H}/delta5.py', O, '--device', 'mps']; sys.path.insert(0, H)
import numpy as np; import types; src = open(f'{H}/delta5.py').read(); cut = src.index('\nfor f in (0, 1):'); d = types.ModuleType('delta5'); d.__file__ = f'{H}/delta5.py'; exec(compile(src[:cut], d.__file__, 'exec'), d.__dict__)   # definitions only: delta5.py has no main guard
def no(*a): raise SystemExit('not painted yet')
d.run = no; Z = np.load('LABS/first_painters/data/cgen51/power/REF51.npz'); r = Z['kind'] == 'real'; R = Z['prof'][r].mean(0); ink = R - Z['prof'][~r].mean(0); ref = ink @ R; sc = lambda p: p @ R / ref; rng = np.random.default_rng(0); rms = lambda p: float(np.sqrt((p ** 2).mean()))
print('reference B mean ink, rms over depth', round(rms(ink), 2), 'grey; mid', round(sc(Z['prof'][r & (Z['st'] == 'mid')].mean(0) - Z['prof'][~r].mean(0)), 2), 'strong', round(sc(Z['prof'][r & (Z['st'] == 'strong')].mean(0) - Z['prof'][~r].mean(0)), 2))
for f, part in PARTS:
    I = d.items(int(f), part); I = I[0] if isinstance(I, tuple) else I; d.paint(I, 'b'); P, B, C = [], [], []
    for q in I: k = q['K'][q['M']]; P.append((q['ink_b'] - q['zero_b'])[:, k].mean(1)); B.append(q['st'])
    P, B = np.array(P), np.array(B)
    for b in ('faint', 'mid', 'strong', 'all'):
        p = P if b == 'all' else P[B == b]
        if not len(p): continue
        v = sc(p); bt = [v[i].mean() for i in rng.integers(0, len(v), (2000, len(v)))]; m = p.mean(0); print(f'model {f} {part:6s} {b:6s} n {len(v):3d}  added ink {v.mean():.2f} [{np.percentile(bt, 2.5):.2f}, {np.percentile(bt, 97.5):.2f}] x real mean ink | letters 10/50/90 %', np.percentile(v, [10, 50, 90]).round(2).tolist(), '| rms', round(rms(m), 1), '| shape corr with real ink', round(float(np.corrcoef(m, ink)[0, 1]), 2), '| profile', m.round(1).tolist())
print('CI here: letters only, reference fixed; the reference itself is uncertain by about +-23 % (mu .913 [.693, 1.112])')
