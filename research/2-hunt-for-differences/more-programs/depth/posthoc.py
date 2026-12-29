"""POST HOC (decides nothing): shares of real's aligned profile over fixed offset windows, for E3 (s+0..s+3, FE2's window) and E2 (s-2..s+1 and s+0..s+3), with the same place draws as analyze.py."""
import sys, numpy as np, runpy
sys.argv = ['analyze.py']; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path('LABS/depth/analyze.py')
PO, aligned, EST, OFF, q99 = G['PO'], G['aligned'], G['EST'], G['OFF'], G['q99']
for e, (a, b) in (('E3', (0, 3)), ('E2', (-2, 1)), ('E2', (0, 3)), ('E4', (-1, 2))):
    v, B = PO(aligned(EST[e])); j = [int(np.flatnonzero(OFF == o)[0]) for o in range(a, b + 1)]; sh = v[j] / v[j].sum(); Bs = B[:, j] / B[:, j].sum(1, keepdims=True)
    print(f'{e} s{a:+d}..s{b:+d}: total {v[j].sum():+.3f} [{q99(B[:, j].sum(1))[0]:+.3f}, {q99(B[:, j].sum(1))[1]:+.3f}] | ' + ' '.join(f's{o:+d} {sh[i]:.3f} [{q99(Bs[:, i])[0]:.3f}, {q99(Bs[:, i])[1]:.3f}]' for i, o in enumerate(range(a, b + 1))))
