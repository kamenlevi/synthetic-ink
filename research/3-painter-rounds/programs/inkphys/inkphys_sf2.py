"""lab inkphys SF module v2 for the dv.py hook: MODS['SF'].apply(O, K=K, s=s_ + j, **args). = inkphys_sf.py 8df1c711 plus ONE change (asked by lab diverse 01:58 / the lead):
the output is CONFINED to the painter's own support, signed distance from K < reach (11 px, strict, as dv.w_dv), exactly 0 elsewhere, then scaled by one scalar so the total paint equals the slab's (DC gain 1).
The scalar comes from the unsigned slab |F|, so it stays defined when the paint has mixed signs (Hh < 0); for one-signed paint this is exact dose conservation.
The cut is a painter rule, NOT physics: the scan's real lateral tails do extend past 11 px. The old file stays as it was (md5-pinned by filed dials).
args: as inkphys_sf (scan, t_vox, top_off, smooth_px, TF overrides) + reach 11.0. K is required. Effect on graded rows UNPROVEN."""
import os, sys, hashlib
import numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); _F = os.path.join(_D, 'inkphys_dials.py')
assert hashlib.md5(open(_F, 'rb').read()).hexdigest() == 'ecec45baff70a9df6b42ec2bfb61548d', 'inkphys_sf2: inkphys_dials.py md5 changed'
sys.path.insert(0, _D)
import inkphys_dials as IP

def apply(O, K=None, s=0, B=None, scan='PARIS4', t_vox=1.0, top_off=0.5, smooth_px=3.0, reach=11.0, **over):
    O = np.asarray(O, np.float64)
    col = O.sum(0)
    if not col.any(): return O
    assert K is not None and np.asarray(K, bool).any(), 'inkphys_sf2: K is required (the output is confined to K + reach)'
    if B is not None:
        surf, flip = IP.surface_map(B, smooth_px, fallback=float(s)); into = -1 if flip else +1
    else:
        surf = np.full(col.shape, float(s)); into = +1
    F = IP.slab(O.shape, surf, col / t_vox, t_vox, top_off, into)
    if not F.any(): return np.zeros(O.shape)        # slab wholly outside the box
    sup = IP.signed_distance(K) < reach
    G = np.where(sup[None], IP.scan_filter(F, scan, **over), 0.0)
    if (F >= 0).all() or (F <= 0).all(): num, den = F.sum(), G.sum()
    else: A = np.abs(F); num, den = A.sum(), IP.scan_filter(A, scan, **over)[:, sup].sum()
    assert num * den > 0, 'inkphys_sf2: renormalisation undefined'
    return G * (num / den)
