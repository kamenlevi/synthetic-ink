"""lab inkphys SF module for diverse_v3 dv_next.py's hook: MODS['SF'].apply(O, K=K, s=s_ + j, **args) [+ B=host if the painter passes it].
Re-places the letter's paint as a thin TRUE-INK slab and applies the scan's transfer function, conserving the paint's column dose per pixel (sum over layers of O):
  B given  -> the slab hugs the host's own per-pixel surface (inkphys_dials.surface_map, fallback s); B None -> the slab sits at s + top_off everywhere (today's frame).
args: scan '0211' | 'PARIS4' (default PARIS4 for P4A / P4B hosts), t_vox 1.0, top_off 0.5, smooth_px 3.0, plus TF overrides (r, sD). DC gain 1: the total paint is unchanged.
Status: 0211-protocol TF fitted on bare TR2 papyrus; PARIS4 constants UNPROVEN; the effect on graded rows UNPROVEN (needs the before/after table)."""
import os, sys, hashlib
import numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); _F = os.path.join(_D, 'inkphys_dials.py')
assert hashlib.md5(open(_F, 'rb').read()).hexdigest() == 'ecec45baff70a9df6b42ec2bfb61548d', 'inkphys_sf: inkphys_dials.py md5 changed'
sys.path.insert(0, _D)
import inkphys_dials as IP

def apply(O, K=None, s=0, B=None, scan='PARIS4', t_vox=1.0, top_off=0.5, smooth_px=3.0, **over):
    O = np.asarray(O, np.float64)
    col = O.sum(0)
    if not col.any(): return O
    if B is not None:
        surf, flip = IP.surface_map(B, smooth_px, fallback=float(s)); into = -1 if flip else +1
    else:
        surf = np.full(col.shape, float(s)); into = +1
    F = IP.slab(O.shape, surf, col / t_vox, t_vox, top_off, into)
    lost = col.sum() - F.sum()                     # slab parts that fall outside the 17 layers
    G = IP.scan_filter(F, scan, **over)
    return G
