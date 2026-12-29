"""lab inkphys TX module for diverse_v3 dv_next.py's hook: MODS['TX'].apply(O, K=K, sup=sup, seed=seed, **args).
O x grain x damage. grain: 1 + z G, G = white noise through the scan TF (args z, corr_vox, scan); damage: cracks along the fibre axes, pits, rim flaking (args n_cracks, n_pits, flake).
All args 0 -> O unchanged (bitwise). Status: UNPROVEN against real letters (real per-letter grain / damage not measurable on the training side)."""
import os, sys, hashlib
import numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); _F = os.path.join(_D, 'inkphys_dials.py')
assert hashlib.md5(open(_F, 'rb').read()).hexdigest() == 'ecec45baff70a9df6b42ec2bfb61548d', 'inkphys_tx: inkphys_dials.py md5 changed'
sys.path.insert(0, _D)
import inkphys_dials as IP

def apply(O, K=None, sup=None, seed=0, z=0.0, corr_vox=0.0, scan='PARIS4', n_cracks=0, n_pits=0, flake=0.0, lam_cracks=None, lam_pits=None):
    if z <= 0 and n_cracks == 0 and n_pits == 0 and flake <= 0 and not lam_cracks and not lam_pits: return O
    rng = np.random.default_rng(int(seed)); O = np.asarray(O, np.float64); out = O.copy()
    if z > 0: out = out * IP.grain_field(O.shape, rng, z, scan, corr_vox)
    nc = int(rng.poisson(lam_cracks)) if lam_cracks else int(n_cracks); npit = int(rng.poisson(lam_pits)) if lam_pits else int(n_pits)
    if (nc or npit or flake > 0) and K is not None and np.asarray(K).any():
        out = out * IP.damage_field(np.asarray(K, bool), rng, nc, npit, flake)[None]
    return out
