"""k_standin.py (lab copy): a STAND-IN for lab ownink's maker, only to try the chain; it teaches nobody. lab mark's the test page slide (couple.py arm U1; twin = UM, the same slide moved 9 px), no film; the middle 128 px of the 176"""
import sys; sys.path.insert(0, 'LABS/mark'); import numpy as np, couple as CP, twins as W, relief as R
c = np.s_[24:152, 24:152]
def lay(V, o, dose, rng, twin=False):
    G = V[:16, 24:152, 24:152]; f, ok = W.face(G); p = CP.forecast(f, G); m = o[c]
    if twin: a = rng.uniform(0, 2 * np.pi); p = np.roll(p, (int(round(9 * np.sin(a))), int(round(9 * np.cos(a)))), (0, 1))
    v = W.soft(m) * (W.edt(~m) <= 8); n = np.clip(np.rint(R.slid(G, (-.7377 * dose * v * p).astype(np.float32))), 0, 255).astype(np.uint8); X = V.copy(); X[:16, 24:152, 24:152] = n; k = np.zeros(o.shape, bool)
    if not twin: k[c] = m & ok & (n != G).any(0)
    return X, k
