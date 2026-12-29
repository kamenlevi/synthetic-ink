"""k_maker.py (lab ownink for lab copy's lesson K): lay(V uint8 [17, h, w], outline bool, dose 1/3 to 1, rng, twin=False) -> V2 uint8, inked bool. made.py's light film on a surface loosened by .55 (dose 1 = as real ink of 0139 measures); twin = the slide of that strength moved 9 px, no film, nothing called ink. All lots come from rng alone."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, made as MD
def lay(V, o, dose, rng, twin=False):
    W, k = MD.lay(V, o, dose, rng, 'moved' if twin else 'both', share=MD.SHARE); return W, np.zeros(o.shape, bool) if twin else k == 1
if __name__ == '__main__':
    import time; t = time.time(); z = np.load('LABS/inkphysics/big/HOST/11.npz'); V, o = z['C'], z['m0'].copy(); o[:16] = o[-16:] = False; o[:, :16] = o[:, -16:] = False; far = MD.edt(~o) > 24
    for tw in (False, True): a, b = (lay(V, o, .8, np.random.default_rng(3), tw) for _ in range(2)); c = (a[0] != V).any(0); print('PASS' if (a[0] == b[0]).all() and (a[1] == b[1]).all() and not c[far].any() and not (a[1] & (~o | ~c)).any() and (tw or a[1].sum() > .4 * o.sum()) else 'FAIL', 'twin' if tw else 'ink', 'px changed', int(c.sum()), 'called ink', int(a[1].sum()), 'of', int(o.sum()))
    H = V.copy(); H[:, 80:84] = 0; w, k = lay(H, o, 1., np.random.default_rng(3)); print('PASS' if (w[:, 80:84] == 0).all() and not k[80:84].any() else 'FAIL', 'holes stay holes'); print(f'{(time.time() - t) / 5:.2f} s a stroke')
