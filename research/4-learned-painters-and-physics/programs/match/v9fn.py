"""version 9 as one function for other labs. bare: uint8 (17, H, W), raw CT grey; sd: signed distance px (H, W), negative inside the outline; seed: int, one per letter; side 'B' = built from clear letters of half P4A, 'A' = from half P4B -> uint8 (17, H, W)"""
import sys, importlib.util, numpy as np
H = 'LABS/match'; TAB = {'A': (f'{H}/INK_A.json', '85bafc5f278a0972da806a1c89ca8296'), 'B': (f'{H}/INK_B.json', '9f18a5f0fe151a9beb5ffe77ade50496')}
_s = importlib.util.spec_from_file_location('clearink_v9', f'{H}/clearink.py'); I = importlib.util.module_from_spec(_s); _s.loader.exec_module(I)
def paint9(bare, sd, seed, side='B'):
    bare = np.asarray(bare); sd = np.asarray(sd); assert bare.dtype == np.uint8 and bare.shape[0] == 17 and bare.shape[1:] == sd.shape
    return np.clip(np.rint(bare + I.paint(bare, sd <= 0, (sd < 11) * 1., 8, 1., int(seed), *TAB[side])), 0, 255).astype(np.uint8)
if __name__ == '__main__':
    sys.path.insert(0, f'{H}/code'); from base import *; import cpaint as P
    S = Side('B'); d = []; r = []
    for i in range(0, 550, 14):
        A = S.x(i); y = paint9(A[1], S.sd[i], 905000 + i); k = core(S.sd[i]); assert not (y != A[1])[:, S.sd[i] >= 11].any(); f = lambda v: (lambda x: np.log(((x - P.G(x, 2.))[k] ** 2).mean(0))[8:13].mean() / 2)(np.moveaxis(v, 0, -1).astype(np.float32)); d.append(f(y) - f(A[1])); r.append(f(A[0]) - f(A[1]))
    print('nothing outside 11 px; fine detail layers 8-12, 40 letters: paint %+.3f real %+.3f' % (np.mean(d), np.mean(r)))
