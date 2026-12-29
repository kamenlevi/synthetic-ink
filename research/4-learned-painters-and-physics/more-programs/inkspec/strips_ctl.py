"""strips_ctl.py: strips.py's controls 1 and 2 again on three squares, and control 3: the kept 128-px reading, square by square, gives itself again."""
from strips import *
name, weights, net = sys.argv[1:4]; Q.gate(3.2, 600); R = Q.Reader(net, weights); S = Q.squares(); K = wins(); M = np.load(f'{Q.H}/sq/{name}.npy', mmap_mode='r'); O = np.load(f(name, 128), mmap_mode='r')
for k in (0, 41, 83):
    n, w = K[k]; v = Q.layers(w); y, x = S[w['win']][0]; o = Q.sig(R.square(v, None, y, x)); q = v.copy(); q[:, :, x + 200:x + 260] = 0; e = Q.sig(R.square(q, None, y, x)); up, c = comb(n, k, 128); r = Q.sig(R.square(v * (lay(up, c % 194) < 128)[None], None, y, x))
    print(w['win'][-20:], 'uncut again %.5f | one blank: over 66 px away %.5f, at 8 to 40 px %.3f | strips again %.5f' % tuple(float(np.nanmax(a)) for a in (np.abs(o - M[n, 0]), np.abs(e - o)[:, :134], np.abs(e - o)[:, 160:192], np.abs(r - O[k, 0]))), flush=True)
