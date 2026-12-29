""""""
import sys; sys.path[:0] = ['LABS/fine/code', 'LABS/learned/code']
from meas import *; from prep import sdist; import resource, time
B = 'LABS/fine'; side, w, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); lim = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; M = np.load(f'{B}/big/FM_{side}.npz'); K, oth, hide = M['K'], M['other'], M['hide']; n = len(K); I = np.arange(n)[w::nw][:lim]; f = f'{B}/big/F_{side}.npy'; A = np.load(f, mmap_mode='r'); off, sh = A.offset, A.shape[1:]; del A; sz = int(np.prod(sh)); t0 = time.time()
X = lambda i: np.fromfile(f, np.uint8, sz, offset=off + i * sz).reshape(sh)
D = (0, 2, 4, 6, 8, 12, 16); sf, sm, sn = [np.full((len(I), len(D), 17), np.nan, np.float32) for _ in range(3)]
for o, i in enumerate(I):          # labels shifted by d px (mean of 8 directions; shifted px that leave the crop or meet other ink are dropped)
    x = np.moveaxis(X(i)[0], 0, -1).astype(np.float32); fi, mi, _ = bands(x); c = sdist(K[i]) <= -2; c = c if c.sum() >= 40 else K[i]
    for j, d in enumerate(D):
        a = []
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (.7, .7), (.7, -.7), (-.7, .7), (-.7, -.7)) if d else ((0, 0),):
            y, z = np.nonzero(c); y, z = y + round(dy * d), z + round(dx * d); g = (y >= 0) & (y < 128) & (z >= 0) & (z < 128); y, z = y[g], z[g]; g = ~oth[i][y, z]; y, z = y[g], z[g]
            if len(y) > .7 * c.sum(): a.append([(fi[y, z] ** 2).mean(0), (mi[y, z] ** 2).mean(0), x[y, z].mean(0)])
        if a: sf[o, j], sm[o, j], sn[o, j] = np.mean(a, 0)
run(X, K, sdist, lambda i: oth[i], I, f'{B}/out/S_real_{side}_{w}.npz', dict(idx=I, shift_d=np.array(D), shift_fine=sf, shift_mid=sm, shift_mean=sn))
print(side, w, len(I), f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
