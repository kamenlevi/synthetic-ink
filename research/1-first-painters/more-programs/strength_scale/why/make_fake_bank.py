"""lab why: a FAKE bank with the bank's layout, for testing the code only (no real data). Cell 0B: fine fibre texture; cell 1B: blobby texture, paint 2 layers deeper.
"""
import sys, os, numpy as np, cv2
out, N = sys.argv[1], int(sys.argv[2])
for c, (fib, sh, npl) in {'0B': (1, 0, 12), '1B': (0, 2, 6)}.items():
    d = f'{out}/bank_{c}'; os.makedirs(d, exist_ok=True); r = np.random.default_rng(1 if c == '0B' else 2); L = np.arange(17)
    sheet = np.exp(-.5 * ((L - 7) / 3.) ** 2)[:, None, None]
    def pap():
        n = r.standard_normal((17, 128, 128)).astype(np.float32)
        n = np.stack([cv2.GaussianBlur(x, (0, 0), 1.0) if fib else cv2.GaussianBlur(x, (0, 0), 3.0) * 3 for x in n])
        if fib: n = np.stack([cv2.GaussianBlur(x, (0, 0), sigmaX=4, sigmaY=.7) * 2.5 for x in n])
        return np.clip(100 + 60 * sheet + 12 * n, 0, 255)
    X0, XH, XL = (np.zeros((N, 17, 128, 128), np.uint8) for _ in range(3)); Y = np.zeros((N, 128, 128), np.uint8)
    prof = np.exp(-.5 * ((L - 8 - sh) / 1.5) ** 2); st = np.zeros((N, 2)); place = []
    for j in range(N):
        b = pap(); y = np.full((128, 128), 0, np.uint8); cy, cx = r.integers(40, 88, 2); yy, xx = np.mgrid[:128, :128]; rad = np.hypot(yy - cy, xx - cx)
        k = (np.abs(rad - 14) < 4); y[(np.abs(rad - 14) < 12) & ~k] = 255; y[k] = 1
        m, iq = float(np.median(b)), float(np.subtract(*np.percentile(b, [75, 25])))
        for X, t in ((XH, .17), (XL, .068)):
            e = prof[:, None, None] * k[None] * 1.0; q = np.ones(17) / 17 ** .5; lv = (q @ e[:, k].mean(1)); X[j] = np.clip(np.rint(b + e * t * iq / lv), 0, 255)
        X0[j] = np.rint(b); Y[j] = y; st[j] = (m, iq); place.append(f'{c}p{j % npl}')
    for n_, a in (('X0', X0), ('X_H', XH), ('X_L', XL), ('Y', Y)): np.save(f'{d}/{n_}.npy', a)
    np.savez(f'{d}/meta1.npz', st=st, place=np.array(place), win=np.array(place), letter=np.zeros(N, int))
    XBL = np.stack([((pap() - st[j % N, 0]) / st[j % N, 1]).astype(np.float16) for j in range(N)]); np.save(f'{d}/X_BL.npy', XBL); np.save(f'{d}/YBL.npy', np.zeros((N, 128, 128), np.uint8)); np.savez(f'{d}/metaBL.npz', place=np.array(place))
    XR = XH.copy(); np.save(f'{d}/X_R.npy', XR); np.save(f'{d}/YR.npy', Y); np.savez(f'{d}/metaR.npz', st=st, place=np.array(place), win=np.array(place))
    print(c, 'done')
