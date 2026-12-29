"""lab inkspec pics.py: no reader, no letter: the first patterns that build.py learned (8 x 8 px x 17 layers), told in numbers and drawn"""
import numpy as np, sys; B = 'DISK/Prizes/inkspec'
for h in (0, 1):
    z = np.load(f'{B}/PATTERNS_{h}.npz'); print(h, {k: z[k].shape for k in z.files}, 'n', z['n'])
    lv, ld = z['lam_v'], z['lam_d']; print('  v: share of all strength in the first 10/30/100/300:', [round(float(lv[:k].sum() / lv.sum()), 3) for k in (10, 30, 100, 300)]); print('  d: strongest differences', np.round(ld[:12], 2), '... weakest end', np.round(ld[-6:], 2))
Z = [np.load(f'{B}/PATTERNS_{h}.npz') for h in (0, 1)]
def tell(b):
    q = b.reshape(17, 8, 8); e = (q ** 2).sum((1, 2)); e /= e.sum(); F = np.abs(np.fft.fft2(q, s=(32, 32))) ** 2; F = F.sum(0); f = np.fft.fftfreq(32); r = np.hypot(f[:, None], f[None]); wl = 1 / max((F * r).sum() / F.sum(), 1e-6); th = np.arctan2(f[:, None], f[None]); c = (F * np.exp(2j * th)).sum() / F.sum()
    o = np.argsort(e)[-6:]; m = int(np.argmax(e)); lk = [(q[l] * q[l + 1]).sum() / np.sqrt((q[l] ** 2).sum() * (q[l + 1] ** 2).sum()) for l in range(16) if e[l] + e[l + 1] > .1]
    return m, e, wl, abs(c), np.degrees(np.angle(c)) / 2, np.mean(lk) if lk else 0
for h in (0, 1):
    for t, key in (('v', 'va'), ('d', 'db')):
        print('half', h, t, ' K: ratio, strongest layer, share in layers 4-7 / 8-10 / 11-13 / 14-16, mean wave length px, one-way-ness, angle, link with next layer')
        for K in range(8): m, e, wl, c, a, lk = tell(Z[h][key][:, K]); print(f'  {K}: {Z[h]["lam_d"][K] if t == "d" else Z[h]["lam_v"][K] / Z[h]["lam_v"].sum():5.2f}  {m:2d}  ' + ' '.join(f'{e[a0:b0].sum():.2f}' for a0, b0 in ((0, 4), (4, 8), (8, 11), (11, 14), (14, 17))) + f'  {wl:4.1f}  {c:.2f} {a:4.0f}  {lk:.2f}')
        # all of the first 100: energy by layer
        es = np.array([tell(Z[h][key][:, K])[1] for K in range(100)]).mean(0); print('  first 100 by layer', np.round(es, 2))
# do the two halves name the same patterns? overlap of the spaces of the first K (1 = same, K/1088 = chance)
for t, key in (('v', 'va'), ('d', 'da')):
    for K in (1, 3, 10, 30, 100):
        a, b = (np.linalg.qr(Z[h][key][:, :K].astype(float))[0] for h in (0, 1)); print(t, K, 'same space', round(float((np.linalg.svd(a.T @ b)[1] ** 2).mean()), 2), 'chance', round(K / 1088, 3))
