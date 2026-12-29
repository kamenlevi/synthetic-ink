"""lab fine host.py: recover the unpainted host crop of each DVA4 (r4parent) crop, by finding where its unpainted layer 0 sits in the same kit window (byte-equal), so paint = painted - host exactly.
"""
import sys, json; sys.path.insert(0, 'LABS/fine/code'); from prep_f import *
side = sys.argv[1]; z = np.load(f'LABS/loop_r4/out/T0PRE_r4parent_{side}.npz'); X, K, win = z['X'], z['K'], z['win'].astype(str); kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; S = rows(f'{kit}/sv_0.npy'); T = rows(f'{kit}/t_0.npy'); H = np.zeros_like(X); ok = np.zeros(len(X), bool); yx = np.zeros((len(X), 2), int); hid = np.zeros(K.shape, bool)
for w in np.unique(win):
    if w not in st: continue
    v = S(st[w][1]); t = T(st[w][1])
    for i in np.flatnonzero(win == w):
        for l in (0, 16):
            r = cv2.matchTemplate(v[l], X[i, l], cv2.TM_SQDIFF); _, _, p, _ = cv2.minMaxLoc(r); x, y = p; c = v[:, y:y + 96, x:x + 96]
            if c.shape == X[i].shape and np.array_equal(c[l], X[i, l]): H[i] = c; ok[i] = True; yx[i] = y, x; hid[i] = t[y:y + 96, x:x + 96] >= 64; break
d = X[ok].astype(int) - H[ok]; print(side, 'crops', len(X), 'host found', int(ok.sum()), 'places', len(set(z['place'][ok])), '| layers that change (share of crops):', (d != 0).any((2, 3)).mean(0).round(2).tolist())
kk = K[ok]; print('mean paint in K by layer', [round(float(d[:, l][kk].mean()), 2) for l in range(17)]); np.savez_compressed(f'{OUT}/HOST_{side}.npz', H=H, ok=ok, yx=yx, hid=hid)
