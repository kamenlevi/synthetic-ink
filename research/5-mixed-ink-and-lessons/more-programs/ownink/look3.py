"""look3.py SIDE: four hosts, all kinds side by side: layer 8 of 17 (just at the written face), second row the change against the twin (+-20 grey), called ink outlined; prints what each kind changes"""
import sys, json, numpy as np, cv2; B = 'DISK/Prizes/OWNINK/NT3'; s = sys.argv[1]; K = ('twin', 'both', 'fmov', 'seam', 'lot', 'nf', 'film'); V = {k: np.load(f'{B}/{k}_{s}.npy', mmap_mode='r') for k in K}; L = {k: np.load(f'{B}/{k}_{s}_l.npy') for k in K}; h = json.load(open(f'LABS/ownink/nt3/hosts_{s}.json')); R = []
for i in (3, 60, 120, 180):
    a, b = [], []
    for k in K:
        q = V[k][i].astype(float); z = np.clip((q[6:9].mean(0) - 20) * 1.6, 0, 255).astype(np.uint8); d = np.clip(128 + (q - V['twin'][i])[4:11].mean(0) * 6, 0, 255).astype(np.uint8); m = (L[k][i] == 1).astype(np.uint8)
        for o, x in ((a, z), (b, d)): x = cv2.cvtColor(cv2.resize(x, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR); cv2.drawContours(x, cv2.findContours(cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 160, 255), 1); o.append(cv2.copyMakeBorder(x, 2, 2, 2, 2, cv2.BORDER_CONSTANT))
    R += [np.hstack(a), np.hstack(b)]
cv2.imwrite(f'TMP', np.vstack(R)[:, :]); in_ = np.s_[:, 16:112, 16:112]
for k in K: l = L[k][in_]; d = [np.abs(V[k][i].astype(int) - V['twin'][i]).mean(0) for i in range(0, 200, 10)]; print(f'{k:5s} called ink {100 * (l == 1).mean():.1f} %, bare {100 * (l == 0).mean():.1f} %, unknown {100 * (l == 255).mean():.1f} %; mean change on ink px', round(float(np.mean([x[L[k][i] == 1].mean() if (L[k][i] == 1).any() else 0 for x, i in zip(d, range(0, 200, 10))])), 2), 'on bare px', round(float(np.mean([x[L[k][i] == 0].mean() for x, i in zip(d, range(0, 200, 10))])), 4))
print('mixture:', sum(r['lot'] == 'nf' for r in h), 'patches of', len(h), '; doses', min(r['dose'] for r in h), 'to', max(r['dose'] for r in h), '; windows', len({(r['p'], r['i']) for r in h}), '; heights', min(r['z'][0] for r in h), max(r['z'][1] for r in h), '; layer order', [r['w'] for r in h][:0])
