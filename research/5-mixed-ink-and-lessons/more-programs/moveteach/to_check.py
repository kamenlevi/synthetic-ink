"""to_check.py DIR OUT N: my finished crops in the form of lab inkspec's foodcheck.py (128 px boxes round a laid letter: papyrus before, ink, bare twin, distance to the outline)"""
import sys; sys.path.insert(0, 'LABS/moveteach/code'); import food as F, numpy as np, cv2, json
D, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); v, b, t = (np.load(f'{D}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare')); Z = np.load(f'{D}/LETTERS.npz'); W = Z['windows'].astype(str); C, Q = Z['crop'], Z['laid']; V = np.load(f'{F.KIT}/sv_0.npy', mmap_mode='r') if '139' not in D.split('/')[-1] else None; st = json.load(open(f'{F.KIT}/STORES.json'))['stores']
PK = json.load(open(f'{D}/INFO.json'))['windows_list'].split('/')[0]
if PK in ('new213', 'p0500', 'p0500_42'): P_ = f'DISK/Prizes/atra9/{PK}'; import os; V = np.load(P_ + ('/v.npy' if os.path.exists(P_ + '/v.npy') else '/v0.npy'), mmap_mode='r'); st = {q['name']: [0, i] for i, q in enumerate(json.load(open(P_ + '/names.json')))}
elif V is None: B = np.load('LABS/endless/BANK_0139.npz'); V = np.load(str(B['store'][0]), mmap_mode='r'); st = {w: [0, int(r)] for w, r in zip(B['wins'].astype(str), B['srow'])}
g = np.random.default_rng(5); o = {k: [] for k in ('host', 'ink', 'bare', 'sd', 'place', 'donor')}
for i in g.permutation(len(C))[:N]:
    y0, x0 = C[i][1:]; K = b[i] == 1; ys, xs = np.nonzero(K); j = int(g.integers(len(ys))); a, c = (int(np.clip(q - 64, 0, 128)) for q in (ys[j], xs[j])); s = (slice(None), slice(a, a + 128), slice(c, c + 128)); d = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); sd = (d(~K) - d(K))[s[1:]]; w = W[C[i][0]]
    H = np.array(V[st[w][1], :, y0:y0 + 256, x0:x0 + 256])[s]; [o[k].append(q) for k, q in zip(o, (H, np.array(v[i])[s], np.array(t[i])[s], sd.astype(np.float32), w, W[Q[Q[:, 0] == i][0][2]]))]
np.savez(OUT, **{k: np.array(q) for k, q in o.items()}); print(OUT, len(o['ink']))
