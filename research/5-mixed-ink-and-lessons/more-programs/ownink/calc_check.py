"""checks nt2/calc.npy without calc.py: twins, labels, sides, repeats, and a sheet to look at"""
import json, hashlib, numpy as np, cv2
N = 'LABS/ownink/nt2'; V = np.load(f'{N}/calc.npy'); Y = np.load(f'{N}/calc_l.npy'); R = json.load(open(f'{N}/calc.json')); a, b = V[:100].astype(int), V[100:].astype(int); say = lambda t, ok: print('PASS' if ok else 'FAIL', t)
D = np.abs(a - b); L = Y[:100]; ink = L == 1; bare = L == 0
say(f'form {V.shape} {V.dtype}, labels {np.unique(Y).tolist()}', V.shape == (200, 17, 128, 128) and set(np.unique(Y)) <= {0, 1, 255})
say(f'bare px equal in twin: {(D.max(1)[bare] == 0).mean():.5f}, largest change {D.max(1)[bare].max()}', (D.max(1)[bare] == 0).mean() > .999)
say(f'twins carry no ink label ({int((Y[100:] == 1).sum())} px)', not (Y[100:] == 1).any())
say(f'every ink crop is changed under its ink; weakest {min(D[i][:, ink[i]].mean() for i in range(100)):.2f} grey', all(D[i][:, ink[i]].mean() > .3 for i in range(100)))
say('100 different outlines', len({hashlib.md5(ink[i].tobytes()).hexdigest() for i in range(100)}) == 100)
i8 = ink[:, 16:112, 16:112].reshape(100, 12, 8, 12, 8).mean((2, 4)); say(f'ink blocks of 8 px in the inner field: median {np.median((i8 == 1).sum((1, 2))):.0f}, least {(i8 == 1).sum((1, 2)).min()}', ((i8 == 1).sum((1, 2)) >= 3).all())
print('grey change under ink by layer', np.mean([(a[i] - b[i])[:, ink[i]].mean(1) for i in range(100)], 0).round(1).tolist()); print('share of cover: median', np.median([r['share'] for r in R]), 'windows', len({r['window'] for r in R}))
rows = []
for i in range(0, 100, 13): g = lambda v: cv2.resize(np.clip((v.mean(0) - v.mean()) * 3 + 128, 0, 255).astype(np.uint8), (192, 192)); rows.append(np.hstack([g(a[i][6:12]), g(b[i][6:12]), cv2.resize((ink[i] * 255).astype(np.uint8), (192, 192))]))
cv2.imwrite(f'{N}/calc_sheet.png', np.hstack([np.vstack(rows[:4]), np.vstack(rows[4:])])); print('CHECK DONE')
