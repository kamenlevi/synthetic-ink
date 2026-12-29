"""lab endless drop139.py: cuts of 0139 that touch a mark over 60,000 px, by the label at 191 and at 128 and at 65 (the strictest counts) -> out/DROP_0139.npy (cut numbers in BANK_0139.npz)"""
import sys, json; sys.path.insert(0, 'LABS/endless/code'); import numpy as np, cv2, join as J, join139 as J9
sys.path.insert(0, f'{J.LB}/fine/code'); import scroll as S
z = np.load(J9.BANK); mv = json.load(open(f'{J9.I9}/out/OFFSET_0139.json'))['windows']; W = {w: s for w, sc, m, s in S.windows() if sc == 'PHerc0139'}; R = {}
for T in (191, 128, 65):
    bad, big = set(), set()
    for w in np.unique(z['win'].astype(str)):
        t, P = S.tp(W[w]); a, b = mv[w]['move']; H, X = t.shape; m = np.zeros_like(t); m[:H - a, :X - b] = t[a:, b:]; n, C, st, _ = cv2.connectedComponentsWithStats((m >= T).astype(np.uint8)); g = [i for i in range(1, n) if st[i, 4] > 60000]; big |= {(w[-18:], int(st[i, 4])) for i in g}; F = np.pad(np.isin(C, g), 128)
        for j in np.flatnonzero(z['win'].astype(str) == w): y, x = (int(q) + 128 for q in z['yx'][j]); (F[y - 64:y + 64, x - 64:x + 64] & (z['sd'][j][56:184, 56:184] <= 0)).mean() > .01 and bad.add(int(j))
    R[T] = bad; print(T, len(big), 'marks', sorted(big, key=lambda q: -q[1]), len(bad), 'cuts')
# 128 gives the checker's own count, 15 cuts of 5 marks; 65 also joins letters that only touch
d = np.array(sorted(R[128] | R[191])); np.save(f'{J.HERE}/out/DROP_0139.npy', d); print('dropped', len(d), 'cuts:', d.tolist())
