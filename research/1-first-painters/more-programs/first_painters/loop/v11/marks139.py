"""the painter lab marks139.py: how large is the public mark behind each of the 213 cuts of lab endless's BANK_0139 (7ee2acbc)? Labels moved as join139.py does it. -> MARKS_0139.npz (size per cut, number of the mark)"""
import sys, json, numpy as np, cv2; sys.path[:0] = ['LABS/endless/code', 'LABS/fine/code']; import join139 as J9, scroll as S
z = np.load(J9.BANK); mv = json.load(open(f'{J9.I9}/out/OFFSET_0139.json'))['windows']; win = z['win'].astype(str); W = {w: s for w, sc, m, s in S.windows() if sc == 'PHerc0139' and w in set(win)}; size = np.zeros(len(win), np.int64); mark = np.zeros(len(win), np.int64); n = 0; same = []
for w in sorted(W):
    t, P = S.tp(W[w]); a, b = mv[w]['move']; H, X = t.shape; m = np.full_like(t, 100); m[:H - a, :X - b] = t[a:, b:]; k, C, st, _ = cv2.connectedComponentsWithStats((m >= 128).astype(np.uint8), connectivity=8); G = 240; D = np.pad(C, G)
    for i in np.flatnonzero(win == w): y, x = z['yx'][i] + G; c = D[y, x]; size[i] = st[c, 4] if c else 0; mark[i] = n + c; same.append(((D[y - 120:y + 120, x - 120:x + 120] == c) == (z['sd'][i] <= 0)).mean())
    n += k
print('cuts', len(win), 'marks', len(set(mark.tolist())), '| cuts equal to the bank\'s outlines, worst share of px', round(min(same), 4)); u = {int(m): int(s) for m, s in zip(mark, size)}; print('marks over 60,000 px:', sum(v > 60000 for v in u.values()), 'cuts on them', int((size > 60000).sum()), '| middle mark', int(np.median(list(u.values()))), 'largest', sorted(u.values())[-5:]); np.savez('MARKS_0139.npz', size=size, mark=mark, win=win)
