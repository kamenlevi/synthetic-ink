"""t_pieces.py PACK DIR: are the 'marks' of a pack whole marks? Each laid mark of DIR against the joined ink of b0 (8 neighbours) it belongs to"""
import sys; NAME, DIR = sys.argv[1:3]; sys.argv = ['x', NAME]; sys.path.insert(0, 'LABS/moveteach/code'); import food_pack as G, numpy as np, cv2; S = G.Stock(); F = G.F; Z = np.load(f'{DIR}/LETTERS.npz'); K = sorted(set(Z['laid'][:, 1].tolist())); B = np.load(G.FILES['b'], mmap_mode='r'); cc = {}; f, n = [], []
for k in K:
    l = S.L[k]; w = l['win']
    if w not in cc: cc[w] = cv2.connectedComponentsWithStats((np.array(B[F.WIN.index(w)]) == 1).astype(np.uint8), connectivity=8)[1:3]
    C, box = cc[w]; c = np.bincount(C[S.C[w] == l['c']]); c[0] = 0; j = int(c.argmax()); f.append(l['px'] / box[j, 4]); n.append((w, j))
f = np.array(f); print(NAME, len(K), 'marks laid; they belong to', len(set(n)), 'joined marks; share of the joined mark each one is: 10/25/50/75 %', np.percentile(f, [10, 25, 50, 75]).round(2), '| whole (over .95):', int((f > .95).sum()), '| less than half:', int((f < .5).sum()))
tot = [box[1:, 4] for C, box in (cv2.connectedComponentsWithStats((np.array(b) == 1).astype(np.uint8), connectivity=8)[1:3] for b in B)]; t = np.concatenate(tot); print('joined marks in b0 of 1,000 to 60,000 px:', int(((t >= 1000) & (t <= 60000)).sum()), 'ink px', f'{int(t[(t >= 1000) & (t <= 60000)].sum()):,}', '| larger', int((t > 60000).sum()), '| the pack\'s own list', len(S.L), f'{sum(l["px"] for l in S.L.values()):,}')
