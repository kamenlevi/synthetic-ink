"""oldmarks.py PACK: which joined marks of a pack's label b0 (1,000 to 60,000 px, the order of food_whole.py and million/live/live.py) hold a piece of the pack's FIRST list m0.npz? Marks without one are the added ones. -> out/OLDMARK_<pack>.npy (strength of the strongest old piece in it: 0 faint, 1 middle, 2 strong; -1 none)"""
import sys, json, numpy as np, cv2; p = sys.argv[1]; D = f'DISK/Prizes/atra9/{p}'; B = np.load(f'{D}/b0.npy', mmap_mode='r'); M = np.load(f'{D}/m0.npz'); out = []; px = []; P = {}
for c in range(3):
    w_, e_, q_ = (M[f'{k}0_{c}'] for k in 'weq')
    for j, i in enumerate(w_): P.setdefault(int(i), []).append((c, q_[e_[j]:e_[j + 1]]))
lost = 0
for i in range(len(B)):
    _, C, box, _ = cv2.connectedComponentsWithStats((np.array(B[i]) == 1).astype(np.uint8), connectivity=8); ok = np.flatnonzero((box[1:, 4] >= 1000) & (box[1:, 4] <= 60000)) + 1; s = {int(c): -1 for c in ok}
    for c, q in P.get(i, []):
        k = int(np.bincount(C.ravel()[q]).argmax())
        if k in s: s[k] = max(s[k], c)
        else: lost += 1
    out += [s[int(c)] for c in ok]; px += box[ok, 4].tolist()
o, px = np.array(out, np.int8), np.array(px); W = np.load(f'LABS/moveteach/out/SAMEWHOLE_{p}.npy'); assert len(W) == len(o); np.save(f'LABS/moveteach/out/OLDMARK_{p}.npy', o)
print(p, len(o), 'joined marks | with an old piece', int((o >= 0).sum()), '=', len(set(W[o >= 0].tolist())), 'different, ink px', f'{int(px[o >= 0].sum()):,}', '| by strongest piece faint / middle / strong', [int((o == c).sum()) for c in range(3)], '| added only', int((o < 0).sum()), '=', len(set(W[o < 0].tolist()) - set(W[o >= 0].tolist())), 'different that no old one shows, ink px', f'{int(px[o < 0].sum()):,}', '| old pieces in marks outside the limits', lost)
