import sys, json, time; sys.path.insert(0, 'LABS/ownink'); import numpy as np, cv2, own as O, maker as M, quilt as Q
t = time.process_time(); S = M.Side(json.load(open(f'{O.H}/sides.json'))['judge'], 38, 1); B = Q.Bank(S.bank, S.P); print('bank', len(S.bank), 'windows', f'{time.process_time() - t:.1f} s', flush=True); t = time.process_time(); G = Q.guides(most=12); print(len(G), 'guides', [g.shape for g in G[:6]], f'{time.process_time() - t:.1f} s', flush=True)
I = []; print('makes', flush=True); S.B = B
for i in range(5):
    t = time.process_time(); q = Q.make(S, G, i, 1); print(f'{(time.process_time() - t) * 1e3:.0f} core ms, ink {q["K"].sum()}, piece {(q["a"] >= 1).mean():.2f}, seam {((q["a"] > 0) & (q["a"] < 1)).mean():.3f}, unknown {(q["lab"] == 255).mean():.2f}', flush=True); u = q['src'] // 4096; I.append(np.hstack([q['ink'][5], q['ink'][8], np.where(q['a'] % 1 > 0, 255, q['ink'][5]), q['K'] * 200, q['twin'][5], q['ground'][5]]).astype(np.uint8))
cv2.imwrite('DISK/Prizes/OWNINK/try_quilt.png', cv2.resize(np.vstack(I), None, fx=1.6, fy=1.6))
