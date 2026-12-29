"""
labels: ink = inside the outline by more than 1 px; bare = 10 px or more from it (nearer than that the scan's blur of the ink reaches); the pack's own unknown px stay unknown"""
import os, sys, json, time; H = 'LABS/ownink'; sys.path[:0] = [f'{H}/calc/code', H]; import numpy as np, own as O, fineink as FI, mach as M, patch as P, surf2 as SF, strokes as ST
P.H = 'LABS/inkphysics'; USE = [10, 11, 14, 32, 36, 37, 41, 47, 48, 89, 91]; L = json.load(open(f'{H}/calc/BARE92.json')); NP = [10] + [9] * 10; T = 128; V, Y = np.zeros((200, 17, T, T), np.uint8), np.full((200, T, T), 255, np.uint8); rec = []; i = 0; t = time.time()
for j, n in zip(USE, NP):
    l = L[j]; assert os.path.exists(M.pf(l)), j; d = np.load(M.pf(l)); d = {q: d[q] for q in d.files}; sh, r, _ = M.rough(d, 'F2', (0, 0, 0)); assert r >= .8, (j, r)
    F = d['F2']; h, w = F.shape[1] // 2 * 2, F.shape[2] // 2 * 2; F = F[:, :h, :w]; W = SF.binned(F.astype(np.float32)); top, bot = SF.faces(W, 68., 54. - sh[0] * 9.362 / 2.399); face = np.kron(bot, np.ones((2, 2))); RHO = FI.matter2(F)[0]; C = d['C'][6:23]; b = np.array(np.load(f'{O.L}/y139{l[5]}_b.npy', mmap_mode='r')[l[6]][l[3] - 24:l[3] + 152, l[4] - 24:l[4] + 152]); assert not (b == 1).any() and (C == np.load(f'{O.A}/y139{l[5]}/v.npy', mmap_mode='r')[l[6]][:, l[3] - 24:l[3] + 152, l[4] - 24:l[4] + 152]).all(), j
    yy, xx = (np.clip(np.round(P.f2c(np.arange(F.shape[a + 1]) + d['F2at'][a], 'F2') - sh[a + 1] - d['at'][a]).astype(int), 0, 175) for a in (0, 1)); g = np.random.default_rng([2412, j]); k = 0
    while k < n:
        s = ST.one(g, 360) > 0; a, c = s.shape; y0, x0 = int(g.integers(max(8, 20 - a // 2), max(9, 150 - a // 2))), int(g.integers(max(8, 20 - c // 2), max(9, 150 - c // 2))); m = np.zeros((176, 176), bool); s = s[:176 - y0, :176 - x0]; m[y0:y0 + s.shape[0], x0:x0 + s.shape[1]] = s
        if m.sum() < 600: continue
        q = [(y, x) for y in range(0, 49, 4) for x in range(0, 49, 4) if O.inner(m[y:y + T, x:x + T]).sum() >= min(500, .4 * m.sum())]
        if not q: continue
        y, x = q[int(g.integers(len(q)))]; share = float(np.exp(g.uniform(np.log(.1), 0))); dC = FI.stroke(F, face, RHO, m[np.ix_(yy, xx)], d['at'], d['F2at'], sh, dict(share=share), int(g.integers(1 << 30))); Q = np.where(C > 0, np.clip(np.rint(C + dC), 1, 255), 0).astype(np.uint8); c_ = np.s_[y:y + T, x:x + T]; V[i], V[100 + i] = Q[:, y:y + T, x:x + T], C[:, y:y + T, x:x + T]; far = O.edt(~m) >= 10
        assert (Q[:, far] == C[:, far]).mean() > .999, 'the change reaches farther than 10 px'; Y[i] = np.where(b == 255, 255, np.where(O.edt(m) > 1, 1, np.where(far, 0, 255)))[c_]; Y[100 + i] = np.where(b == 0, 0, 255)[c_]; e = O.edt(m)[c_] > 1; rec.append(dict(patch=j, window=f'y139{l[5]} {l[6]}', share=round(share, 3), px=int(m.sum()), change=[round(float(v), 1) for v in (V[i].astype(float) - V[100 + i])[:, e].mean(1)])); i += 1; k += 1
    print(j, n, 'strokes', round(r, 2), f'{time.time() - t:.0f} s', flush=True)
assert i == 100; np.save(f'{H}/nt2/calc.npy', V); np.save(f'{H}/nt2/calc_l.npy', Y); json.dump(rec, open(f'{H}/nt2/calc.json', 'w')); a = np.array([q['change'] for q in rec]); print('CALC DONE', len(rec), 'strokes; grey by layer', a.mean(0).round(1).tolist(), 'px', int(np.median([q['px'] for q in rec])), 'ink blocks', int((Y[:100] == 1).sum()))
