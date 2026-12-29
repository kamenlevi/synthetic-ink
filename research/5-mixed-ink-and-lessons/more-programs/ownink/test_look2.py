import sys, time, numpy as np, importlib.util as U; sys.path.insert(0, 'LABS/ownink'); import maker as N
q_ = U.spec_from_file_location('oldm', 'LABS/ownink/old/maker_1747.py'); M = U.module_from_spec(q_); q_.loader.exec_module(M)
class W: tiles = 0
g = np.random.default_rng(0); wins = []
for _ in range(6): w = W(); w.low = np.stack([N.O.cv2.normalize(N.O.cv2.GaussianBlur(g.standard_normal((256, 256)).astype(np.float32), (0, 0), 3), None, 60, 160, N.O.cv2.NORM_MINMAX) for _ in range(17)]).astype(np.uint8); w.low[6] += 90; w.bare4 = np.ones((256, 256), bool); w.bare4[:40, :90] = 0; w.open4 = w.bare4; wins.append(w)
need = np.zeros((32, 32), bool); need[6:26, 5:27] = 1; q = np.zeros((32, 32), np.float32); q[10:20, 10:20] = .01; ring = (need & (q == 0)).astype(np.float32); ring /= ring.sum() * 17; want = np.full(17, 110., np.float32); wr = wins[2].low[:, 100:132, 60:92].astype(np.float32); bad = 0; w_ = 0; t = [0, 0]
for k in range(12):
    for near in ('mean', 'ring'):
        o = []
        for i, m in enumerate((M, N)): u = time.process_time(); o.append(m.look(wins, need, q, ring, want, wr, 6, np.random.default_rng(k), 1500, 1, near, lambda w, a, b: a > 700)); t[i] += time.process_time() - u
        bad += o[0][1:] != o[1][1:]; w_ = max(w_, o[1][0] / o[0][0] - 1)
print('worst score over the exact best by %.4f;' % w_, 'same place:', 24 - bad, 'of 24; ms a call, before', round(t[0] / 24 * 1e3), 'after', round(t[1] / 24 * 1e3))
