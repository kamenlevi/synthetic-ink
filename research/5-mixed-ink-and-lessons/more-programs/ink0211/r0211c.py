"""lab ink0211 r0211c.py: r0211 VERSION 3 = version 2 with ONE change: the moved-ink pairs also get 0211's GREY PROFILE.
Everything else is r0211b.py's, unchanged and imported: donors, outlines, places, draws, labels, twins, 16 real crops a step, start, loss, schedule. Arms: version 2's REAL_H, NONE_H and OWN_H, under the SAME NAMES (only the folder big/r0211c_main and the json's code md5 tell the versions apart); both views of every pair then pass through the map. OWN_H's own-place view uses its own window's quantiles and the same 0211 window.
THE MAP: a pair's host window has 33 quantiles a layer (out/GREY_0211.npz, q0139H); one of 0211's cleared windows is drawn (its own random stream, so no other draw moves); every px of both views gets the value that 0211's window has at the same quantile of the same layer. It is one rising curve a layer, the same for ink, twin and surroundings: it can't mark where the ink is. From 0211 it uses only these quantiles (17 layers x 33 per window), no px and no map.
r0211c.py build N OUT.npz | train START K DEV OUT (as r0211b.py; ARMS defaults to REAL_H,NONE_H,OWN_H)"""
import os, sys, inspect; os.environ.setdefault('ARMS', 'REAL_H,NONE_H,OWN_H')
H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import r0211b as B, grey as G0, numpy as np; Z, S = B.Z, B.S
V2 = 'eeda4b96a39e73a8c274585b605541c5'; GF = f'{H}/out/GREY_0211.npz'; assert S.md5f(B.__file__) == V2; NM = {'REAL_H': 'REAL_G', 'NONE_H': 'NONE_G'}; SEED = 930950
g = np.load(GF); QH = dict(zip(g['win'].astype(str), g['q0139H'])); Q0, TURN = g['q0211'], g['turn'].astype(str)
def pick(seed, k, j): r = np.random.default_rng([SEED, seed, k, j]); t = sorted(set(TURN)); return Q0[r.choice(np.flatnonzero(TURN == t[r.integers(len(t))]))]      # a turn first, then one of its windows: big turns don't count more
def dress(V, w, st, q0):
    """V uint8 (17, h, w), already 0211-like; its window w, the units the trainer uses -> the same crop in 0211's grey profile, uint8 again"""
    y = G0.lut((V.astype(np.float32) - st[0]) / st[1], QH[w], q0); return np.where(V > 0, np.clip(np.rint(y * st[1] + st[0]), 1, 255), 0).astype(np.uint8)
def patched():
    """B.Mix.at with the one change, made in its own source; every replaced piece must occur exactly once"""
    c = inspect.getsource(B.Mix); a = "tu = lambda V, u=i: Z.turned(np.pad(V, pad, 'reflect'), s.hs[s.real.w[u]][0])[:, 48:-48, 48:-48]"; assert c.count(a) == 1
    c = c.replace(a, "q0 = PICK(s.seed, k, j); tu = lambda V, u=i: DRESS(Z.turned(np.pad(V, pad, 'reflect'), s.hs[s.real.w[u]][0])[:, 48:-48, 48:-48], s.real.w[u], s.hs[s.real.w[u]][1:], q0)"); n = dict(vars(B)); n.update(PICK=pick, DRESS=dress); exec(c, n); return n['Mix']
def build(n, out):
    R2, px, a2, torch, D, TU, real = Z.world(511); m2, m3 = B.Mix(511, px, D, TU, real), patched()(511, px, D, TU, real); lay = lambda x, y: np.stack([np.median(x[i][:, y[i] == 0], 1) for i in range(len(x))]); A = []
    for k in range(int(n)): (X2, Y2), (X3, Y3) = m2.at(k), m3.at(k); assert (Y2 == Y3).all() and (X2[:16] == X3[:16]).all(); A.append((X2[16:].copy(), X3[16:].copy(), Y2[16:].copy()))
    x2, x3, y = (np.concatenate(v) for v in zip(*A)); want = np.median(Q0[:, :, 16], 0); print('same labels, same 16 real crops: OK'); r = lambda v: v.round(2).tolist()
    d = [np.median(lay(x[y_ok := np.array([(q == 0).sum() > 200 for q in y])], y[y_ok]), 0) for x in (x2, x3)]; print('bare px by layer, median | version 2', r(d[0]), '| version 3', r(d[1]), '| 0211', r(want)); e = [float(np.abs(v - want).mean()) for v in d]; print('distance to 0211: version 2', round(e[0], 3), 'version 3', round(e[1], 3))
    c = [np.array([[x[i][l][y[i] == 1].mean() - x[i + 1][l][y[i] == 1].mean() for l in range(17)] for i in range(0, len(x), 2) if (y[i] == 1).any()]) for x in (x2, x3)]; print('ink minus twin at layers 5-7 | version 2', c[0][:, 5:8].mean().round(3), '| version 3', c[1][:, 5:8].mean().round(3)); assert np.isfinite(x3).all() and e[1] < e[0]; np.savez(out, x=x3.astype(np.float16), y=y); print('BUILD OK')
def train(seed, K, DEV, out):
    B.Mix = patched(); src = inspect.getsource(B.train); a = 'repr(os.path.abspath(__file__))'; assert src.count(a) == 1; n = dict(vars(B)); exec(src.replace(a, repr(repr(os.path.abspath(__file__)))), n); n['train'](seed, K, DEV, out)
    for f in sorted(os.listdir(os.path.dirname(os.path.abspath(out)) if not os.path.isdir(out) else out)): print('file', f)
if __name__ == '__main__': {'build': build, 'train': train}[sys.argv[1]](*sys.argv[2:])
