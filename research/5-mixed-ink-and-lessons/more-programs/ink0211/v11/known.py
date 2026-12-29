"""known.py (lab ink0211, Atra v11): the three published lines of 0211 (PLACE_E) as teaching crops. the judge 13:32:31 (3): PLACE_E only, 24 voxels or more from PLACE_H (lab firstink's FAR24 mask, md5 pinned), this Mac only. PLACE_F's own part, PLACE_D and PLACE_Dm are never opened here.
  known.py test | known.py make OUT N [pure]
Ink: lab firstink's outlines of argus3's strongest 5 % (pure: 2 %; the ring up to 5 % then teaches nothing). They are a model's marks, not letters read by eye.
Bare: only px of the weaker 70 % of argus3's map. The px between are 255: experts read letters in these lines that no model marks, so 'unmarked' is not 'bare' here.
Limit: this render has 17 layers, so the half layer isn't cured as in the new pieces; the trainer's shifts of the sheet cover it."""
import os, sys, json; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, ground as G; T = G.T; S = 'LABS/firstink/out/strips/02111_PLACE_E'; WEAK = .70; FAR = 'b69531b7fcf70de575031fadfbf53087'
def label(lab, m, open_, line):
    """lab: 0 bare, 1 ink, 255 unsure; m: the stored map"""
    ok = open_ & (line > 0); t = np.quantile(m[ok].astype(np.float32), WEAK); y = np.full(lab.shape, 255, np.uint8); y[ok & (lab == 0) & (m <= t)] = 0; y[ok & (lab == 1)] = 1; return y
def frame(ink, m):
    """is the map in the outlines' own frame? mean map on ink, unmoved against moved 8 px either way along the diagonal"""
    r = lambda d: float(np.roll(m, (d, d), (0, 1))[ink].mean()); return r(0), r(-8), r(8)
def corners(y, n, r):
    H, W = y.shape; ys, xs = np.nonzero(y == 1); o = []
    for _ in range(n * 400):
        if len(o) == n: break
        j = int(r.integers(len(ys))); a, b = (int(v) - int(r.integers(20, T - 20)) for v in (ys[j], xs[j]))
        if min(a, b) < 0 or a > H - T or b > W - T: continue
        q = y[a:a + T, b:b + T]
        if (q == 1).sum() >= 300 and (q == 0).mean() >= .15 and all(max(abs(a - c), abs(b - d)) >= 24 for c, d in o): o.append((a, b))
    return o
def pieces(y): return cv2.connectedComponentsWithStats((y == 1).astype(np.uint8), connectivity=8)
def make(out, n, kind='main'):
    load = lambda f: np.load(f'{S}/{f}.npy'); j = json.load(open(f'{S}/meta.json')); assert j['masks']['FAR24'] == FAR and 'PLACE_E' in j['mesh'], 'another mask or sheet'; V, P, F, L, m = load('V'), load('P'), load('FAR24'), load('LINE'), load('maps/argus3__f').astype(np.float32); lab = load('bank/lab_pure' if kind == 'pure' else 'bank/lab'); m = np.nan_to_num(m, nan=np.inf); assert V.shape[1:] == P.shape == F.shape == L.shape == m.shape == lab.shape
    op = P & F & np.isfinite(m); a = frame((lab == 1) & op, np.where(np.isfinite(m), m, 0)); assert a[0] >= max(a[1:]), ('the map does not lie on the outlines', a); y = label(lab, m, op, L); C = corners(y, int(n), np.random.default_rng([G.SEED, 77])); assert C
    q = [G.crop(V, op, y, p) for p in C]; X, Y = np.stack([a for a, _ in q]), np.stack([b for _, b in q]); k, _, st, _ = pieces(y); st = st[1:, 4]; assert (Y[(X == 0).all(1)] == 255).all()
    print(f'{len(X)} crops; {int((st >= 250).sum())} marked pieces of 250 px or more; ink {(y == 1).sum() * 9.362e-4 ** 2:.3f} cm2, bare {(y == 0).sum() * 9.362e-4 ** 2:.2f} cm2 of {op.sum() * 9.362e-4 ** 2:.2f} open; a crop: ink {(Y == 1).mean():.1%}, bare {(Y == 0).mean():.0%}'); G.write(out, X, Y, np.array([f'PLACE_E|{a}|{b}' for a, b in C]), 'INK0211_known_' + kind, "0211's three published lines, model outlines", grounds=['PLACE_E'], donors=['PLACE_E'], far24=FAR, marks=int((st >= 250).sum()))
def test():
    r = np.random.default_rng(4); H, W = 700, 1500; V = r.integers(40, 200, (17, H, W)).astype(np.uint8); op = np.ones((H, W), bool); op[:, 700:760] = False; line = np.zeros((H, W), np.uint8); line[100:350], line[350:600] = 1, 2; m = cv2.GaussianBlur(r.standard_normal((H, W)).astype(np.float32), (0, 0), 14); m /= m.std(); lab = np.zeros((H, W), np.uint8)
    for x in range(60, 1450, 130): m[200:260, x:x + 30] += 6; lab[190:270, x - 10:x + 40] = 255; lab[200:260, x:x + 30] = 1
    y = label(lab, m, op, line); ok = []; tell = lambda m_, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', m_)); C = corners(y, 30, np.random.default_rng(1)); X, Y = map(np.stack, zip(*[G.crop(V, op, y, p) for p in C]))
    tell(f'{len(C)} crops with ink and bare in each', len(C) >= 20 and all((q == 1).sum() >= 300 and (q == 0).any() for q in Y)); tell('closed px and px outside the lines teach nothing', (y[~op] == 255).all() and (y[line == 0] == 255).all() and (Y[(X == 0).all(1)] == 255).all()); ok_ = op & (line > 0); tell(f'bare is the weaker part only ({(y[ok_] == 0).mean():.0%} of the open px)', m[(y == 0)].max() <= np.quantile(m[ok_], WEAK) + 1e-5 and not ((y == 0) & (lab > 0)).any())
    a = frame((lab == 1) & op, m); b = frame((lab == 1) & op, np.roll(m, (8, 8), (0, 1))); tell(f'a map moved 8 px is noticed: {a[0]:.2f} {a[1]:.2f} {a[2]:.2f} | {b[0]:.2f} {b[1]:.2f} {b[2]:.2f}', a[0] == max(a) and b[0] < max(b)); print(sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(test=test, make=make)[sys.argv[1]](*sys.argv[2:])
