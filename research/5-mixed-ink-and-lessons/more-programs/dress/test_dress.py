"""test_dress.py: controls on made-up papyrus. (1) dressing brings donor numbers to the host's; (2) donor dressed as itself comes back within one grey; (3) closed px stay 0, no other px does; (4) a stroke's px stay where they are: a planted line keeps its place; (5) RED: a wrong host must be seen as wrong."""
import sys, time, os; SIDE = int(os.environ.get("SIDE", 1024)); sys.path.insert(0, '.'); import dress as D, own as O, numpy as np, cv2
def paper(seed, s1, s2, link, amp, m):
    r = np.random.default_rng(seed); n = r.standard_normal((17, SIDE, SIDE)).astype(np.float32); f = np.stack([cv2.GaussianBlur(l, (0, 0), sigmaX=s1, sigmaY=s2) for l in n]); f /= f.std(); o = f.copy()
    for z in range(1, 17): o[z] = link * o[z - 1] + np.sqrt(1 - link ** 2) * f[z]
    return np.clip(np.rint(o * amp + m + 25 * np.exp(-(np.arange(17) - 6) ** 2 / 12.)[:, None, None]), 1, 255).astype(np.uint8)
class Fake:
    def __init__(s, v): s.v = v; s.id = ('x', 0); s.open = (v > 0).all(0); s.b = np.zeros(v.shape[1:], np.uint8); s.bare = s.b == 0; p = lambda m: np.pad(m, ((0, 256 - m.shape[0]), (0, 256 - m.shape[1]))); s.bare4 = p(O.quarter(s.bare & s.open).all((1, 3))); s.open4 = s.bare4.copy()
    def cut(s, y, x): return np.array(s.v[:, y:y + 128, x:x + 128])
def mixed(seed, a, link, amp, m):
    """fine and coarse grain together, so that strength falls as gently as on real rolls (0841 to 0139: .56 to 1.8 by wave)"""
    p = [paper(seed + 100 * k, s, s * a, link, 40, 100).astype(np.float32) for k, s in enumerate((.5, 1.5, 4.))]; o = sum(w * (q - q.mean((1, 2), keepdims=True)) for w, q in zip((.35, .6, 1.), p)); return np.clip(np.rint(o * amp / 40 + m + 25 * np.exp(-(np.arange(17) - 6) ** 2 / 12.)[:, None, None]), 1, 255).astype(np.uint8)
if __name__ == '__main__':
    old = len(sys.argv) > 1          # 'old': the first toy, strength falling a million times within a few waves; failed at .583 with version 1 of the map
    t = time.time(); r = np.random.default_rng(1); st = lambda v: D.stats([Fake(v)], r, most=400); d1, d2, h1, h2, x = (paper(1, 1.2, 1.2, .65, 18, 70), paper(2, 1.2, 1.2, .65, 18, 70), paper(3, 1.4, 2.4, .8, 25, 85), paper(4, 1.4, 2.4, .8, 25, 85), paper(5, .8, .8, .3, 30, 60)) if old else (mixed(1, 1., .65, 18, 70), mixed(2, 1., .65, 18, 70), mixed(3, 1.3, .8, 25, 85), mixed(4, 1.3, .8, 25, 85), mixed(5, .8, .3, 40, 60)); d2[:, 100:130, 200:260] = 0
    a, h = st(d1), st(h1); dr = D.Dresser(a, h); o = dr(d2); hh = st(h2); print('host against host', D.compare(h, hh)); print('donor as it is', D.compare(st(d2), hh)); g = D.compare(st(o), hh); print('grey way', D.compare(st(D.Dresser(a, h, 'grey')(d2)), hh)); print('dressed', g); red = D.compare(st(D.Dresser(a, st(x))(d2)), hh); print('RED, wrong host', red)
    me = D.Dresser(a, a)(d2); print('as itself: largest change', int(np.abs(me.astype(int) - d2).max())); print('closed px kept', bool((o[:, 100:130, 200:260] == 0).all()), '| open px at 0:', int((o[:, :100] == 0).sum()))
    p = d2.astype(np.float32); p[4:9, 300:, 380:384] += 30; q = dr(np.clip(p, 1, 255).astype(np.uint8)).astype(float) - o; c = q[4:9, 330:480, 340:424].mean((0, 1)); print('planted line at px 40 to 43 comes out at', int(c.argmax()), 'strength', c.max().round(1), 'beside', c[:30].mean().round(2)); assert g['strength'] < .12 and red['strength'] > .3 and np.abs(me.astype(int) - d2).max() <= 1 and 40 <= c.argmax() <= 43; print('TESTS HOLD', f'{time.time() - t:.0f} s')
