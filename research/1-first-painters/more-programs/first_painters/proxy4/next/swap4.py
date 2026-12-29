"""LETTER SWAP: the pairing that pair4.py was meant to be. pair4's bare twins left memory its use: a letter's pixels were ink in half the crops, the background's in none, so knowing where a letter may be still ranked them first (PAIR_READ: memory +.236 -> +.219).
 arms XL, XH (strength .068 / .170, as L / H): batch 16 = 8 spots x 2. Crop j carries letter A on its own spot (the same draw as arm L's), crop 8 + j the SAME papyrus with another letter B of the same scroll instead, same jitter, turn and flip. LABELLED ARE ONLY pixels that are ink in exactly one of the two and outside the other's halo, on papyrus known to be blank: ink in one crop, blank in the other. So EVERY labelled pixel is ink in exactly half of its crops; where it lies says nothing, and inside a crop the reader still has to tell A's pixels from B's. No ordinary blank crop, no background label.
 B's paint is scaled to the host window's grey spread, so its strength there is what was drawn. B lies on A's tile, moved by up to 40 px so that both letters keep free pixels.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, pair4 as P, cutter as C; G, A, T = P.G, P.A, P.T
T.DOSE |= {'XL': T.DOSE['L'], 'XH': T.DOSE['H']}; G.ARMS = {k: (1, 0, 0) for k in T.DOSE}; pool0, code0 = G.pool, G.code; MIN = 60          # labelled pixels of each letter a crop must show
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    p = pool0(arm, a2, px, D, TU, W, seed, ink, src)
    if arm[0] != 'X': return p
    un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool); ids = ink.I[:, 2]; z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; n = px.TR
    def moved(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
    class Swap(type(p)):
        def duo(s, r):
            """-> crop with A, crop with B, labels of the first, labels of the second, bare crop, (window, class)"""
            for _ in range(400):
                i, e, _, _ = ink.use(r, False, px.CMIX); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); t = ink.lab[i]; ma = un(ink.M, i); box = s.lab[w][ty:ty + 160, tx:tx + 160]; blank = np.where(t == 255, box == 0, t == 0) | (t == 1)
                for _ in range(6):
                    j, f, _, _ = ink.use(r, False, px.CMIX)
                    if ids[j] == ids[i] or ink.sc[j] != ink.sc[i]: continue
                    dy, dx = (int(q) for q in r.integers(-40, 41, 2)); mb0 = un(ink.M, j); kb = moved(ink.lab[j] == 1, dy, dx, False); mb = moved(mb0, dy, dx, False); ea, eb = (t == 1) & ~mb, kb & ~ma & blank
                    if ea.sum() < 2 * MIN or eb.sum() < 2 * MIN: continue
                    lab = np.full(s.lab[w].shape, 255, np.uint8); q = lab[ty:ty + 160, tx:tx + 160]; q[ea] = 1; q[eb] = 0; pick = np.flatnonzero(ea if r.random() < .5 else eb); a = np.array(divmod(int(pick[r.integers(len(pick))]), 160)) + (ty, tx)
                    for _ in range(30):
                        c = a - r.integers(-s.reach, n + s.reach, 2)
                        if (c < 0).any() or (c > px.HW - n).any(): continue
                        l = lab[c[0]:c[0] + n, c[1]:c[1] + n]
                        if (l == 1).sum() >= MIN and (l == 0).sum() >= MIN: break
                    else: continue
                    y, x = int(c[0]), int(c[1]); V = np.array(s.v[w][:, y:y + n, x:x + n]); B = s.v[w][:, ty:ty + 160, tx:tx + 160]; ua = ink.crop(B, i, e); E = np.zeros((px.NL, 160, 160), np.float32); E[:, mb0] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[j]]); ub = np.clip(np.rint(B.astype(np.float32) + moved(E, dy, dx, 0)), 0, 255).astype(np.uint8); y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                    def put(u): v = V.copy(); v[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]; return g(v)
                    return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))
            raise AssertionError('no pair found')
        def at(s, k):
            X, Y = np.empty((16, px.NL, n, n), np.float32), np.empty((16, n, n), np.uint8)
            for j in range(8):
                r = np.random.default_rng([seed, 8686, k, j]); va, vb, la, lb, _, _ = s.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5
                for m, v, l in ((j, va, la), (8 + j, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
            return X, Y
    p.__class__ = Swap; return p
def code(): return {'swap4.py': A.md5f(os.path.abspath(__file__))} | code0()
G.pool, G.code = pool, code
if __name__ == '__main__':
    import argparse; q = argparse.ArgumentParser(); q.add_argument('cmd', choices=['train']); [q.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; q.add_argument('x', nargs=1); q.add_argument('--steps', type=int); q.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); q.add_argument('--go'); q.add_argument('--helpers', type=int, default=0); q.add_argument('--dry', action='store_true'); G.train(q.parse_args())
