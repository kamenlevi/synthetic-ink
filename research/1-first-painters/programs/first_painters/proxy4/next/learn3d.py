"""SMALL 3D LEARNABILITY TEST (PLAN_3D_LEARN.md, the test rules), the swap arm. train3d.py 77438afd unchanged; one more arm:
 XS = arm S's paint (each scroll at its own strength, both scrolls of the cell) with swap4.py's LETTER SWAP batches: swap4 11e5975b's Swap class, copied word for word by script (below, between the two marks).
Arm S is train3d's own. ONE of S / XS is used, by the filed rule (PLAN_3D_LEARN.md); both run through this file. RP is run by train3d.py itself. Seeds: train3d's own first four a cell: 0B 111-114, 1A 121-124, 1B 131-134.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, train3d as T3, runpy; G, A, C = T3.G, T3.A, T3.C; MIN = 60
pool0, code0 = T3.pool, T3.code; T3.ARMS['XS'] = 'S'; SEEDS = {c: T3.SEEDS[c][:4] for c in ('0B', '1A', '1B')}
def swapped(p, ink, px, seed):
# --- swap4.py, word for word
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
# --- end
    p.__class__ = Swap; return p
def pool(arm, a2, px, D, TU, W, c, s, src, ink): p = pool0('S' if arm == 'XS' else arm, a2, px, D, TU, W, c, s, src, ink); return swapped(p, ink, px, T3.M.ts(c, s)) if arm == 'XS' else p
def code(): return {'learn3d.py': A.md5f(os.path.abspath(__file__))} | code0()
T3.pool, T3.code = pool, code
import argparse, json, time, cv2
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); import torch; torch.set_num_threads(2); T3.stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); Q = [q.split(':') for q in a.todo.split(',')]
    assert a.dry or a.steps == T3.STEPS and G.STRONG == 1 and not G.DRYSET and all(int(q[2]) in SEEDS.get(q[1], ()) and q[0] in ('S', 'XS') for q in Q), 'REFUSED: not the filed run'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; os.makedirs(a.out, exist_ok=True); last = None
    for arm, c, s in Q:
        s = int(s); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert arm in T3.ARMS and c in A.CELLS
        if os.path.exists(f + '.json'): print('done already', nm); continue
        if not last or last[0] != (c, s): last = ((c, s), T3.world(a, px, a2, c, s, sp, any(q[0] not in ('RP', 'RP25') for q in Q if q[1] == c and int(q[2]) == s)))
        D, TU, W, src, ink = last[1]; z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, T3.NET, T3.M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
        json.dump(dict(arm=arm, cell=c, seed=s, net=T3.NET, steps=a.steps, dry=a.dry, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=T3.stem3.precision() | dict(params=T3.stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
