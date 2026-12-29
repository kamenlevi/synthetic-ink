"""THE PRACTICE MIX RUN (PF0_MIX.md; the test rules, (113) 5, (114)): does today's paint help or hurt a reader that learns from REAL ink? Today's 3D reader (net HS), train3d.py 77438afd and learn3d.py 93c5c886 unchanged. TRAINING ONLY, nothing is scored here.
ARMS  MB = train3d's RP: 8 crops with real ink + 8 blank crops a batch, all real letters of the cell's training half.
      MX = the same batch, seed for seed, but 4 of its 16 crops (25 %: 2 of the real-ink crops, 2 of the blank ones) are 2 letter-swap pairs of today's paint (arm XS as trained before: letters of the OTHER fold, on this half's own papyrus). No decoys: today's paint has none. So MX sees the same real letters, 6 instead of 8 real-ink crops a batch.
Same start weights, steps, optimiser, crops and jitter in both arms. Fresh seeds.
PUBS: this file is train3mix.py with every label moved onto the ink (MOVE below); its one arm MS is arm MB on those labels. Same windows, seeds, steps and recipe.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, learn3d as L; T3, G, A, C = L.T3, L.G, L.A, L.C; M, stem3 = T3.M, T3.stem3; NET, STEPS, PAIRS = 'HS', T3.STEPS, 2; SEEDS = {'0A': (501, 502, 503, 504), '0B': (511, 512, 513, 514)}
MOVE = {'PHerc0139': (9, 9), 'PHerc0814': (9, 9), 'PHerc0500P2': (8, 8)}; UNKNOWN = 100          # PUBS: the public labels lie that far down and right of the ink
def moved(t, p, dy, dx):
    """lab scale128's real1s.py, word for word: px (y, x) gets the label that was written at (y + dy, x + dx); 100 = neither ink (128 or more) nor bare (64 or less) where that place is not visible papyrus"""
    o = np.full_like(t, UNKNOWN); h, w = t.shape; o[:h - dy, :w - dx] = np.where(p[dy:, dx:], t[dy:, dx:], UNKNOWN); return o
def straight(D): plain = D.T; D.plain = plain; D.T = lambda n: moved(np.asarray(plain(n)), D.P(n), *MOVE[D.q[n]['sample']]); return D
_Data = A.Data; A.Data = lambda *q, **k: straight(_Data(*q, **k))
class Mix:
    """batch k of the real arm with the last PAIRS ink crops and the last PAIRS blank crops replaced by swap pairs"""
    def __init__(s, real, paint, seed): s.real, s.paint, s.seed, s.k = real, paint, seed, 0
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        X, Y = s.real.at(k); z = np.linspace(-1, 1, X.shape[1], dtype=np.float32)[:, None, None]
        for i in range(PAIRS):
            r = np.random.default_rng([s.seed, 8686, k, i]); va, vb, la, lb, _, _ = s.paint.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5                     # learn3d's own lines for pair i
            for m, v, l in ((8 - PAIRS + i, va, la), (16 - PAIRS + i, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
        return X, Y
def pool(arm, a2, px, D, TU, W, c, s, src, ink):
    real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None); return real if arm == 'MS' else Mix(real, L.swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, M.ts(c, s)), M.ts(c, s))
def code(): return {'train3mixs.py': A.md5f(os.path.abspath(__file__))} | L.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, c, s = a.todo.split(':'); s = int(s)
    assert arm == 'MS' and s in SEEDS[c] and (a.dry or a.steps == STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, arm == 'MX'); z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(moved=MOVE, arm=arm, cell=c, seed=s, net=NET, steps=a.steps, dry=a.dry, pairs=PAIRS if arm == 'MX' else 0, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
