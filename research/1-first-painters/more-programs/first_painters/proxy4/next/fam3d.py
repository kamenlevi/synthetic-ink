"""THE PAINT FAMILY, 3D reader (the test rules): learn3d.py 93c5c886 unchanged, only the painter varies. Arms BASE-VERSION: BASE = S (usual blanks) or XS (letter swap), the recipe of the day; VERSION = P3 (halo varies from letter to letter), P4 (layers no longer in step), P34 (both), paintv.py. The version is applied to each letter's paint after today's strength law, with a random stream of its own, so a run draws the same letters, places, crops and strengths as today's reference of the same seed. On the way the weights are copied at 5 / 10 / 25 / 50 % of the steps (T3__..__steps.pt, for the simulator labs; nothing is read from them here, training is not touched: the copy is made after the optimiser's step and draws no random number). Laws: PAINT_LAWS.json, fitted on the cell's own training half only.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import json, numpy as np, learn3d as L3, paintv as PV; T3, G, A, C = L3.T3, L3.G, L3.A, L3.C; LAWS = '8ed3a8ce321b065876023f03bbc919a2'; VERS = ('P3', 'P4', 'P34'); SEEDS = L3.SEEDS; un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool)
def laws(): assert A.md5f(f'{H}/PAINT_LAWS.json') == LAWS, 'REFUSED: other laws'; return json.load(open(f'{H}/PAINT_LAWS.json'))
def dress(ink, ver, cell):
    """today's paint -> the version's; cell = the half whose law is used (the reader's TRAINING half, also for the crops it is read on)"""
    law, use0, zero = laws()[cell], type(ink).use, np.zeros((17, 160, 160), np.float32); assert ver in VERS
    def use(r, mix, cm):
        i, e, k, f = use0(ink, r, mix, cm); g = np.random.default_rng([2718, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)]); return i, PV.apply(ver, law, zero, un(ink.K, i), un(ink.M, i), np.asarray(e, np.float32), ink.iqr[ink.w[i]], ink.q0, g), k, f
    ink.use = use; return ink
pool1, code1 = T3.pool, T3.code
def pool(arm, a2, px, D, TU, W, c, s, src, ink): b, v = arm.split('-'); ink.__dict__.pop('use', None); return pool1(b, a2, px, D, TU, W, c, s, src, dress(ink, v, c))
def code(): return {f: A.md5f(f'{H}/{f}') for f in ('fam3d.py', 'paintv.py', 'PAINT_LAWS.json')} | code1()
import torch; Adam = torch.optim.AdamW; KEEP = (.05, .10, .25, .50)
class Copying(Adam):
    """AdamW, and after the steps in 'at' a CPU copy of the net's whole state (weights and running averages)"""
    at, got, net = (), {}, None
    def step(s, *a, **k):
        o = super().step(*a, **k); s.n = getattr(s, 'n', 0) + 1
        if s.n in Copying.at: Copying.got[s.n] = {k_: v_.detach().to('cpu', copy=True) for k_, v_ in Copying.net.state_dict().items()}
        return o
def watch(px):
    """remembers the net that is being trained"""
    b0 = px.build_net
    def build(d): Copying.net = b0(d); return Copying.net
    px.build_net = build
torch.optim.AdamW = Copying; T3.pool, T3.code = pool, code; [T3.ARMS.__setitem__(f'{b}-{v}', 'S') for b in ('S', 'XS') for v in VERS]
import argparse, json, time, cv2
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); watch(px); import torch; torch.set_num_threads(2); T3.stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); Q = [q.split(':') for q in a.todo.split(',')]
    assert a.dry or a.steps == T3.STEPS and G.STRONG == 1 and not G.DRYSET and all(int(q[2]) in SEEDS.get(q[1], ()) and '-' in q[0] for q in Q), 'REFUSED: not the filed run'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; os.makedirs(a.out, exist_ok=True); last = None
    for arm, c, s in Q:
        s = int(s); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert arm in T3.ARMS and c in A.CELLS
        if os.path.exists(f + '.json'): print('done already', nm); continue
        if not last or last[0] != (c, s): last = ((c, s), T3.world(a, px, a2, c, s, sp, any(q[0] not in ('RP', 'RP25') for q in Q if q[1] == c and int(q[2]) == s)))
        D, TU, W, src, ink = last[1]; z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); Copying.at, Copying.got = {max(int(f_ * a.steps), 1) for f_ in KEEP}, {}; m, loss = a2.train(z, T3.NET, T3.M.ts(c, s), a.steps, a.device); assert Copying.net is m and len(Copying.got) == len(Copying.at), 'copies are missing'; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt'); torch.save(Copying.got, f + '__steps.pt')
        json.dump(dict(arm=arm, cell=c, seed=s, net=T3.NET, steps=a.steps, dry=a.dry, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=T3.stem3.precision() | dict(params=T3.stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
