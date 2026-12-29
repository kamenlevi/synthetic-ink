"""THE REPAIRED READER (PLAN_REPAIR.md): today's 3D reader with ONE change: the stem's two InstanceNorm3d (normalise over the whole crop) are BatchNorm3d (values learned in training, fixed afterwards), as in all other layers. Everything else is train3d.py 77438afd and learn3d.py 93c5c886: same data, crops, seeds, starting weights, steps, optimiser. Nothing is scored here.
ARMS  RB = RP, real labels | XB = XS, today's paint with letter swap. Net HB.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, learn3d as L; T3, G, A, C = L.T3, L.G, L.A, L.C; S, M, stem3 = T3.S, T3.M, T3.stem3; ARMS, STEPS, NET = T3.ARMS, T3.STEPS, 'HB'; SEEDS = T3.SEEDS; ARMS.update(RB=100, XB='S'); world = T3.world
def repair(m):
    """the stem's InstanceNorm3d -> BatchNorm3d of the same width; both start at scale 1, shift 0, so the starting weights stay those of the twin"""
    import torch; n = 0
    for i, x in enumerate(m.stem.features):
        if isinstance(x, torch.nn.InstanceNorm3d): m.stem.features[i] = torch.nn.BatchNorm3d(x.num_features); n += 1
    assert n == 2 and not any(isinstance(x, torch.nn.InstanceNorm3d) for x in m.modules()); return m
def add(px, a2):
    stem3.add(px, a2)
    if NET in a2.NETS: return
    b = px.build_net; px.build_net = lambda ch=(24, 48, 72, 96): repair(b(('stem',) + tuple(ch[1:]))) if ch[0] == 'stemb' else b(tuple(ch)); a2.NETS[NET] = ('stemb',) + tuple(a2.NETS['HS'][1:])
def pool(arm, a2, px, D, TU, W, c, s, src, ink): return T3.pool('RP', a2, px, D, TU, W, c, s, src, ink) if arm == 'RB' else L.swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, M.ts(c, s))
def code(): return {'train3b.py': A.md5f(os.path.abspath(__file__))} | L.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); Q = [q.split(':') for q in a.todo.split(',')]
    assert a.dry or a.steps == STEPS and G.STRONG == 1 and not G.DRYSET and all(int(q[2]) in SEEDS[q[1]][:4] and q[0] in ('RB', 'XB') for q in Q), 'REFUSED: not the filed run'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; os.makedirs(a.out, exist_ok=True); last = None
    for arm, c, s in Q:
        s = int(s); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert arm in ARMS and c in A.CELLS
        if os.path.exists(f + '.json'): print('done already', nm); continue
        if not last or last[0] != (c, s): last = ((c, s), world(a, px, a2, c, s, sp, any(q[0] != 'RB' for q in Q if q[1] == c and int(q[2]) == s)))
        D, TU, W, src, ink = last[1]; z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
        json.dump(dict(arm=arm, cell=c, seed=s, net=NET, steps=a.steps, dry=a.dry, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
