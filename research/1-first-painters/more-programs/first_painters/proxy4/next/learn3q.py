"""QUARTER STRENGTH, stage 0 of PLAN_POD0211_R1.md: the 3D bench must call it TOO HARD. learn3d.py 93c5c886 unchanged (its letter-swap batches, seeds and training), one difference: every painted change is multiplied by .25 after its usual strength is set (gate4's STRONG), both scrolls of the cell. Seeds: the first two of today's XS readers, so each reader has a twin that differs in strength only.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, learn3d as L; T3, G, A, C = L.T3, L.G, L.A, L.C; G.STRONG = .25; T3.ARMS['XQ'] = 'S'; SEEDS = {'1A': (121, 122), '1B': (131, 132)}
def pool(arm, a2, px, D, TU, W, c, s, src, ink): assert arm == 'XQ' and G.STRONG == .25; return L.swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, T3.M.ts(c, s))
code1 = L.code
def code(): return {'learn3q.py': A.md5f(os.path.abspath(__file__)), 'STRONG': G.STRONG} | code1()
T3.pool, T3.code = pool, code
import argparse, json, time, cv2
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); import torch; torch.set_num_threads(2); T3.stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); Q = [q.split(':') for q in a.todo.split(',')]
    assert a.dry or a.steps == T3.STEPS and G.STRONG == .25 and not G.DRYSET and all(int(q[2]) in SEEDS.get(q[1], ()) and q[0] == 'XQ' for q in Q), 'REFUSED: not the filed run'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; os.makedirs(a.out, exist_ok=True); last = None
    for arm, c, s in Q:
        s = int(s); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert arm in T3.ARMS and c in A.CELLS
        if os.path.exists(f + '.json'): print('done already', nm); continue
        if not last or last[0] != (c, s): last = ((c, s), T3.world(a, px, a2, c, s, sp, any(q[0] not in ('RP', 'RP25') for q in Q if q[1] == c and int(q[2]) == s)))
        D, TU, W, src, ink = last[1]; z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, T3.NET, T3.M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
        json.dump(dict(arm=arm, cell=c, seed=s, net=T3.NET, steps=a.steps, dry=a.dry, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=T3.stem3.precision() | dict(params=T3.stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
