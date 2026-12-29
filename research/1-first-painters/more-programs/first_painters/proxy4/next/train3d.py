"""STEP 3, the trainer: A's 3D reader (net HS, all 17 layers, frozen a2.train, full precision) on crops with the EVEN CUT (cutter.py), real and painted alike. Nothing is scored here; weights and records only.
ARMS  RP: real ink on exactly the windows the painted outlines came from | RP25: the first quarter of those windows (screen2d.real_part) | S, B: gate4.py's paint arms, same code, same draws | NS, NB: their scrambled twins: the SAME letters, places, depths and strengths; after everything else is done, the paint's values are shuffled over halo and layers together.
Seeds: each cell its own five (101-105, 111-115, 121-125, 131-135), as rule59.py's ADDC bound needs; all arms of a cell share them. Every arm of a seed sees the same 8 blank crops a batch (the pool's own, by seed and batch number).
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, gate4 as G, cutter as C, screen2d as S, stem3; A, M = S.A, S.M
ARMS = dict(RP=100, RP25=25, S='S', B='B', NS='S', NB='B'); NET, STEPS = 'HS', 19200; SEEDS = {c: tuple(range(101 + 10 * i, 106 + 10 * i)) for i, c in enumerate(A.CELLS)}; FILES = ('train3d.py', 'gate4.py', 'cutter.py', 'screen_le.py', 'screen2d.py', 'diag_ct.py')
def code(): return {f: A.md5f(f'{H}/{f}') for f in FILES} | G.code()
class Ink(G.Ink):
    shuffle = False
    def use(s, r, mix, cm):
        i, e, k, f = super().use(r, False, cm)
        if s.shuffle: e = np.asarray(e); e = np.random.default_rng([3131, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)]).permutation(e.ravel()).reshape(e.shape)
        return i, e, k, f
def pool(arm, a2, px, D, TU, W, c, s, src, ink):
    if arm in ('RP', 'RP25'): return C.make(a2, px, D, TU, W, M.ts(c, s), src=S.real_part(a2, D, TU, src, s, ARMS[arm]))
    ink.by = ink.plain_by; ink.kind = G.ARMS[ARMS[arm]]; ink.shuffle = arm[0] == 'N'; return C.make(a2, px, D, TU, W, M.ts(c, s), ink=ink, power=ink.kind[2])
def world(a, px, a2, c, s, sp, paint):
    D = A.Data(a.pack, int(c[0])); TU = A.units(px, D, D.names); w = sp['cells'][c]; W = a2.order(D, TU, {D.seg[n] for n in w['train']}, s); assert set(W) == set(w['train']) and not set(w['train']) & set(w['test']); d = f'{a.ink}/ink_{c}'; return D, TU, W, S.sources(D, d, c, w['train']), Ink(d, c, a.pack, D, A.md5f(a.split), False) if paint else None
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); Q = [q.split(':') for q in a.todo.split(',')]
    assert a.dry or a.steps == STEPS and G.STRONG == 1 and not G.DRYSET and all(int(q[2]) in SEEDS[q[1]] for q in Q), 'REFUSED: not the filed run'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; os.makedirs(a.out, exist_ok=True); last = None
    for arm, c, s in Q:
        s = int(s); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert arm in ARMS and c in A.CELLS
        if os.path.exists(f + '.json'): print('done already', nm); continue
        if not last or last[0] != (c, s): last = ((c, s), world(a, px, a2, c, s, sp, any(q[0] not in ('RP', 'RP25') for q in Q if q[1] == c and int(q[2]) == s)))
        D, TU, W, src, ink = last[1]; z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
        json.dump(dict(arm=arm, cell=c, seed=s, net=NET, steps=a.steps, dry=a.dry, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
