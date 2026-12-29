"""
The windows the ink crops come from are read from SRC.json (train3d reads the same list out of the painted item file, which is not in this package).

       ka_child.py probe DATA SEED DEVICE STEPS HELPERS      ms a step, after a warm-up
       ka_child.py run DATA OUT SEED DEVICE STEPS HELPERS    one training run: weights and record"""
import hashlib, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, train3d as T; A, C, S, M = T.A, T.C, T.S, T.M; CELL = '1B'
def world(d): cg5, px, a2, run = A.frozen(); T.stem3.add(px, a2); sp = json.load(open(f'{d}/SPLIT_1B.json')); D = A.Data(d, 1); assert set(D.names) == set(sp['train']), 'REFUSED: other windows than the training half'; return px, a2, D, A.units(px, D, D.names), sp
def pool(px, a2, D, TU, sp, s): W = a2.order(D, TU, {D.seg[n] for n in sp['train']}, s); assert set(W) == set(sp['train']); return C.make(a2, px, D, TU, W, M.ts(CELL, s), src=S.real_part(a2, D, TU, sp['src'], s, T.ARMS['RP']))
def prints(px, a2, p, s):
    import torch; o = {}
    for k in (0, 1, 9600, 19199): x, y = p.at(k); o[f'{s} labels {k}'] = np.array(hashlib.md5(np.ascontiguousarray(y).tobytes()).hexdigest()); o[f'{s} crops {k}'] = np.ascontiguousarray(x[:, ::4, ::16, ::16])
    torch.manual_seed(M.ts(CELL, s)); m = px.build_net(a2.NETS[T.NET]); o[f'{s} start weights'] = np.concatenate([v.float().numpy().ravel()[::50] for v in m.state_dict().values()]); return o
def same(a, b):
    """labels equal, numbers within 1e-4 -> (bool, largest difference)"""
    a, b = dict(np.load(a)), dict(np.load(b)); d = max((float(np.abs(a[k] - b[k]).max()) for k in a if 'labels' not in k and k in b and a[k].shape == b[k].shape), default=9.); return bool(set(a) == set(b) and all(str(a[k]) == str(b[k]) for k in a if 'labels' in k) and d <= 1e-4), d
if __name__ == '__main__':
    c, d = sys.argv[1:3]; cv2.setNumThreads(1); import torch; torch.set_num_threads(2); px, a2, D, TU, sp = world(d); T.stem3.full_precision()
    if c == 'check': np.savez(sys.argv[4], **{k: v for s in sys.argv[3].split(',') for k, v in prints(px, a2, pool(px, a2, D, TU, sp, int(s)), int(s)).items()}); print(json.dumps(same(sys.argv[4], f'{d}/REF.npz') if os.path.exists(f'{d}/REF.npz') else 'no REF')); sys.exit()
    out = None
    if c == 'run': out = sys.argv.pop(3)
    s, dev, steps, nh = int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]); p = pool(px, a2, D, TU, sp, s); tr = lambda k: a2.train(C.Ahead(p, nh, k) if nh else p, T.NET, M.ts(CELL, s), k, dev)
    if c == 'probe': p.k = 0; tr(min(40, steps)); p.k = 0; t = time.time(); tr(steps); print(json.dumps(dict(seed=s, steps=steps, ms_per_step=1000 * (time.time() - t) / steps)))
    elif c == 'run': t = time.time(); m, loss = tr(steps); f = f'{out}/KA__RP__{CELL}__s{s}'; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt'); json.dump(dict(arm='RP', cell=CELL, seed=s, net=T.NET, steps=steps, train_loss=loss, sec=time.time() - t, code=T.code(), child=A.md5f(os.path.abspath(__file__)), weights=A.md5f(f + '.pt'), device=torch.cuda.get_device_name(0) if dev == 'cuda' else dev, torch=torch.__version__, precision=T.stem3.precision() | dict(params=T.stem3.dtypes(m))), open(f + '.json', 'w')); print(f'RUN s{s}: {time.time() - t:.0f} s for {steps} steps')
    else: sys.exit('REFUSED: unknown command')
