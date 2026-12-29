"""PARIS4 GROUP 2, LOGGING TRAINER for the test rulesdd191e section 2 and section 5 (the painter lab). train3p4f.py dc2cce03 is imported UNCHANGED (md5-pinned); its __main__ block (L42-51) is copied here line for line with the module's names bound from it, plus LOGGING ONLY:
  - every batch the trainer takes for its first LOG steps (default 200): md5 and float64 sum of the input array and of the label array (+ shape / dtype), logged by a wrapper around the batch source that returns each batch unchanged (outermost: after C.Ahead);
  - each step's loss for the first LOG steps: torch.Tensor.backward is wrapped for the duration of a2.train only, recording float(loss.detach()) before calling the original backward (reads the value, changes nothing).
  - --stop-after N: stop after N steps (the (258) control runs); then only the log is written (no weights, no record).
  - --bad MODE (KNOWN-BAD stand-ins of (258) 2 (d); Mac / cpu only, refused on cuda): host = the host table's ty changed by 1 px in every entry (ty - 1, or + 1 where ty is 0, so the crop stays inside its window; after the pinned table is loaded; the checker 20:28: a single entry may never be drawn in 200 batches, so it could pass by construction); bright = F_FE3 x 1.01; stream = the swap / mix seeds of another seed (512's) in the data stream; init = another weight-init seed (a2.train's seed + 1; the batch stream comes from C.Ahead's pool.at(k), which does not use that seed).
  Log: OUT/T3__ARM__0B__sS[__bad-MODE].steplog.json with every logged row, this file's md5, train3p4f's md5, argv. Logging-only proof: a Mac run with and without logging, 60 steps, byte-equal weights ((258) 2 (a)).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
F0_MD5 = 'dc2cce0382a953c206605679209bc3e9'; md5f(f'{H}/train3p4f.py') == F0_MD5 or sys.exit('REFUSED: train3p4f.py is not dc2cce03')
import train3p4f as F0
ARMS, P4, X, X15, T3, A, C, M, L, stem3, HOSTS_MD5, CF = F0.ARMS, F0.P4, F0.X, F0.X15, F0.T3, F0.A, F0.C, F0.M, F0.L, F0.stem3, F0.HOSTS_MD5, F0.CF
m0_check, remap, f_fe3, strict, code = F0.m0_check, F0.remap, F0.f_fe3, F0.strict, F0.code
class LogPool:
    """returns the source's batches unchanged; logs md5 / float64 sum of the first n"""
    def __init__(s, src, n): s.src, s.n, s.rows = src, n, []
    def batch(s, rng):
        b = s.src.batch(rng)
        if len(s.rows) < s.n:
            x, y = np.asarray(b[0]), np.asarray(b[1])
            s.rows.append(dict(k=len(s.rows), x_md5=hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest(), x_sum=float(x.astype(np.float64).sum()), x_shape=list(x.shape), x_dtype=str(x.dtype),
                               y_md5=hashlib.md5(np.ascontiguousarray(y).tobytes()).hexdigest(), y_sum=float(y.astype(np.float64).sum()), y_shape=list(y.shape), y_dtype=str(y.dtype)))
        return b
class Stop(Exception): pass
def logged_train(a2, torch, n, stop):
    """a2.train with the batch source wrapped and the step loss read at backward; raises Stop after `stop` steps when stop is set"""
    orig = a2.train
    def train(pool, net, seed, steps, device):
        lp = LogPool(pool, n); losses = []; ob = torch.Tensor.backward
        def bw(self, *x, **k):
            if len(losses) < n: losses.append(float(self.detach()))
            r = ob(self, *x, **k)
            if stop and len(losses) >= stop: raise Stop()
            return r
        torch.Tensor.backward = bw
        try: return orig(lp, net, seed, steps, device), lp.rows, losses
        except Stop: return None, lp.rows, losses
        finally: torch.Tensor.backward = ob
    return train
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--cfile', default=CF[0])
    p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); p.add_argument('--bad', choices=['host', 'bright', 'stream', 'init'], default=None); a = p.parse_args()
    a.bad is None or (a.device == 'cpu' and a.stop_after) or sys.exit('REFUSED: --bad runs only on the Mac (cpu) with --stop-after')
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in ARMS and s in P4.SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not the filed run'; m0_check(); os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    lg = f + ('' if a.bad is None else f'__bad-{a.bad}') + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool and route B's ink_0B, unchanged
    DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); hr = remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
    if a.bad == 'host': I = np.array(ink.I); I[:, 7] = np.where(I[:, 7] > 0, I[:, 7] - 1, I[:, 7] + 1); ink.I = I                                       # KNOWN-BAD (i): the host table's ty changed by 1 px in EVERY entry (the checker 20:28: one entry may never be drawn in 200 batches)
    X15.MODE = 'FE3'; X15.F_FE3 = F = f_fe3(arm, a.cfile)
    if a.bad == 'bright': X15.F_FE3 = F = F * 1.01                                                                                                       # KNOWN-BAD (ii): paint brightness x 1.01
    pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = strict(pp, DP)      # (255f) 91c74aa2: no label-0 px of the PAINT pool's windows within the audit's BD (FE3's 'blank' falls back to box == 0 outside the item)
    sm = M.ts(c, 512 if (a.bad == 'stream' and s != 512) else 511 if a.bad == 'stream' else s)                                                          # KNOWN-BAD (iii): another seed's data stream (swap / mix seeds)
    z = X15.MixB(real, X15.swapped(pp, ink, px, sm), sm); print('PUBF', arm, 's', s, 'F_FE3', round(F, 6), 'hosts', HOSTS_MD5[:8], hr['host_windows'], 'windows; strict window blank px removed', nbd, 'LOG', a.log, 'stop', a.stop_after, 'bad', a.bad, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s) + (1 if a.bad == 'init' else 0), a.steps, a.device)      # KNOWN-BAD (iv): init seed + 1
    json.dump(dict(arm=arm, cell=c, seed=s, bad=a.bad, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, F_FE3=F, strict_blank_removed=nbd,
                   logger=md5f(os.path.abspath(__file__)), train3p4f=F0_MD5, code=code(), filed='(258) 16dd191e', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F, hosts=HOSTS_MD5, strict_blank_removed=nbd, filed_255f='91c74aa2', c_file=CF[1] if arm == 'PUBFC' else None, kit=P4.KIT_MD5, items=P4.ITEMS_MD5, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split),
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), logger=md5f(os.path.abspath(__file__))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
