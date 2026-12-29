"""lab c6 train3c6.py: THE C6 ARM ON THE MIRROR (the test rules cd113b9a 3 / 5, (274a) ba03a933: 'paint with the ring matched to the 40-letter sample (3 places)'). New file; nothing frozen is edited.
C6 = T1R0 with FE2's neighbours on at P_FE3, placed under (255f)'s host rule ((274b) b16b0a05, option B: c6dial.make_neigh(strict=True), a neighbour's K only on box == 0), (and F_FE3 re-set only if (274) 3 (b4)'s provision is used; --f-neigh / --f-letter are not options here: both roles take T1R0's F).
  build: train3p4r2.py 6dacd7bb imported UNCHANGED (md5 asserted; it asserts its own pins), its build(a, px, a2, c, s, sp, 'T1R0') = T1R0's batch source exactly; then c6dial.C6Dial is installed on the swapped paint
  pool (z.paint) with F_letter = F_neigh = T1R0's F, the (274b) neighbour rule (strict; build(neigh='frozen') exists only for audit_c6's (e) known-bad), and P_FE3 = --p-fe3 (c6dial.set_p).
  At --p-fe3 0 the neighbour coin returns before any placement draw and the dial is a pass-through, so the batch stream is T1R0's ((274) 3 (d) checks it byte for byte).
main: train3p4r2's __main__ lines, with cell fixed to T1R0's filed seeds / steps, the dial installed after build, (258) 5 logging by mlog unchanged (LogPool outermost, after C.Ahead), the dial's F log (one JSON line per
  fe2x call: letters and neighbours, written by whichever process draws the batch) at OUT/<tag>.flog.jsonl, its md5 and the dial's info() in the steplog and the run JSON. Tag T3__C6__0B__sS.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); NX = HERE if os.path.exists(f'{HERE}/train3p4r2.py') else 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, NX]
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
R2_MD5 = '6dacd7bbde82519cd08b5fc5d94c5de9'; md5f(f'{NX}/train3p4r2.py') == R2_MD5 or sys.exit('REFUSED: train3p4r2.py is not 6dacd7bb')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4r2 as R2; sys.argv = _argv
import c6dial, mlog, mcell
X, X15, A, C, M, F0, stem3 = R2.X, R2.X15, R2.A, R2.C, R2.M, R2.F0, R2.stem3
BASE = 'T1R0'
def build(a, px, a2, c, s, sp, p_fe3, neigh, f_letter=None, f_neigh=None, flog=None, keep=False):
    """-> (batch source with the dial installed, F, info, dial). f_letter / f_neigh default to T1R0's F (audits pass other values for (274) 3 (b2) / (b3); the trainer never does)"""
    z, F, info = R2.build(a, px, a2, c, s, sp, BASE); pp = z.paint
    nf = None if neigh == 'frozen' else c6dial.make_neigh(X15, pp, px, True) if neigh == 'strict' else sys.exit('REFUSED: --neigh frozen|strict')
    D = c6dial.C6Dial(X15, pp, F if f_letter is None else f_letter, F if f_neigh is None else f_neigh, flog=flog, keep=keep, neigh=nf); zz = D.install(z); c6dial.set_p(X15, p_fe3)
    return zz, F, info, D
def code(): return {'train3c6.py': md5f(os.path.abspath(__file__)), 'c6dial.py': md5f(f'{HERE}/c6dial.py')} | R2.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--r10', required=True); p.add_argument('--steps', type=int, required=True)
    p.add_argument('--p-fe3', type=float, required=True); a_neigh = 'strict'
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); cell, s = a.todo.split(':'); s = int(s); c = '0B'
    assert cell == 'C6' and s in R2.CELLS[BASE]['seeds'] and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed C6 seed / run'
    F0.m0_check(); md5f(a.cfile) == R2.CF_MD5 or sys.exit('REFUSED: not C_PUBF_M 961b7e80'); md5f(a.hosts) == mcell.CELLS[R2.CELL]['hosts'] or sys.exit('REFUSED: not HOSTS_P4M')
    os.makedirs(a.out, exist_ok=True); nm = f'T3__C6__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    fl = f + '.flog.jsonl'; assert not os.path.exists(fl), 'F log exists already'
    z, F, info, D = build(a, px, a2, c, s, sp, a.p_fe3, a_neigh, flog=fl); print('C6 on', BASE, 's', s, 'F_FE3', round(F, 6), 'P_FE3', X15.P_FE3, 'neigh', a_neigh, info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    fmd5 = md5f(fl) if os.path.exists(fl) else None
    json.dump(dict(arm='C6', base=BASE, cell=c, p4cell=R2.CELL, train_half=mcell.CELLS[R2.CELL]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   F_FE3=F, P_FE3=float(X15.P_FE3), neigh=a_neigh, dial=D.info(), flog=fmd5, info=info, logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5; (274) cd113b9a', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg)
    print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', 'FLOG', fmd5, flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm='C6', base=BASE, spec=R2.CELLS[BASE], cell=c, p4cell=R2.CELL, train_half=mcell.CELLS[R2.CELL]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F, P_FE3=float(X15.P_FE3), neigh=a_neigh, dial=D.info(),
                   hosts=mcell.CELLS[R2.CELL]['hosts'], c_file=R2.CF_MD5, kit=mcell.CELLS[R2.CELL]['kit'], items=mcell.CELLS[R2.CELL]['items'], filed_255f='91c74aa2', fileds='(274) cd113b9a / (274a) ba03a933 / (274b) b16b0a05 / (269) b383b180', info=info, train_loss=loss, sec=time.time() - t,
                   weights=md5f(f + '.pt'), split=md5f(a.split), threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), flog=md5f(fl), code=code()), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
