"""lab p4mirror train3p4m.py: arms PUBR / PUBQ on a Paris4 CELL ((257) 3 mirror: --cell P4A trains on half P4B and is the mirror's PUBR-M / PUBQ-M; --cell P4B = tonight, for the identity control only).
the painter lab train3p4.py f77560fd is imported UNCHANGED (md5 asserted); its __main__ block is copied here line for line, with two changes: (1) world_p4 -> mbuild.world (= mcell.world_p4m: the cell's kit / items pins and a leak assert), and the C.make + Union lines -> mbuild.union_full (the same lines, moved);
(2) (258) 16dd191e section 5 logging: the batch source is wrapped by mlog.logged_train (train3p4fl 29ac917a's LogPool / step-loss lines, outermost after C.Ahead), --log N (200), --stop-after N.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); FN = HERE if os.path.exists(f'{HERE}/train3p4.py') else 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, FN]
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
P4_MD5 = 'f77560fdd905f404080d240f1d96c3fa'; md5f(f'{FN}/train3p4.py') == P4_MD5 or sys.exit('REFUSED: train3p4.py is not f77560fd')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4 as P4; sys.argv = _argv
import mcell, mlog, mbuild
X, L, T3, G, A, C, M, stem3, S, ARMS, SEEDS = P4.X, P4.L, P4.T3, P4.G, P4.A, P4.C, P4.M, P4.stem3, P4.S, P4.ARMS, P4.SEEDS
def code(): return {'train3p4m.py': md5f(os.path.abspath(__file__)), 'mcell.py': md5f(f'{HERE}/mcell.py'), 'mlog.py': md5f(f'{HERE}/mlog.py'), 'mbuild.py': md5f(f'{HERE}/mbuild.py')} | P4.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items')]; p.add_argument('--cell', required=True, choices=['P4A', 'P4B']); p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true')
    p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args(); cell = a.cell
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in ARMS and s in SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}{"M" if cell == "P4A" else ""}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    D, TU, W, src, _ = T3.world(a, px, a2, c, s, sp, False); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool, unchanged
    DP, TUP, WP, srcP = mbuild.world(A, a2, S, a.kit, a.items, px, s, cell); keep = srcP if arm == 'PUBR' else sorted(srcP)[::4]
    u, pP = mbuild.union_full(a2, px, p0, DP, TUP, WP, keep, s, M.ts(c, s)); e4 = float(np.dot(np.diff(np.r_[0, px.CMIX, 1])[:3], u.share)); print('UNION', arm, 'cell', cell, 's', s, 'n0', u.n0, 'nP4', u.nP, 'share by class', [round(x, 4) for x in u.share], 'expected P4 share of real slots', round(e4, 4), 'P4 windows', len(keep), 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(u, a.helpers, a.steps) if a.helpers else u; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm=arm, cell=c, p4cell=cell, train_half=mcell.CELLS[cell]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, p4cell=cell, train_half=mcell.CELLS[cell]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, p4_windows=len(keep), n0=u.n0, nP4=u.nP, share=u.share, expected_p4_share=e4, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), kit=mcell.CELLS[cell]['kit'], items=mcell.CELLS[cell]['items'],
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), logger=md5f(os.path.abspath(__file__))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
