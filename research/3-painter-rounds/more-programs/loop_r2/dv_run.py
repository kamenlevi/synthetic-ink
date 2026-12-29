"""lab diverse dv_run.py: THE D CELLS' TRAINER (the test rules dd36a1fe / (281a) 363da806). A wrapper that imports train3p4r2.py 6dacd7bb UNCHANGED (md5 asserted; it asserts its own pins)
and changes only (1) which half (side A = R2.CELL 'P4A', the mirror: trains on P4B, HOSTS_P4M 44d5a369; side B = R2.CELL 'P4B', tonight's split as train3p4fu5 9dbebef4: trains on P4A,
HOSTS_P4 8c659055) and (2) the swap pool's pair draw: dv.install(z.paint, ...) on the batch object R2.build made for the U cell of that level (U1R0 = MixB, U4R0 = MixD(8, 8, 8)).
Untuned paint (F_FE3 = X15.F_FE3 1.36, F0.m0_check()), PUB's RP pool, 19 200 steps, Round 2's LR, (258) 5 logging by mlog (unchanged). The dials come from a DIALS json (md5 printed and
recorded); --off forces every dial off (the identity runs, (281) 3 (a)).
CELLS: DVA1 = side A level 1 (D1R0), DVA4 = side A level 4 (D4R0), DVB4 = side B level 4 (D4R0'). Tags T3__<CELL>__0B__sS (no Round 2 name reused).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); NX = os.environ.get('DV_NEXT') or (H if os.path.exists(f'{H}/train3p4r2.py') else 'LABS/first_painters/code/proxy4/next'); sys.path[:0] = [H, NX]          #
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
R2_MD5 = '6dacd7bbde82519cd08b5fc5d94c5de9'
md5f(f'{NX}/train3p4r2.py') == R2_MD5 or sys.exit('REFUSED: train3p4r2.py is not 6dacd7bb')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4r2 as R2; sys.argv = _argv
import numpy as np, cv2, mcell, mlog
sys.path.insert(0, H); import dv; sys.path.remove(H) if sys.path.count(H) > 1 else None   # v3: train3p4r2 puts next/ first and next/ now carries its own dv.py; this lab's dv.py must win
os.path.dirname(os.path.abspath(dv.__file__)) == H or sys.exit(f'REFUSED: dv imported from {dv.__file__}, not {H}')
X, X15, A, C, M, F0, stem3 = R2.X, R2.X15, R2.A, R2.C, R2.M, R2.F0, R2.stem3
CELLS = {'DVA1': dict(side='A', half='P4A', base='U1R0', level=1), 'DVA4': dict(side='A', half='P4A', base='U4R0', level=4), 'DVB4': dict(side='B', half='P4B', base='U4R0', level=4)}
SEEDS = (511, 512, 513)
def load_dials(f, off, side):
    """-> (dials dict, md5 of the file). The file carries 'side' and 'dials' (dv.OFF's keys; SP = the training side's area bins or false)"""
    J = json.load(open(f)); J.get('side') == side or sys.exit(f'REFUSED: dials file is for side {J.get("side")}, not {side}')
    miss = set(dv.OFF) - set(J['dials']); (set(J['dials']) <= set(dv.OFF) and miss <= set(getattr(dv, 'V3KEYS', ()))) or sys.exit('REFUSED: dials keys')      # v3: a file without the v3 dials = them OFF
    D = dict(dv.OFF) if off else dict(dv.OFF, **J['dials']); (D['Pm'] == 1 and D['Pw'] == 0) or side == '0211' or sys.exit('REFUSED: polarity dials (Pm, Pw) are a 0211-only option')          # v4: a Paris4 side (A / B) can never carry a polarity change
    return D, md5f(f)
def build(a, px, a2, c, s, sp, cell, D):
    """-> (batch source, F, info): R2.build for the cell's U base on the cell's half, then the diverse pair draw installed on its paint"""
    Z = CELLS[cell]; R2.CELL = Z['half']; z, F, info = R2.build(a, px, a2, c, s, sp, Z['base']); R2.CELL == Z['half'] or sys.exit('REFUSED: half changed')
    F == X15.F_FE3 == 1.36 or sys.exit('REFUSED: not untuned paint'); pool = z.paint; di = dv.install(pool, pool.ink_, px, X15, D)
    return z, F, dict(info, dv={k: v for k, v in di.items() if k != 'dials'}, dv_off=di['off'], base=Z['base'], half=Z['half'], side=Z['side'])
def code(): return {'dv_run.py': md5f(os.path.abspath(__file__)), 'dv.py': md5f(dv.__file__)} | R2.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--dials', required=True); p.add_argument('--off', action='store_true')
    p.add_argument('--steps', type=int, required=True); p.add_argument('--r10', default=None); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true')
    p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); cell, s = a.todo.split(':'); s = int(s); c = '0B'
    assert cell in CELLS and s in SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed D cell / seed'
    Z = CELLS[cell]; F0.m0_check(); md5f(a.cfile) == mcell.CELLS[Z['half']]['c_file'] or sys.exit(f'REFUSED: not the {Z["half"]} C file'); md5f(a.hosts) == mcell.CELLS[Z['half']]['hosts'] or sys.exit(f'REFUSED: not the {Z["half"]} host table')
    a.off and not a.stop_after and sys.exit('REFUSED: --off is for the identity runs only (needs --stop-after)')
    D, dmd5 = load_dials(a.dials, a.off, Z['side'])
    os.makedirs(a.out, exist_ok=True); nm = f'T3__{cell}{"OFF" if a.off else ""}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, F, info = build(a, px, a2, c, s, sp, cell, D); print('DV', cell, Z, 's', s, 'F_FE3', F, 'dials', dmd5, 'off', a.off, info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    rec = dict(arm=cell, cell=c, p4cell=Z['half'], train_half=mcell.CELLS[Z['half']]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
               F_FE3=F, dials=D, dials_file=dmd5, off=a.off, info=info, logger=md5f(os.path.abspath(__file__)), code=code(), filed='(281) dd36a1fe / (281a) 363da806; (258) 16dd191e 5')
    json.dump(dict(rec, batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w'), default=float); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(rec, net=X.NET, dry=a.dry, mode='FE3', hosts=mcell.CELLS[Z['half']]['hosts'], kit=mcell.CELLS[Z['half']]['kit'], items=mcell.CELLS[Z['half']]['items'], train_loss=loss, sec=time.time() - t, weights=md5f(f + '.pt'), split=md5f(a.split),
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg)),
              open(f + '.json.tmp', 'w'), default=float); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
