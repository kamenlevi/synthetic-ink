"""lab p4mirror train3p4fm.py: the paint arms on a Paris4 CELL ((257) 3 / (259) 6 mirror: --cell P4A = PUBF-M0-M / PUBF-C-M / PUBF-A-M on HOSTS_P4M (P4B hosts) with C from C_PUBF_M; --cell P4B = tonight, identity control only).
the painter lab train3p4f.py dc2cce03 is imported UNCHANGED (md5 asserted; M0, strict, m0_check, X15, the paint and the pools used as they are). The __main__ block is train3p4fl.py 29ac917a's (L48-66: train3p4f's main + (258) logging), copied line for line
with --bad removed (bad = None) and these changes only: (1) world_p4 -> mbuild.world (= mcell.world_p4m); (2) remap -> mbuild.remap_m = train3p4f.remap's lines with the host table pinned to the cell's (mcell hosts), and remap + FE3 setting + pool0 + strict + swapped -> mbuild.paint_source (the same lines, moved);
(3) f_fe3 -> mbuild.f_fe3_m = train3p4f.f_fe3's expression (F_FE3 x G8 / M0's G8) with the C file pinned to the cell's c_file; arm PUBFA = the same expression on the cell's a_file ((259): PUBF-C's knob; refused while a_file is None);
(4) logging via mlog (train3p4fl's own LogPool / logged_train lines). Tag T3__<ARM>[M]__0B__sS.
build(a, px, a2, c, s, sp, cell) -> (z, info): the batch source in the main's order (T3.world + RP pool, mbuild.world, f_fe3_m, mbuild.paint_source = remap_m / FE3 / pool0 / strict / swapped, X15.MixB); info = ink (after remap), pp, paint (the swapped object), F, DP, TUP, WP, srcP, real, hr, nbd, sm.
  The main calls it, so the batch stream is the identity-checked one (lab p4tune's dials import it).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); FN = HERE if os.path.exists(f'{HERE}/train3p4f.py') else 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, FN]
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
F0_MD5 = 'dc2cce0382a953c206605679209bc3e9'; md5f(f'{FN}/train3p4f.py') == F0_MD5 or sys.exit('REFUSED: train3p4f.py is not dc2cce03')
import train3p4f as F0
import mcell, mlog, mbuild
P4, X, X15, T3, A, C, M, L, stem3 = F0.P4, F0.X, F0.X15, F0.T3, F0.A, F0.C, F0.M, F0.L, F0.stem3
m0_check, strict = F0.m0_check, F0.strict; ARMS = ('PUBFM0', 'PUBFC', 'PUBFA')
f_fe3_m = lambda arm, cell, cfile, afile: mbuild.f_fe3_m(arm, cell, cfile, afile, X15, F0.M0)
remap_m = mbuild.remap_m
def build(a, px, a2, c, s, sp, cell):
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool and route B's ink_0B, unchanged
    DP, TUP, WP, srcP = mbuild.world(A, a2, P4.S, a.kit, a.items, px, s, cell); arm = a.todo.split(':')[0]; F = f_fe3_m(arm, cell, a.cfile, a.afile); sm = M.ts(c, s)
    sw, hr, nbd, pp = mbuild.paint_source(a2, px, DP, TUP, WP, srcP, ink, a.hosts, cell, c, s, F, sm)      # remap_m, FE3 at F, pool0 + (255f) strict, swapped: train3p4f's lines in its order
    return X15.MixB(real, sw, sm), dict(ink=ink, pp=pp, paint=sw, F=F, DP=DP, TUP=TUP, WP=WP, srcP=srcP, real=real, hr=hr, nbd=nbd, sm=sm)
def code(): return {'train3p4fm.py': md5f(os.path.abspath(__file__)), 'mcell.py': md5f(f'{HERE}/mcell.py'), 'mlog.py': md5f(f'{HERE}/mlog.py'), 'mbuild.py': md5f(f'{HERE}/mbuild.py')} | F0.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cell', required=True, choices=['P4A', 'P4B']); p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--cfile', default=None); p.add_argument('--afile', default=None)
    p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args(); cell = a.cell; HM = mcell.CELLS[cell]['hosts']
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in ARMS and s in P4.SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not the filed run'; m0_check(); os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}{"M" if cell == "P4A" else ""}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, info = build(a, px, a2, c, s, sp, cell); F, hr, nbd = info['F'], info['hr'], info['nbd']; print('PUBF', arm, 'cell', cell, 's', s, 'F_FE3', round(F, 6), 'hosts', HM[:8], hr['host_windows'], 'windows; strict window blank px removed', nbd, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm=arm, cell=c, p4cell=cell, train_half=mcell.CELLS[cell]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, F_FE3=F, strict_blank_removed=nbd,
                   logger=md5f(os.path.abspath(__file__)), train3p4f=F0_MD5, code=code(), filed='(258) 16dd191e', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, p4cell=cell, train_half=mcell.CELLS[cell]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F, hosts=HM, strict_blank_removed=nbd, filed_255f='91c74aa2', c_file=mcell.CELLS[cell]['c_file'] if arm == 'PUBFC' else None, a_file=mcell.CELLS[cell]['a_file'] if arm == 'PUBFA' else None, kit=mcell.CELLS[cell]['kit'], items=mcell.CELLS[cell]['items'], train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split),
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), logger=md5f(os.path.abspath(__file__))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
