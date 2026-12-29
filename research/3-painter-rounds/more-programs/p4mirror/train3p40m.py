"""lab p4mirror train3p40m.py: arm PUB40 on a Paris4 CELL ((257) 3: --cell P4A = the mirror's PUB40-M on C_PUBF_M's 40 P4B teacher letters; --cell P4B = tonight on C_PUBF 1461f236, identity control only).
the painter lab train3p40.py 0d0a9957 is imported UNCHANGED (md5 asserted; restrict40 and Union40 used as they are); its __main__ block is copied line for line with three changes:
(1) world_p4 -> mbuild.world (= mcell.world_p4m); (2) k40 -> k40m = mbuild.load_c (the C file pinned to the cell's mcell c_file instead of C_PUBF's) + mbuild.letters_k (k40's per-letter lines); the C.make + restrict40 + Union40 lines -> mbuild.union_letters (moved); (3) (258) section 5 logging via mlog (train3p4fl 29ac917a's lines), --log, --stop-after.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); FN = HERE if os.path.exists(f'{HERE}/train3p4.py') else 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, FN]
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
P40_MD5 = '0d0a9957039adb2df97244157b720cdf'; md5f(f'{FN}/train3p40.py') == P40_MD5 or sys.exit('REFUSED: train3p40.py is not 0d0a9957')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p40 as P40; sys.argv = _argv
import mcell, mlog, mbuild
P4, X, L, T3, G, A, C, M, stem3, S = P40.P4, P40.X, P40.L, P40.T3, P40.G, P40.A, P40.C, P40.M, P40.stem3, P40.S
def k40m(DP, cfile, px, cell):
    """train3p40.k40 = the cell's pinned C file (mbuild.load_c) + k40's per-letter lines (mbuild.letters_k)"""
    Ls = mbuild.load_c(cfile, cell); return mbuild.letters_k(DP, Ls, px), len(Ls)
def code(): return {'train3p40m.py': md5f(os.path.abspath(__file__)), 'mcell.py': md5f(f'{HERE}/mcell.py'), 'mlog.py': md5f(f'{HERE}/mlog.py'), 'mbuild.py': md5f(f'{HERE}/mbuild.py')} | P40.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items')]; p.add_argument('--cell', required=True, choices=['P4A', 'P4B']); p.add_argument('--cfile', required=True); p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true')
    p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args(); cell = a.cell
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm == 'PUB40' and s in P4.SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}{"M" if cell == "P4A" else ""}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    D, TU, W, src, _ = T3.world(a, px, a2, c, s, sp, False); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool, unchanged
    DP, TUP, WP, srcP = mbuild.world(A, a2, S, a.kit, a.items, px, s, cell); K, nl = k40m(DP, a.cfile, px, cell)
    u, pP, nP_all = mbuild.union_letters(a2, px, p0, DP, TUP, WP, srcP, s, M.ts(c, s), K); e4 = float(np.dot(np.diff(np.r_[0, px.CMIX, 1])[:3], u.share)); print('UNION', arm, 'cell', cell, 's', s, 'n0', u.n0, 'nP4 (40 letters)', u.nP, 'of PUBR', nP_all, 'share by class', [round(x, 4) for x in u.share], 'expected P4 share of real slots', round(e4, 4), 'letter windows', len({w for w, _, _ in K}), 'K px', int(sum(k.sum() for _, k, _ in K)), 'ink px masked outside the 40', pP.masked_ink_px, 'blank px removed by the 8 px rule', pP.strict_blank_removed, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(u, a.helpers, a.steps) if a.helpers else u; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm=arm, cell=c, p4cell=cell, train_half=mcell.CELLS[cell]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, p4cell=cell, train_half=mcell.CELLS[cell]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, letters=nl, letter_windows=sorted({w for w, _, _ in K}), k_px=int(sum(k.sum() for _, k, _ in K)), letter_class=[b for _, _, b in K], masked_ink_px=pP.masked_ink_px, strict_blank_removed=pP.strict_blank_removed, filed_255g='7303d1f9', n0=u.n0, nP4=u.nP, nP4_pubr=nP_all, share=u.share, expected_p4_share=e4, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'),
                   split=A.md5f(a.split), kit=mcell.CELLS[cell]['kit'], items=mcell.CELLS[cell]['items'], c_file=mcell.CELLS[cell]['c_file'], threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), logger=md5f(os.path.abspath(__file__))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
