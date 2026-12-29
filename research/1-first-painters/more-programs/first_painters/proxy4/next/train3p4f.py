"""PARIS4 CROSS-SCROLL TRAINER, GROUP 2 (the painter lab; (250) / (255) 04ecce9e / (255c) f6e2a3fd / (255e) fb750415). Arms PUBF-M0 (tag PUBFM0) and PUBF-C (tag PUBFC).
PUBF = PUB's batch (MB-0B's real pool T3.pool('RP'), unchanged: real slots 0-7, blank slots 8-11) with its LAST 4 blank slots (12-15) replaced by 2 FE3 swap pairs: train3arms15.py ebc6a6be's XQ3 paint, imported UNCHANGED
  (MixB, swapped, duo_fe2, fe3, MODE 'FE3'), with ONE change of data: the swap pool is cutter.make on kit_P4B (half P4A's 180 kept windows; L.pool0('S') = train3d.pool, unchanged) and route B's ink_0B items keep every
  
  ink.I[:, 7:9] (ty, tx), ink.lab (labels rebuilt on the P4A host by main4so.Ink's lines), ink.iqr (gate4.Ink's line on kit_P4B). Only main4so.Ink.__init__ reads ink.I[:, 6] (grep), so the old host column is left as is.
  TARGETS: PUBF-M0 = XQ3's filed constants, which are the M0 recipe (F_FE3 1.36, A_FE3, OFF_FE3, P_FE3 0, CM_FE2, FIT_*), unchanged; M0's values are asserted against LAB's host_p4.py db460bcc text (not run).
  PUBF-C = the same with F_FE3 scaled by C's G8 / M0's G8 (C_PUBF.json 1461f236 only): the FE3 brightness is linear in F_FE3 (fe3: k = F_FE3 * ...). G9's SHAPE (A_FE3) is M0's; its level moves with F_FE3 (coupled in FE3).
    G5 and G6 are NOT changed by this code (G5: partner weights, within ITEMS3's sizes; G6: cannot be lowered without new items); their achieved values on the P4A hosts are measured and disclosed (the judge rules).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
P4_MD5, X15_MD5 = 'f77560fdd905f404080d240f1d96c3fa', 'ebc6a6be7d5ffe8c0af8f39e4d5925c3'; HOSTS_MD5 = '8c6590558f6121b47f84a9b612273991'; ARMS = ('PUBFM0', 'PUBFC')
md5f(f'{H}/train3p4.py') == P4_MD5 or sys.exit('REFUSED: train3p4.py is not f77560fd'); md5f(f'{H}/train3arms15.py') == X15_MD5 or sys.exit('REFUSED: train3arms15.py is not ebc6a6be')
import train3p4 as P4; import train3arms15 as X15; X, T3, A, C, M, S, stem3, L = P4.X, P4.T3, P4.A, P4.C, P4.M, P4.S, P4.stem3, X15.L
M0 = {'G5': 1380.5114741012742, 'G6': 198 / 449, 'G8': 0.11015919997499535}; HP4 = ('LABS/fe3host/host_p4.py', 'db460bcc0d4db0efea9f880f65311d8b')
CF = ('LABS/fe3host/out/C_PUBF.json', '1461f2367f955a92e44586c5cebb0869')
def m0_check():
    """"""
    if os.path.exists(HP4[0]): md5f(HP4[0]) == HP4[1] and "'G8': 0.11015919997499535" in open(HP4[0]).read() or sys.exit('REFUSED: host_p4.py M0 differs')
def f_fe3(arm, cfile):
    if arm == 'PUBFM0': return X15.F_FE3
    md5f(cfile) == CF[1] or sys.exit('REFUSED: not C_PUBF 1461f236'); g8 = json.load(open(cfile))['C']['G8']; return X15.F_FE3 * g8 / M0['G8']
_K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))      #
def strict(pp, DP):
    """(255f) 91c74aa2: in the PAINT pool only, window label 0 -> 255 where BD = dil((T >= 64) | ~P, 8) (CROP_AUDIT_PUBF's bad). Returns px changed"""
    n = 0
    for i, w in enumerate(pp.w):
        bd = cv2.dilate(np.ascontiguousarray((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool)).astype(np.uint8), _K8).astype(bool); m = (pp.lab[i] == 0) & bd; n += int(m.sum()); pp.lab[i][m] = 255
    return n
def remap(ink, hosts):
    """ink_0B's host side -> the P4A host table"""
    md5f(hosts) == HOSTS_MD5 or sys.exit('REFUSED: not the pinned host table'); Z = np.load(hosts, allow_pickle=False); n = len(ink.w); len(Z['host']) == n and Z['lab'].shape == (n, 160, 160) or sys.exit('REFUSED: host table size')
    ink.w = [str(w) for w in Z['host']]; I = np.array(ink.I); I[:, 7], I[:, 8] = Z['ty'], Z['tx']; ink.I = I; ink.lab = np.array(Z['lab']); ink.iqr = json.loads(str(Z['iqr'])); ink.al = None
    set(ink.w) <= set(ink.iqr) or sys.exit('REFUSED: a host without iqr'); return json.loads(str(Z['rec']))
def code(): return {'train3p4f.py': md5f(os.path.abspath(__file__)), 'train3arms15.py': X15_MD5} | P4.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--cfile', default=CF[0]); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in ARMS and s in P4.SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not the filed run'; m0_check(); os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # PUB's (MB's) real pool and route B's ink_0B, unchanged
    DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); hr = remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
    X15.MODE = 'FE3'; X15.F_FE3 = F = f_fe3(arm, a.cfile)
    pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = strict(pp, DP)      # (255f) 91c74aa2: no label-0 px of the PAINT pool's windows within the audit's BD (FE3's 'blank' falls back to box == 0 outside the item)
    z = X15.MixB(real, X15.swapped(pp, ink, px, M.ts(c, s)), M.ts(c, s)); print('PUBF', arm, 's', s, 'F_FE3', round(F, 6), 'hosts', HOSTS_MD5[:8], hr['host_windows'], 'windows; strict window blank px removed', nbd, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, X.NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F, hosts=HOSTS_MD5, strict_blank_removed=nbd, filed_255f='91c74aa2', c_file=CF[1] if arm == 'PUBFC' else None, kit=P4.KIT_MD5, items=P4.ITEMS_MD5, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split),
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
