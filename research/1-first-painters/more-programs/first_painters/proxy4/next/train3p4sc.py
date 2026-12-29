"""
Cells: mirror (trains on half P4B), cell 0B, paint level 2 (MixD(8, 6, 4), 22 crops), public real ink only (R0 = PUB's RP pool), no real Paris4 letters, 19 200 steps, (255f) strict, (258) 5 logging. F_base = F_T' = 1.36 x G8_ALL / M0.G8 = 1.032320 (train3p4r2's value).
  Modes and switch are READ from lab p4tune's band file BANDS_271b 0e6d6773 (md5-pinned; its anchor must equal F_T'): MATCHED const 1; BROAD logu 2^-0.5..2^2.5; FAINT logu 2^-0.5..2^0.5; CURRIC BROAD then FAINT at its switch (15 360).
  The Dial is called as the band file says: per='use', force=True (MATCHED then sets F = F_T' x 1.0, the same float, so it must equal the undialled T' stream: identity control).
The world, real source and paint source are train3p4r2's own functions (imported UNCHANGED), in train3p4r2.build's order; the only addition is lab p4tune's Dial (dial_bright, imported UNCHANGED), installed on the batch object before C.Ahead,
with per='use' ((271) 1: draws f(seed, k, n, phase), seeded and logged). Seeds s511, s512; one CURRIC replay by (258) 5. Tag T3__SC<ARM>__0B__sS.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PINS = {'train3p4r2.py': '6dacd7bbde82519cd08b5fc5d94c5de9', 'dial_bright.py': 'a61962633a9c29e2fc88ae1106a28c9c'}   # train3p4r2 the checker CHECKED 01:36; dial_bright the checker CHECKED 00:38, 8-view band gates PASS (RESULT_P4TUNE_BANDS3 d4b2247b)
for f_, m_ in PINS.items(): m_ is not None and md5f(f'{H}/{f_}') == m_ or sys.exit(f'REFUSED: {f_} not pinned / not the checked file')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4r2 as R2; sys.argv = _argv
import dial_bright as DB
FM, N, mbuild, mcell, mlog = R2.FM, R2.N, R2.mbuild, R2.mcell, R2.mlog; F0, P4, X, X15, T3, A, C, M, stem3 = R2.F0, R2.P4, R2.X, R2.X15, R2.T3, R2.A, R2.C, R2.M, R2.stem3
SEEDS = (511, 512); BANDS_MD5 = '0e6d67738a504bb2667ae0a1aa74995c'      # lab p4tune BANDS_271b.json, the checker CHECKED 00:50 (anchor_F_TP = train3p4r2's F_T')
def draws(d, K, nv):
    """the dial's factors for the logged batches k < K and view calls n < nv (n = 2i view a, 2i + 1 view b of pair i), recomputed from dial_bright's pure per-use rule
    (the draws happen in the forked C.Ahead helpers, so the parent's d.rows is empty or partial): factor(mode[phase], seed, -1, phase, (k, n)), phase = k >= switch"""
    return [[round(DB.factor(d.modes[int(k >= d.switch)], d.seed, -1, int(k >= d.switch), (k, n)), 9) for n in range(nv)] for k in range(K)]
def bands(path, F):
    md5f(path) == BANDS_MD5 or sys.exit('REFUSED: not BANDS_271b 0e6d6773'); B = json.load(open(path)); abs(B['anchor_F_TP'] - F) < 1e-15 or sys.exit('REFUSED: band anchor is not F_T')      # F = f_cell('Tp') computed BEFORE paint_source (which sets X15.F_FE3 = F)
    return {a: ([tuple(m) for m in v['modes']], v['switch']) for a, v in B['modes'].items()}
def build(a, px, a2, c, s, sp, arm):
    """train3p4r2.build's lines for a T' level-2 R0 cell, keeping `ink` for the dial; -> (dialled batch source, dial, info)"""
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)
    DP, TUP, WP, srcP = mbuild.world(A, a2, P4.S, a.kit, a.items, px, s, R2.CELL); real, info = R2.real_source(a, px, a2, c, s, p0, DP, TUP, WP, srcP, 'R0')
    F = R2.f_cell('Tp', a.cfile); sm = M.ts(c, s); sw, hr, nbd, pp = mbuild.paint_source(a2, px, DP, TUP, WP, srcP, ink, a.hosts, R2.CELL, c, s, F, sm); Rr, Bb, Pp = R2.LAY[2]
    md, swk = bands(a.bands, F)[arm]; z = N.MixD(real, sw, sm, Rr, Bb, Pp); d = DB.Dial(X15, ink, F, s, md, switch=swk, per='use', force=True); z = d.install(z)      # the band file's own call (its 'code' field)
    return z, d, dict(info, F_base=F, host_windows=hr['host_windows'], strict_blank_removed=nbd, layout=dict(real=Rr, blank=Bb, pairs=Pp, crops=Rr + Bb + 2 * Pp), dial=d.info())
def code(): return {'train3p4sc.py': md5f(os.path.abspath(__file__))} | PINS | R2.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--r10', required=True); p.add_argument('--bands', required=True); p.add_argument('--steps', type=int, required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in ('MATCHED', 'BROAD', 'FAINT', 'CURRIC') and s in SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed screen arm / seed'
    F0.m0_check(); md5f(a.cfile) == R2.CF_MD5 or sys.exit('REFUSED: not C_PUBF_M'); md5f(a.hosts) == mcell.CELLS[R2.CELL]['hosts'] or sys.exit('REFUSED: not HOSTS_P4M')
    os.makedirs(a.out, exist_ok=True); nm = f'T3__SC{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, d, info = build(a, px, a2, c, s, sp, arm); print('SCREEN', arm, 's', s, info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm='SC' + arm, cell=c, p4cell=R2.CELL, seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   info=info, dial_draws=draws(d, len(rows), 2 * info['layout']['pairs']), logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w'), default=float); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm='SC' + arm, screen_arm=arm, cell=c, p4cell=R2.CELL, train_half=mcell.CELLS[R2.CELL]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=info['F_base'], dial=info['dial'], hosts=mcell.CELLS[R2.CELL]['hosts'], c_file=R2.CF_MD5, r10=R2.R10_MD5,
                   kit=mcell.CELLS[R2.CELL]['kit'], items=mcell.CELLS[R2.CELL]['items'], filed_255f='91c74aa2', fileds='(266) 74ff1c4c / (267) f42a4db5 / (268) 5dcPLACE_A94 / (271) e1bfa33f', info=info, train_loss=loss, sec=time.time() - t, weights=md5f(f + '.pt'), split=md5f(a.split),
                   device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), code=code()), open(f + '.json.tmp', 'w'), default=float); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s', flush=True)
