"""PARIS4 OVERNIGHT DOSE ARMS (the painter lab; (256) 0749bf3e / (256a) b4cc577d 4 / (256b) 84e59e68; logging per (258) 16dd191e section 5). Arms C2, CMOST, CP40 (= (256)'s C+40); seeds 511-513 on cell 0B.
Imported UNCHANGED (md5-pinned): train3p4fl.py 29ac917a (-> train3p4f dc2cce03 -> train3p4 / train3arms15: PUBF-C's world, host remap, strict, f_fe3, LogPool, logged_train) and train3p40.py 0d0a9957 (k40, restrict40, Union40).
PAINT, every arm = PUBF-C's as filed ((256a) 4): F_FE3 = f_fe3('PUBFC', C_PUBF 1461f236) = 2.4351...; hosts HOSTS_P4 8c659055; (255f) strict on the paint pool; route B's ink_0B outlines; swap / mix seed M.ts('0B', s).
THE ONE NEW OBJECT, MixD(real, paint, seed, R, B, P): batch k = real.at(k) (PUB's 16-crop batch: real slots 0-7, blank slots 8-15), KEEPING real slots 0..R-1 and blank slots 8..8+B-1, then P swap pairs; pair i
  is train3arms15.MixB's own lines (rng([seed, 8686, k, i]), paint.duo, gain / offset / tilt, rot90, flip), placed at R + B + 2i (view a) and R + B + 2i + 1 (view b). So MixD(8, 4, 2) is MixB byte for byte (Mac check), and:
  C2    = MixD(8, 6, 4): 22 crops, 8 real (C1's), 6 blank (27 %, (256b)), 4 pairs (2 x C1's). Its slots 0-11 = C1's 0-11, 12-13 = PUB's blank 12-13, 14-17 = C1's pairs.
  CMOST = MixD(2, 4, 5): 16 crops, 2 real (25 % of base: PUB's slots 0-1), 4 blank (C1's 8-11), 5 pairs (pairs 0-1 = C1's).
  CP40  = train3arms15.MixB (unchanged) over PUB40's real source: train3p40's Union40 on the 40 C letters with restrict40, built by train3p40's own lines; 16 crops (PUB40's slots 0-11 + C1's 2 pairs).
Steps 19 200, net, LR, augmentation: unchanged. New code -> (256) 4: one replay of C2's lowest seed, classed by (258) 5 (PASS bitwise / NONDETERMINISM = identical batches + step-1 loss / FAULT).
Logging: train3p4fl's LogPool (first --log batches: md5 / float64 sum / shape / dtype of x and y) + step loss; --stop-after N writes only the step log.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
FL_MD5, P40_MD5 = '29ac917a54906911be77512478c6468d', '0d0a9957039adb2df97244157b720cdf'
md5f(f'{H}/train3p4fl.py') == FL_MD5 or sys.exit('REFUSED: train3p4fl.py is not 29ac917a'); md5f(f'{H}/train3p40.py') == P40_MD5 or sys.exit('REFUSED: train3p40.py is not 0d0a9957')
import train3p4fl as FL
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p40 as P40; sys.argv = _argv
F0, P4, X, X15, T3, A, C, M, L, stem3, HOSTS_MD5, CF = FL.F0, FL.P4, FL.X, FL.X15, FL.T3, FL.A, FL.C, FL.M, FL.L, FL.stem3, FL.HOSTS_MD5, FL.CF
LAYOUT = {'C2': (8, 6, 4), 'CMOST': (2, 4, 5), 'CP40': (8, 4, 2)}; ARMS = tuple(LAYOUT)
class MixD:
    """PUB's batch k cut to R real + B blank crops, then P swap pairs by MixB's own per-pair lines"""
    def __init__(s, real, paint, seed, R, B, P): s.real, s.paint, s.seed, s.R, s.B, s.P, s.k = real, paint, seed, R, B, P, 0
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        X0, Y0 = s.real.at(k); keep = list(range(s.R)) + list(range(8, 8 + s.B)); n = len(keep) + 2 * s.P
        Xo = np.empty((n,) + X0.shape[1:], X0.dtype); Yo = np.empty((n,) + Y0.shape[1:], Y0.dtype); Xo[:len(keep)], Yo[:len(keep)] = X0[keep], Y0[keep]; z = np.linspace(-1, 1, X0.shape[1], dtype=np.float32)[:, None, None]; o0 = len(keep)
        for i in range(s.P):
            r = np.random.default_rng([s.seed, 8686, k, i]); va, vb, la, lb, _, _ = s.paint.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5      # train3arms15.MixB's own lines for pair i
            for m, v, l in ((o0 + 2 * i, va, la), (o0 + 2 * i + 1, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); Xo[m], Yo[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
        return Xo, Yo
def pub40(a, px, a2, c, s, p0, DP, TUP, WP, srcP):
    """PUB40's real source, by train3p40's own lines (its __main__ L56-58): PUB's RP pool p0 + P4A's pool restricted to the 40 C letters -> Union40"""
    pP = C.make(a2, px, DP, TUP, WP, M.ts(c, s), src=P4.S.real_part(a2, DP, TUP, srcP, s, 100))
    K, nl = P40.k40(DP, a.cfile, px); pP = P40.restrict40(pP, K, px, DP); return P40.Union40(p0, pP, M.ts(c, s), px, a2), dict(letters=nl, letter_windows=sorted({w for w, _, _ in K}), masked_ink_px=pP.masked_ink_px, strict_blank_removed_p4a=pP.strict_blank_removed)
def build(a, px, a2, c, s, sp):
    """-> (batch source, F_FE3, strict px, info) for arm a.arm. Order as train3p4f / train3p40: world, PUB's real pool, the P4 world, [PUB40's union], host remap, PUBF-C's paint pool"""
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                   # PUB's (MB's) real pool, unchanged
    DP, TUP, WP, srcP = P4.world_p4(a.kit, a.items, px, a2, s); info = {}
    if a.arm == 'CP40': real, info = pub40(a, px, a2, c, s, real, DP, TUP, WP, srcP)
    hr = FL.remap(ink, a.hosts); set(ink.w) <= set(WP) or sys.exit('REFUSED: a host is not a kit_P4B window')
    X15.MODE = 'FE3'; X15.F_FE3 = F = FL.f_fe3('PUBFC', a.cfile); pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = FL.strict(pp, DP); sm = M.ts(c, s)
    R, B, P = LAYOUT[a.arm]; paint = X15.swapped(pp, ink, px, sm)
    z = X15.MixB(real, paint, sm) if a.arm == 'CP40' else MixD(real, paint, sm, R, B, P); return z, F, nbd, dict(info, host_windows=hr['host_windows'], layout=dict(real=R, blank=B, pairs=P, crops=R + B + 2 * P))
def code(): return {'train3p4n.py': md5f(os.path.abspath(__file__)), 'train3p4fl.py': FL_MD5, 'train3p40.py': P40_MD5} | F0.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--cfile', default=CF[0])
    p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); a.arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert a.arm in ARMS and s in P4.SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not the filed run'; F0.m0_check(); md5f(a.cfile) == CF[1] or sys.exit('REFUSED: not C_PUBF 1461f236')
    os.makedirs(a.out, exist_ok=True); nm = f'T3__{a.arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, F, nbd, info = build(a, px, a2, c, s, sp); print('DOSE', a.arm, 's', s, 'F_FE3', round(F, 6), 'hosts', HOSTS_MD5[:8], info, 'strict px', nbd, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = FL.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm=a.arm, cell=c, seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, F_FE3=F, strict_blank_removed=nbd, info=info,
                   logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=a.arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F, hosts=HOSTS_MD5, strict_blank_removed=nbd, filed_255f='91c74aa2', filed='(256) 0749bf3e / (256a) b4cc577d / (256b) 84e59e68', c_file=CF[1], info=info, kit=P4.KIT_MD5, items=P4.ITEMS_MD5, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split),
                   threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg)), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
