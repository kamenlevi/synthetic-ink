"""lab ink0211 mklook.py: 0139's clear-ink look for hosts of 0139 itself, set on ONE half of 0139's segments (X or Y) or on all of them (S). Follows lab match's mk139.py; three changes, all because the hosts and letters are 0139's own:
 (1) letters and hosts come from the half's segments only; (2) the detail strength s and ref0 are solved on 0139's own near-bare spots; (3) brightness has its own curve from the edge inwards (measured: +4 at the edge, +10 beyond 18 px), written into the table as wb_px / wb_w and handed to the painter as its weight w.
"""
import os, sys, json, hashlib
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
LB = 'LABS/'; H = f'{LB}/ink0211'; FB = f'{LB}/fine/big'; Z = f'{LB}/learned3/frozen'
import importlib.util as U
def imp(n, f, md5): b = open(f, 'rb').read(); assert hashlib.md5(b).hexdigest() == md5, f; s = U.spec_from_file_location(n, f); m = U.module_from_spec(s); s.loader.exec_module(m); return m
I9 = imp('clearink_v9', f'{Z}/clearink_v9.py', '07a2c000fa771f8c8b70798f7e37912f'); G = I9.G; L = np.arange(17); BOX = np.zeros((128, 128), bool); BOX[32:96, 32:96] = True
core = lambda sd: m if (m := (sd <= -2) & BOX).sum() >= 40 else (sd <= 0) & BOX
def halves():
    J = json.load(open('LABS/first_painters/data/proxy4/SPLIT3.json'))['cells']['0B']['train']; w = [x for x in J if '_0139_' in x]; M = np.load(f'{FB}/FM_clearS.npz'); W = M['win'].astype(str); seg = lambda n: n.split('_')[2]; S = sorted({seg(x) for x in w}); n = {s: sum(seg(x) == s for x in W) for s in S}; o = sorted(S, key=lambda s: (-n[s], s)); h = {}; t = dict(X=0, Y=0); c = dict(X=0, Y=0)
    for s in o: k = min('XY', key=lambda q: (t[q], c[q], q)); h[s] = k; t[k] += n[s]; c[k] += 1
    return h, n
def main(H_):
    h, n = halves(); M = np.load(f'{FB}/FM_clearS.npz'); win = M['win'].astype(str); ok = np.array([w.split('_')[1] == '0139' and (H_ == 'S' or h[w.split('_')[2]] == H_) for w in win]); I = np.flatnonzero(ok); A = np.load(f'{FB}/F_clearS.npy', mmap_mode='r'); pl = M['place'].astype(str)[I]; x = lambda i, a: np.moveaxis(np.array(A[i, a]), 0, -1).astype(np.float32); sm = lambda v: np.convolve(np.pad(v, 1, 'edge'), np.array([1, 2, 1]) / 4, 'valid')
    print(H_, 'segments', [s for s in h if H_ == 'S' or h[s] == H_], 'letters', len(I), 'places', len(set(pl)))
    DB, FR, DE = [], [], []; edges = ((-4, 0), (-9, -4), (-18, -9), (-99, -18))
    for i in I:
        a, b, sd = x(i, 0), x(i, 1), M['sd'][i]; k = core(sd); f = [.5 * np.log(((v - G(v, 2.))[k] ** 2).mean(0)) for v in (a, b)]; DB.append(a[k].mean(0) - b[k].mean(0)); FR.append(f[0] - f[1])
        DE.append([(a[m][:, 4:8] - b[m][:, 4:8]).mean() if (m := (sd > p) & (sd <= q) & BOX).sum() >= 40 else np.nan for p, q in edges])
    DB, FR, DE = np.array(DB), np.array(FR), np.array(DE); e = np.nanmean(DE, 0); top = max(np.nanmean(DE[:, 2:]) if np.isfinite(DE[:, 3]).sum() < 10 else e[3], 1.); v0 = float(np.clip(e[0] / top, .2, 1.)); wbx, wby = [-18., 0., 4., 11.], [1., v0, .25 * v0, 0.]
    wt = lambda sd: np.interp(sd, wbx, wby).astype(np.float32); wm = np.mean([wt(M['sd'][i])[core(M['sd'][i])].mean() for i in I]); d = np.maximum(sm(DB.mean(0)) * np.interp(L, (1, 4, 8, 10.5), (0, 1, 1, 0)), 0) / wm; t = np.maximum(sm(FR.mean(0)) * np.interp(L, (2, 3, 8, 9.5), (0, 1, 1, 0)), 0)
    print('brightness, layers 4-7, by px inside 0-4 | 4-9 | 9-18 | 18+:', e.round(1).tolist(), '-> edge value', round(v0, 2)); g = np.random.default_rng([930100, ord(H_)]); P = g.permutation(len(I)); n1 = min(60, len(I) // 2); R0 = np.array([[.5 * np.log((((v := x(i, a)) - G(v, 2.))[core(M['sd'][i])] ** 2).mean(0)) for a in (1, 2, 3)] for i in I])
    T = dict(side='A', train_half='P4B', half=H_, source='PHerc0139 clear ink (lab fine patches), hosts 0139 near bare; lab ink0211 mklook.py. side / train_half are only what the module asks for: no Paris 4 px is used', version='139h-1', frame='abs', wf_px=[-30, 0, 2, 4], wf_w=[1., 1., .5, 0.], g=[[1.] * 17, [1.] * 17, [0.] * 17], h=[[0.] * 3] * 3, d=d.round(3).tolist(), ref0=np.exp(R0.mean((0, 1))).round(4).tolist(), p=.5, q=1., r=.7, b=0., edge_in=0., spread=dict(F=.2, d=.6, z=1.), wb_px=wbx, wb_w=wby)
    q = {k: np.asarray(T[k], np.float32) for k in ('g', 'h', 'd', 'ref0', 'wf_px', 'wf_w')}; C = []; s = np.where(t > 0, .05, 0).astype(np.float32)
    for j in P[:n1]: i = I[j]; b, sd = x(i, 1), M['sd'][i]; wf = np.interp(sd, q['wf_px'], q['wf_w']).astype(np.float32); C.append((b, core(sd), I9.look(b, wf, 0 * wf, dict(q, s=np.ones(17, np.float32)), .5, 1., .7), wt(sd)[..., None] * q['d'], R0[j, 0]))
    for _ in range(6): gn = np.mean([.5 * np.log((((y := np.clip(np.rint(b + Y * s + W), 0, 255)) - G(y, 2.))[k] ** 2).mean(0)) - r for b, k, Y, W, r in C], 0); s = np.where(t > 0, np.clip(s * np.clip((t + .004) / (gn + .004), .5, 2), 0, 1), 0).astype(np.float32)
    T['s'] = s.round(4).tolist(); f = f'{H}/looks/LOOK139_{H_}.json'; b = json.dumps(T, indent=1).encode(); open(f, 'wb').write(b); md = hashlib.md5(b).hexdigest(); I9.table(f, md); print(f, md)
    o = []; oe = []
    for j in P[n1:]:
        i = I[j]; b, sd = x(i, 1), M['sd'][i]; k = core(sd); B = np.moveaxis(b, -1, 0); w = wt(sd); y = np.moveaxis(np.clip(np.rint(B + I9.paint(B, sd <= 0, w, 8, 1., int(i), f, md)), 0, 255), 0, -1).astype(np.float32); o.append([y[k].mean(0) - b[k].mean(0), .5 * np.log(((y - G(y, 2.))[k] ** 2).mean(0)) - R0[j, 0]]); oe.append([(y[m][:, 4:8] - b[m][:, 4:8]).mean() if (m := (sd > p) & (sd <= r) & BOX).sum() >= 40 else np.nan for p, r in edges])
    o = np.array(o); u, ix = np.unique(pl, return_inverse=True); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(1000)]).astype(float); ci = lambda v: np.quantile((W @ v) / W.sum(1), (.025, .975))
    print('by px inside, layers 4-7: real', e.round(1).tolist(), '| paint', np.nanmean(oe, 0).round(1).tolist()); print('layer | brightness real | paint || FINE real | paint')
    for l in range(17): a, c = ci(DB[:, l]), ci(FR[:, l]); print(f'{l:2d} | {DB[:, l].mean():+.1f} [{a[0]:+.1f}, {a[1]:+.1f}] | {o[:, 0, l].mean():+.1f} || {FR[:, l].mean():+.3f} [{c[0]:+.3f}, {c[1]:+.3f}] | {o[:, 1, l].mean():+.3f}')
if __name__ == '__main__': main(sys.argv[1])
