"""Report-only (round-6 dev) CHECK: does a per-layer surface-height mismatch h_t - h_s explain out-of-range voxels of the planted dev3 crops?
NO obs scoring: executes the window / placement part of the UNEDITED obs.py source in memory, argus3 features stubbed, stopped before the line
'fit / score'; crops = exactly the crops of the base obs run (crop_bytes_md5 compared). gen_v07dev source is hooked in memory at the composition
line to keep, per placement, the FLOAT volume, B_s(l) (data/cbank/v07tab/BS, 4x table upsampled), B_t(l) (halo-excluded low-pass), blk, w, a R.
Voxels = cue mask (planted ink mask in the crop) x layers 6..21. LO = float < 0; HI = float > real q99.9 of the bin (205 / 202 / 198).
h = half-max edge as shell_op.surface_h (s0 13.5, sigma-1 in z, peak in [s0 - 7, s0 + 1], minimum within 10 layers above it, contrast >= 6, air
side by air_side) of the halo-mean B_s(l) / B_t(l) profile (h_s / h_t), and per column of the B volumes.
Counterfactual: the same composition with R shifted by s = clip(round(h_t - h_s), -3, 3) whole layers (0 if an edge is unclear or the air sides
differ); controls: the shifts permuted over placements, and the ORACLE shift in -3..3 that minimises the rms of B_s(l - s) - B_t(l).
DECISION RULE (fixed before the first run): YES iff (a) Spearman(|h_t - h_s|, out-of-range share) over crops has a source-segment bootstrap
95 % CI above 0, AND (b) the registered counterfactual lowers the pooled out-of-range share by >= 20 % relative and by more than the permuted one.
POST-HOC robustness block (added after the first run, frozen/surf_check_rule.py; the rule numbers above are unchanged): air side from the WINDOW's
blank mean profile (same edge rule, forced side; more placements registered), 'best' = per-placement shift in -3..3 with the fewest out-of-range
voxels (an upper bound for ANY integer shift), 'srcB' = composition on B_s instead of B_t (the bound for removing the whole background mismatch),
rms split of B_s - B_t, the same out-of-range shares on the matched REAL crops, and a known-shift unit test of edge() / shz().
"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUTJ = sys.argv[1]; OBS = f'{HERE}/obs.py'; sys.argv = [OBS] + sys.argv[2:]
src = open(OBS).read(); cut = src.index('# ---------------- fit / score ----------------'); src = src[:cut]
def rep(s, a, b): assert s.count(a) == 1, a; return s.replace(a, b)
src = rep(src, "def a3_add(d, vol):\n", "def a3_add(d, vol):\n    d['_a3'] = 0; return\n")
src = rep(src, "data.append(d); a3_add(d, outv)", "d['_hk'] = list(gen.HK); data.append(d); a3_add(d, outv)")
src = rep(src, "gen = load_mod('obs_gen', os.path.abspath(A.gen)) if MODE == 'synth' else None", "gen = load_hooked(os.path.abspath(A.gen))")
def load_hooked(path):
    import types
    s = open(path).read()
    s = rep(s, "                        if RW1: out[:, y0:y0 + h, x0:x0 + w] = blk + wv * (Bt - blk) + a * Rw * sc",
            "                        HK.append(dict(y0=y0, x0=x0, h=h, w=w, src=u['name'], seg=u['seg'], st=st, dl=dl, wv=wv[0].copy(), blk=blk.astype(np.float16), Bt=Bt.astype(np.float16), aR=(a * Rw).astype(np.float16), a=a))\n"
            "                        if RW1: out[:, y0:y0 + h, x0:x0 + w] = blk + wv * (Bt - blk) + a * Rw * sc")
    s = rep(s, "    cfg = cfg_full(cfg); assert cfg.get('bank_index_md5')", "    HK.clear(); cfg = cfg_full(cfg); assert cfg.get('bank_index_md5')")
    m = types.ModuleType('obs_gen'); m.__file__ = path; m.HK = []; exec(compile(s, path, 'exec'), m.__dict__); return m
G = dict(__name__='__main__', __file__=OBS, load_hooked=load_hooked); exec(compile(src, OBS, 'exec'), G)
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.stats import spearmanr, rankdata
import shell_op as SO
Q999 = dict(faint=205., mid=202., strong=198.); S0 = 13.5; TAB = f'{HERE}/../data/cbank/v07tab/BS'; LY = np.arange(28)
def edge(B, side=None):   # B (28, n) columns -> h (n,), ok (n,), sgn per column; same rule as shell_op.surface_h, per-column air side
    B = ndi.gaussian_filter1d(B.astype(np.float64), 1.0, axis=0, mode='nearest')
    lo, hi = (B[11] + B[10 + 1 - 0]) / 2, B[16]; sg = np.where(B[11] >= B[16], 1, -1) if side is None else np.full(B.shape[1], side); h = np.full(B.shape[1], np.nan); con = np.zeros(B.shape[1])
    for s in (1, -1):
        k = np.nonzero(sg == s)[0]
        if not len(k): continue
        q = B[:, k] if s > 0 else B[::-1][:, k]; a0, a1 = int(np.floor(S0 - 7)), int(np.ceil(S0 + 1)); z = LY[:, None]
        zp = a0 + q[a0:a1 + 1].argmax(0); big = np.where((z > zp) & (z <= zp + 10), q, np.inf); zm = big.argmin(0); n = np.arange(len(k)); pk, mn = q[zp, n], q[zm, n]; lev = (pk + mn) / 2
        cond = (q >= lev) & (z >= zp) & (z < zm); zc = 27 - cond[::-1].argmax(0); A_, B_ = q[zc, n], q[np.minimum(zc + 1, 27), n]
        hh = zc + np.clip((A_ - lev) / np.maximum(A_ - B_, 1e-6), 0, 1); h[k] = hh if s > 0 else 27 - hh; con[k] = pk - mn
    return np.where(con >= 6, h, np.nan), sg, con
def shz(R, s):
    if s == 0: return R
    o = np.zeros_like(R); (o.__setitem__(slice(s, None), R[:-s]) if s > 0 else o.__setitem__(slice(None, s), R[-s:])); return o
BSC = {}
def bs_full(p):
    if p['src'] not in BSC:
        with np.load(f"{TAB}/{p['src']}.npz") as z: BSC[p['src']] = z['bs'].astype(np.float32)
    b = BSC[p['src']]; return np.stack([cv2.copyMakeBorder(cv2.resize(x, (p['w'] - 2, p['h'] - 2), interpolation=cv2.INTER_LINEAR), 1, 1, 1, 1, cv2.BORDER_REPLICATE) for x in b])
P = {}; rows = []; vox = []
for d in [x for x in G['data'] if x['kind'] == 'synth']:
    C = 32; best = None
    for p in d['_hk']:   # the placement that owns most of the crop's ink-mask px
        ys, xs = np.nonzero(d['_mask']); Y = ys + d['_cy'] - C - p['y0']; X = xs + d['_cx'] - C - p['x0']; k = (Y >= 0) & (Y < p['h']) & (X >= 0) & (X < p['w']); k[k] &= p['dl'][Y[k], X[k]]
        if best is None or k.sum() > best[0]: best = (int(k.sum()), p, Y[k], X[k])
    n, p, Y, X = best
    if n < 5: continue
    key = id(p)
    if key not in P:
        Bs = bs_full(p); hl = p['wv'] > .05; Bt = p['Bt'].astype(np.float32); mS, mT = Bs[:, hl].mean(1), Bt[:, hl].mean(1); hh, sg, con = edge(np.stack([mS, mT], 1))
        dh = float(hh[1] - hh[0]) if np.isfinite(hh).all() and sg[0] == sg[1] else None
        rm = {s: float(np.sqrt(np.mean((shz(mS[:, None], s)[9:19, 0] - mT[9:19]) ** 2))) for s in range(-3, 4)}
        P[key] = dict(p=p, Bs=Bs, Bt=Bt, hs=hh[0], ht=hh[1], sg=sg.tolist(), con=con.tolist(), dh=dh, s=0 if dh is None else int(np.clip(round(dh), -3, 3)), so=min(rm, key=rm.get), rm=rm, mS=mS, mT=mT)
    rows.append(dict(d=d, P=P[key], Y=Y, X=X))
pl = list(P.values()); perm = np.random.default_rng(0).permutation(len(pl))
for i, q in enumerate(pl): q['sp'] = pl[perm[i]]['s']
L = slice(6, 22); R_ = []; V = []
for r in rows:
    q, p, Y, X, st = r['P'], r['P']['p'], r['Y'], r['X'], r['d']['st']; w = p['wv'][Y, X]; blk = p['blk'][:, Y, X].astype(np.float32); bt, bs = q['Bt'][:, Y, X], q['Bs'][:, Y, X]; aR = p['aR'][:, Y, X].astype(np.float32)
    base = blk + w * (bt - blk); o = {k: (base + shz(aR, s))[L] for k, s in (('none', 0), ('reg', q['s']), ('perm', q['sp']), ('oracle', q['so']))}
    hcs, sgs, _ = edge(bs); hct, sgt, _ = edge(bt); dc = np.where(sgs == sgt, hct - hcs, np.nan); f = o['none']; D = (bs - bt)[L]; lo, hi = f < 0, f > Q999[st]
    Dr = (shz(bs, q['s']) - bt)[L]; oor = lo | hi
    R_.append(dict(win=r['d']['win'], y0=p['y0'], x0=p['x0'], h=p['h'], w=p['w'], st=st, src=p['src'], seg=p['seg'], uid=r['d']['uid'], n=int(f.size), hs=float(q['hs']), ht=float(q['ht']), sg=q['sg'], con=q['con'], dh=q['dh'], s=q['s'], so=q['so'], rm=q['rm'],
                   gap_med=float(np.median(D)), aR_sd=float(aR[L].std()), dh_col=float(np.nanmedian(dc)) if np.isfinite(dc).any() else None,
                   rmsD=float(np.sqrt((D ** 2).mean())), rmsDr=float(np.sqrt((Dr ** 2).mean())), **{f'{a}_{k}': int((v < 0).sum() if a == 'lo' else (v > Q999[st]).sum()) for k, v in o.items() for a in ('lo', 'hi')}))
    ll = np.repeat(np.arange(16), f.shape[1]); V.append((st, D.ravel(), lo.ravel(), hi.ravel(), np.broadcast_to(np.abs(dc), f.shape).ravel(), ll, bs[L].ravel(), bt[L].ravel(), aR[L].ravel()))
OUT = dict(doc=__doc__, crop_bytes_md5=G['CROP_MD5'], centre_md5=G['CENTRE_MD5'], n_placements=len(pl), rows=R_); rng = np.random.default_rng(7)
print('crops', len(R_), 'placements', len(pl), 'crop md5', G['CROP_MD5'])
dh = np.array([q['dh'] if q['dh'] is not None else np.nan for q in pl]); ok = np.isfinite(dh); print('placements: both edges clear + same air side', int(ok.sum()), '| unclear edge', int(sum(not np.isfinite([q['hs'], q['ht']]).all() for q in pl)), '| air side differs', int(sum(q['sg'][0] != q['sg'][1] for q in pl)))
print('h_t - h_s p5/25/50/75/95', np.percentile(dh[ok], [5, 25, 50, 75, 95]).round(2), 'abs>=.5 %.2f abs>3 %.2f' % ((abs(dh[ok]) >= .5).mean(), (abs(dh[ok]) > 3).mean()), 'shift counts', {s: sum(q['s'] == s for q in pl) for s in range(-3, 4)}, 'oracle', {s: sum(q['so'] == s for q in pl) for s in range(-3, 4)})
def boot(f, rr, n=1000):
    sg = sorted({r['seg'] for r in rr}); by = {s: [r for r in rr if r['seg'] == s] for s in sg}; v = []
    for _ in range(n):
        x = [r for s in rng.choice(sg, len(sg)) for r in by[s]]
        try: v.append(f(x))
        except Exception: pass
    return np.nanpercentile(v, [2.5, 97.5]).round(3).tolist()
sh = lambda r, k='none', a=None: ((r[f'lo_{k}'] if a != 'hi' else 0) + (r[f'hi_{k}'] if a != 'lo' else 0)) / r['n']
for st in ('faint', 'mid', 'strong', 'all'):
    rr = [r for r in R_ if st in ('all', r['st'])]; rc = [r for r in rr if r['dh'] is not None]; vv = [x for x in V if st in ('all', x[0])]; c = [np.concatenate([x[i] for x in vv]) for i in range(1, 9)]; D, lo, hi, dcol, ll, bs, bt, aR = c
    print(f'== {st} n {len(rr)} (edge ok {len(rc)})  LO {lo.mean():.4f} HI {hi.mean():.4f}')
    for nm, m in (('all', np.ones(len(D), bool)), ('LO', lo), ('HI', hi)): print(f'   {nm:3s} B_s-B_t mean {D[m].mean():6.1f} med {np.median(D[m]):6.1f} | B_s {bs[m].mean():5.1f} B_t {bt[m].mean():5.1f} aR {aR[m].mean():6.1f} | |dh| col median {np.nanmedian(dcol[m]):.2f}')
    if len(rc) > 5:
        for a in (None, 'lo', 'hi'):
            f = lambda x, a=a: spearmanr([abs(r['dh']) for r in x], [sh(r, 'none', a) for r in x])[0]; print(f"   Spearman |dh| vs {a or 'LO+HI'} share {f(rc):.3f} CI {boot(f, rc)}", end=' ')
        f2 = lambda x: spearmanr([r['rmsD'] for r in x], [sh(r) for r in x])[0]; f3 = lambda x: spearmanr([r['aR_sd'] for r in x], [sh(r) for r in x])[0]; print(f'\n   vs rms(B_s-B_t) {f2(rc):.3f} CI {boot(f2, rc)} | vs sd(aR) {f3(rc):.3f} CI {boot(f3, rc)}')
        for lab, g in (('|dh|<.5', [r for r in rc if abs(r['dh']) < .5]), ('.5-1.5', [r for r in rc if .5 <= abs(r['dh']) < 1.5]), ('1.5-3', [r for r in rc if 1.5 <= abs(r['dh']) <= 3]), ('>3', [r for r in rc if abs(r['dh']) > 3])):
            if g: print(f"   {lab:8s} n {len(g):3d} LO {np.sum([r['lo_none'] for r in g]) / np.sum([r['n'] for r in g]):.4f} HI {np.sum([r['hi_none'] for r in g]) / np.sum([r['n'] for r in g]):.4f}")
    N = sum(r['n'] for r in rr); tot = lambda x, k: sum(r[f'lo_{k}'] + r[f'hi_{k}'] for r in x) / sum(r['n'] for r in x)
    print('   counterfactual', {k: 'LO %.4f HI %.4f sum %.4f' % (sum(r[f'lo_{k}'] for r in rr) / N, sum(r[f'hi_{k}'] for r in rr) / N, tot(rr, k)) for k in ('none', 'reg', 'perm', 'oracle')}, '| rel change reg %.3f CI %s' % (tot(rr, 'reg') / tot(rr, 'none') - 1, boot(lambda x: tot(x, 'reg') / tot(x, 'none') - 1, rr)), '| rms(B_s-B_t) %.1f -> %.1f' % (np.mean([r['rmsD'] for r in rr]), np.mean([r['rmsDr'] for r in rr])))
json.dump(OUT, open(OUTJ, 'w'), default=float)

# ---------------- post-hoc robustness ----------------
print('######## POST-HOC robustness')
pr = 60 + 45 / (1 + np.exp((LY - 14.2) / .8)) + 5 * np.exp(-((LY - 10) / 2.) ** 2); t_ = [(k, float((edge(shz(pr[:, None] - 60, k) + 60, 1)[0] - edge(pr[:, None], 1)[0])[0])) for k in (-3, -1, 0, 2, 3)]; print('unit test (applied shift, measured dh)', [(k, round(v, 2)) for k, v in t_])
D2 = f'{HERE}/../data/d1merged2'; WS = {}
def wside(w):
    if w not in WS:
        sv = np.load(f'{D2}/{w}/sv.npy', mmap_mode='r')[[11, 16]].astype(np.float32); t = np.load(f'{D2}/{w}/truth.npy'); m = (t <= 64) & np.load(f'{D2}/{w}/pap.npy').astype(bool); WS[w] = 1 if sv[0][m].mean() >= sv[1][m].mean() else -1
    return WS[w]
BW = G['BWIN']; tw = {id(r['P']): r['d']['win'] for r in rows}; nd = 0
for q in pl:
    a, b = wside(BW[q['p']['src']]), wside(tw[id(q)]); q['dw'] = None
    if a == b:
        hh, _, con = edge(np.stack([q['mS'], q['mT']], 1), a); q['dw'] = float(hh[1] - hh[0]) if np.isfinite(hh).all() else None
    else: nd += 1
    q['sw'] = 0 if q['dw'] is None else int(np.clip(round(q['dw']), -3, 3)); q['acc'] = np.zeros(7)
dw = np.array([q['dw'] for q in pl if q['dw'] is not None]); print('window-side: registered placements', len(dw), 'air side differs', nd, 'h_t - h_s p5/25/50/75/95', np.percentile(dw, [5, 25, 50, 75, 95]).round(2), 'share |dh|>=.5 %.2f' % (abs(dw) >= .5).mean())
T = []
for r in rows:
    q, p, Y, X, st = r['P'], r['P']['p'], r['Y'], r['X'], r['d']['st']; w = p['wv'][Y, X]; blk = p['blk'][:, Y, X].astype(np.float32); bt, bs = q['Bt'][:, Y, X], q['Bs'][:, Y, X]; aR = p['aR'][:, Y, X].astype(np.float32); base = blk + w * (bt - blk)
    oo = lambda v: np.array([(v[L] < 0).sum(), (v[L] > Q999[st]).sum()]); sw = {s: oo(base + shz(aR, s)) for s in range(-3, 4)}; q['acc'] += [sw[s].sum() for s in range(-3, 4)]
    D = (bs - bt)[L]; T.append(dict(st=st, seg=p['seg'], q=q, n=aR[L].size, sw=sw, srcB=oo(blk + w * (bs - blk) + aR), dw=q['dw'], v=(float((D ** 2).mean()), float(D.mean() ** 2), float(D.mean(1).var()), float((D - D.mean(1, keepdims=True)).__pow__(2).mean()))))
for st in ('faint', 'mid', 'strong', 'all'):
    x = [t for t in T if st in ('all', t['st'])]; N = sum(t['n'] for t in x); S = lambda g, x=x: np.sum([g(t) for t in x], 0); pr_ = lambda v: 'LO %.4f HI %.4f sum %.4f' % (v[0] / N, v[1] / N, v.sum() / N)
    tot = lambda y, g: np.sum([g(t).sum() for t in y]) / np.sum([t['sw'][0].sum() for t in y]) - 1
    gw, gb = (lambda t: t['sw'][t['q']['sw']]), (lambda t: t['sw'][int(t['q']['acc'].argmin()) - 3])
    rl = [d for d in G['data'] if d['kind'] == 'real' and st in ('all', d['st']) and d['_mask'].sum() >= 5]; rv = [(d['x'][6:22][:, d['_mask']], Q999[d['st']]) for d in rl]; rn = sum(v.size for v, _ in rv)
    xc = [t for t in x if t['dw'] is not None]; f = lambda y: spearmanr([abs(t['dw']) for t in y], [t['sw'][0].sum() / t['n'] for t in y])[0]
    print(f"{st:6s} none {pr_(S(lambda t: t['sw'][0]))} | reg(window side) {pr_(S(gw))} rel {tot(x, gw):+.3f} CI {boot(lambda y: tot(y, gw), x)} | best {pr_(S(gb))} rel {tot(x, gb):+.3f} | srcB {pr_(S(lambda t: t['srcB']))} rel {tot(x, lambda t: t['srcB']):+.3f} CI {boot(lambda y: tot(y, lambda t: t['srcB']), x)}")
    print(f"       Spearman |dw| {f(xc):.3f} CI {boot(f, xc)} n {len(xc)} | real: value 0 {sum((v == 0).sum() for v, _ in rv) / rn:.4f} > q99.9 {sum((v > k).sum() for v, k in rv) / rn:.4f} | var(B_s-B_t) total {np.mean([t['v'][0] for t in x]):.0f} = offset {np.mean([t['v'][1] for t in x]):.0f} + layer profile {np.mean([t['v'][2] for t in x]):.0f} + in-plane {np.mean([t['v'][3] for t in x]):.0f}")
