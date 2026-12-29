"""Arm D1: delta painting with cgen v5. SCREEN on each model's own windows, built on the judge the test rulesb9f and DIAG5.md, section 'Arm D1' (both older than the first number). No held-out window, no ink reader. It chooses no setting.

stage 1 = new spots: A*, (b), (c), (d); REPORT_D1_<part>_model<f>.txt as soon as a model's part is done, then _pooled. Stage 2 = the delta alone in place (report-only). Stage 3 = D on the raw in-place output, inner letters.
--real = only rows that need no painter (controls, untouched base, ground, real vs real). --smoke = 1 step, few letters, every digit of a statistic is masked. Painted chunks are kept and reused."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.pop('CGEN5_CFG', None)
import ctypes, hashlib, inspect, json, re, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2, torch; from scipy import ndimage as ndi; import cg5, check5, detector5 as det, read_v5 as rd
S = os.path.dirname(os.path.dirname(H)); PACK = f'{S}/data/cgen5/pack'; A = sys.argv[1:]; OUT = A[0]; SMOKE, REAL = '--smoke' in A, '--real' in A; opt = lambda k, d: A[A.index(k) + 1] if k in A else d; DEV = opt('--device', 'cpu'); STG = '1' if REAL else opt('--stages', '123'); T0 = time.time(); m5 = cg5.md5f; torch.set_num_threads(4); cv2.setNumThreads(1); os.makedirs(f'{OUT}/arms', exist_ok=True)
N = {'train': dict(faint=2, mid=3, strong=2), 'inner': dict(faint=2, mid=3, strong=2)} if SMOKE else {'train': dict(faint=20, mid=40, strong=20), 'inner': dict(faint=8, mid=16, strong=8)}
STEPS = 1 if SMOKE else 16; RH = 20; R_RING = 3; NB = 200 if SMOKE else 1000; NREP = 2 if SMOKE else 10; SC = check5.SC; ix = {s: i for i, s in enumerate(SC)}; BINS = ('faint', 'mid', 'strong', 'all'); VS = ('real', 'X', 'base', 'paste', 'ptaper', 'plain'); vi = {v: i for i, v in enumerate(VS)}
FILED = 'LABS/checks/work/deliver_v8/preregs/the test rules'; assert m5(FILED) == '46970b9f8642207cb286540fcfe48472'
RJ = 'LABS/READERWORK/ds/LIST_b0c.json'; assert m5(RJ) == '1da6cdbcf57055debbbb2dcf4c488542'; RESV = {s for v in json.load(open(RJ))['reserved'].values() for s in v}; KIT = rd.FILED; assert m5(f'{PACK}/MANIFEST_V5.json') == KIT['MANIFEST_V5.json']; MF = json.load(open(f'{PACK}/MANIFEST_V5.json')); WIN = lambda f, *p: {q['win'] for q in MF['windows'] if q['fold'] == f and q['part'] in p}; HELD = json.load(open(f'{S}/data/cgen5/LIST_3e3.json')); h8 = lambda x: hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()[:8]
def say(*a): print(f'{time.time() - T0:6.0f}s', *a, flush=True)
def footprint(): b = (ctypes.c_uint64 * 64)(); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 2, ctypes.byref(b)); return b[9] / 2 ** 30
_color = cg5.color
def color(x, L): return _color(x.cpu(), L.cpu()).to(x.device)
cg5.color = color                                                                         # starting noise coloured on the CPU, the same bytes on every device
def net(f):
    o = f'{S}/data/pod_out/cgen5-f{f}/out'; n = f'fold{f}/final_w.pt'; assert m5(f'{o}/{n}') == json.load(open(f'{o}/RESULT_POD5.json'))['out_md5'][n]; k = rd.ckpt(f'{o}/{n}'); assert k['cfg']['fold'] == f and set(k['cfg']['wins']) == WIN(f, 'train'); m = cg5.build(tuple(k['cfg']['ch'])); m.load_state_dict(k['ema']); m.prior = torch.from_numpy(np.asarray(k['prior']['L'])); m.w = float(k['w']); return m.eval().to(DEV)
def gen(net, xs, Ms, Ts, seeds, paps):
    """cg5.generate (midpoint, frozen w) without its last line: the painted values inside M as float, before rounding. The smoke run asserts that their floor is cg5.generate's output"""
    NL, RS = cg5.NL, cg5.RS; w = float(net.w); P = [cg5.prep(x, M, T, p) for x, M, T, p in zip(xs, Ms, Ts, paps)]; c = torch.from_numpy(np.stack([p[0] for p in P])).to(DEV); m = c[:, 2 * NL:2 * NL + 1]
    z = torch.from_numpy(np.stack([np.random.default_rng(int(s)).standard_normal(x.shape, dtype=np.float32) for s, x in zip(seeds, xs)])).to(DEV); z = color(z, net.prior) * m; hot = [i for i, (M, T) in enumerate(zip(Ms, Ts)) if (T[M] > 0).any()] if w != 1 else []
    if hot: c0 = c[hot].clone(); c0[:, 2 * NL + 1:2 * NL + 2] *= 1 - m[hot]
    def vel(z, t):
        v = net(z, torch.full((len(z),), t, device=DEV), c).float()
        if hot: u = net(z[hot], torch.full((len(hot),), t, device=DEV), c0).float(); v = v.clone(); v[hot] = u + w * (v[hot] - u)
        return v
    with torch.no_grad():
        for k in range(STEPS): v = vel(z, k / STEPS); v = vel(z + v * m / (2 * STEPS), (k + .5) / STEPS); z = z + v * m / STEPS
    return [((r * RS + F) * iqr + med)[:, M] for r, (_, med, iqr, F), M in zip(z.cpu().numpy(), P, Ms)]
def put(x, M, v): o = x.copy(); o[:, M] = v; return o
def deliver(B, M, ink, zero):
    """the delta crop: X = B + (P(L, s) - P(0, s)) inside M, float, then rounded and clipped; outside M the bytes of B"""
    return put(B, M, np.clip(np.rint(B[:, M].astype(np.float64) + (ink.astype(np.float64) - zero.astype(np.float64))), 0, 255).astype(np.uint8))
# ---------------------------------------------------------------- letters and base spots
def around(T, M, pap): return pap & ~M & ~cg5.dil(T > 0, 8)
def items(f, part):
    """letters by bin, round-robin over surface components. Base spot: T = 0 in M dilated by 8 px, in the letter's own window if it has room, else in another window of the SAME SEGMENT; else the letter is dropped. Never another segment, so never another scroll"""
    P = cg5.Pack(PACK, f, part); assert not set(P.names) & WIN(1 - f, 'train', 'inner') and set(P.names) <= WIN(f, part) and not set(P.segs) & RESV and not set(P.names) & set(cg5.CFG['inner_skip']) and all(q['store'] in (str(f), f'i{f}') for q in P.w)
    seen = {(q[3], q[4]) for q in HELD[str(1 - f)]}; ok = set(); o = []; tried = {}                # letters of the other model's look are not used
    def whole(i):
        q = P.w[i]
        if i in ok: return
        n = P.sv[i].nbytes; p = f"{PACK}/sv_{q['store']}.npy"; a = np.load(p, mmap_mode='r').offset + q['index'] * n
        with open(p, 'rb') as h: h.seek(a); assert hashlib.md5(h.read(n)).hexdigest() == q['md5_sv17'], q['win']
        ok.add(i)
    for j, b in enumerate(cg5.BINS):
        r0 = np.random.default_rng([41, f, part == 'inner', j]); by = {}; got = 0; tried[b] = 0
        for c in r0.permutation(P.by[b]):
            if (P.names[int(P.comps[c, 0])], int(c)) not in seen: by.setdefault(P.unit[int(P.comps[c, 0])], []).append(int(c))
        ks = [str(k) for k in r0.permutation(sorted(by))]
        while got < N[part][b] and any(by.values()):
            for k in ks:
                if not by[k] or got >= N[part][b]: continue
                c = by[k].pop(); r = np.random.default_rng([42, c]); d = P.pos(r, comp=c, r=RH, mode='own'); tried[b] += 1
                if d is None: continue
                sib = [i for i in range(P.N) if P.segs[i] == d['seg'] and i != d['wi'] and P.pw[i] > 0]; hit = None
                for i in [d['wi'], *r.permutation(sib).tolist()]:
                    if (hit := P.blank_for(d['M'], r, 1500, win=int(i))): break
                if hit is None: continue
                i, y, x = hit; sl = (slice(y, y + cg5.S), slice(x, x + cg5.S)); T = cg5.clean_t(P.t[i][sl]); assert not T[d['M']].any() and P.segs[i] == d['seg'] and P.w[i]['sample'] == P.w[d['wi']]['sample']; whole(d['wi']); whole(i)
                o.append(dict(f=f, part=part, c=c, st=b, g=k, K=d['K'], M=d['M'], T=np.where(d['M'], d['T'], 0).astype(np.uint8), d=dict(x=np.array(d['x']), T=d['T'], pap=d['pap'], win=d['win']), b=dict(x=np.array(P.sv[i][(slice(None),) + sl]), T=T, pap=P.pap[i][sl], win=P.names[i]))); got += 1
    say('letters, model', f, part, len(o), {b: sum(q['st'] == b for q in o) for b in cg5.BINS}, 'of', tried, 'tried | components', len({q['g'] for q in o}), '| base spot in the same window', sum(q['b']['win'] == q['d']['win'] for q in o), ', same segment', sum(q['b']['win'] != q['d']['win'] for q in o)); return o
# ---------------------------------------------------------------- painting
NET = {}
def NT(f):
    if f not in NET: NET.clear(); NET[f] = net(f)
    return NET[f]
CODE = hashlib.md5((inspect.getsource(gen) + KIT['cg5.py']).encode()).hexdigest()
def field(q, n):
    """teacher field given to the painter: n = ink_b, ink_d (letter), zero_b, zero_d (strength 0 inside M)"""
    T = q[n[-1]]['T']; return np.maximum(T, q['T']) if n == 'ink_b' else T if n == 'ink_d' else np.where(q['M'], 0, T).astype(np.uint8)
def run(f, J):
    """J = (letter, name); both paintings of a letter use the same noise seed"""
    return gen(NT(f), [q[n[-1]]['x'] for q, n in J], [q['M'] for q, n in J], [field(q, n) for q, n in J], [500000 + q['c'] for q, n in J], [q[n[-1]]['pap'] for q, n in J])
CHK = {'floor': None}
def paint(I, side):
    """adds ink_<side>, zero_<side>: float values inside M. side b = base spot, d = in place"""
    nm = (f'ink_{side}', f'zero_{side}'); f, part = I[0]['f'], I[0]['part']; t0 = time.time(); sec = []
    for s in range(0, len(I), 4):
        B = I[s:s + 4]; p = f'{OUT}/arms/{side}_m{f}_{part}_{s:03d}.npz'; key = hashlib.md5(json.dumps([[(q['c'], q[side]['win'], h8(q[side]['x']), h8(q['M']), h8(q['T'])) for q in B], STEPS, DEV, CODE]).encode()).hexdigest()
        if os.path.exists(p) and str((z := np.load(p))['key']) == key:
            for i, q in enumerate(B): q.update({n: z[f'{n}_{i}'] for n in nm})
            continue
        J = [(q, n) for q in B for n in nm]; t = time.time(); v = run(f, J); sec.append(time.time() - t); assert all(np.isfinite(x).all() for x in v)
        for (q, n), x in zip(J, v): q[n] = x.astype(np.float32)
        if SMOKE and CHK['floor'] is None: w = cg5.generate(NT(f), [q[n[-1]]['x'] for q, n in J], [q['M'] for q, n in J], [field(q, n) for q, n in J], [500000 + q['c'] for q, n in J], steps=STEPS, paps=[q[n[-1]]['pap'] for q, n in J], device=DEV); CHK['floor'] = all(np.array_equal(np.clip(np.floor(x), 0, 255).astype(np.uint8), y[:, q['M']]) for x, y, (q, n) in zip(v, w, J)); assert CHK['floor'], 'not the filed sampler'; say('assert: floor of the float values == cg5.generate on', len(J), 'paintings')
        np.savez(p[:-4] + '.tmp.npz', key=key, **{f'{n}_{i}': q[n] for i, q in enumerate(B) for n in nm}); os.replace(p[:-4] + '.tmp.npz', p); say(f'model {f} {part} {side}: batch {s // 4 + 1}/{-(-len(I) // 4)}, {len(J)} paintings, {sec[-1]:.1f}s, {footprint():.1f} GB')
        if footprint() > 9: say('ABORT: footprint above 9 GB; finished batches are kept'); os._exit(3)
    say(f'painted: model {f} {part} {side}, {len(I)} letters, {time.time() - t0:.0f}s')
REP = {}
def integrity(I):
    """the judge asserts 1 and 2 on every crop; 3 = P(0, s) again with the same seed (in batches of other partners) on the first spots of each model"""
    for q in I:
        B, M = q['b']['x'], q['M']; q['X'] = deliver(B, M, q['ink_b'], q['zero_b']); assert np.array_equal(q['X'][:, ~M], B[:, ~M]), 'outside M'; T0_ = np.where(M, 0, q['b']['T']).astype(np.uint8); assert np.array_equal(T0_, q['b']['T']) and np.array_equal(deliver(B, M, q['zero_b'], q['zero_b']), B), 'strength 0'
    f = I[0]['f']
    if f not in REP:
        J = [(q, 'zero_b') for q in I[:NREP]]; v = sum((run(f, J[a:a + 8]) for a in range(0, len(J), 8)), []); d = [np.abs(x.astype(np.float32) - q['zero_b']) for x, (q, _) in zip(v, J)]; g = [np.abs(deliver(q['b']['x'], q['M'], x, q['zero_b']).astype(int) - q['b']['x']) for x, (q, _) in zip(v, J)]; REP[f] = f'model {f}: P(0, s) painted twice on {len(J)} spots, same seed, other batch partners: largest difference {max(x.max() for x in d):.4g} grey in float, {max(x.max() for x in g)} grey in the crop'
    say(f"asserts 1 and 2 hold on {len(I)} crops: outside M == base, strength 0 == base | {REP[f]}")
# ---------------------------------------------------------------- measuring
def FF(e, M): p = cg5.prep(e['x'], M, np.where(M, 0, e['T']).astype(np.uint8), e['pap']); return p[3] * p[2] + p[1]
def rel(x, e, M):
    """9 statistics inside M relative to the untouched papyrus around it, and those of that papyrus"""
    So = around(e['T'], M, e['pap']); z = np.zeros(1, np.float32)
    if So.sum() < 1500: return np.full(9, np.nan), np.full(9, np.nan)
    a, s = (np.array(check5.measure(x, m, M, z)[1][:9], float) for m in (M, So)); r = np.r_[(a[0] - s[0]), 0, a[2:5] - s[0], np.zeros(4)] / (s[1] + 1e-6); L = [1, 5, 6, 7, 8]; r[L] = np.log(a[L] + 1e-6) - np.log(s[L] + 1e-6); s[L] = np.log(s[L] + 1e-6); return r, s
SH = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20))
def measure(I, want=VS):
    """-> arrays of one model and part"""
    R = dict(st=np.array([q['st'] for q in I]), g=np.array([q['g'] for q in I]), same=np.array([q['b']['win'] == q['d']['win'] for q in I])); o = {k: [] for k in ('prof', 'sc', 'rg', 'rg2', 'near', 'rel', 'gr', 'shell', 'clip', 'dp')}; C = {v: [] for v in VS}; CM = []
    for q in I:
        M, K, B, D = q['M'], q['K'], q['b']['x'], q['d']['x']; Fd, Fb = FF(q['d'], M), FF(q['b'], M); pa, tp = det.controls(B, D, M); X = dict(real=D, base=B, paste=pa, ptaper=tp)
        if 'X' in q: X.update(X=q['X'], plain=put(B, M, np.clip(np.floor(q['ink_b']), 0, 255).astype(np.uint8)))
        e = {v: check5.measure(x, M, K, Fd if v == 'real' else Fb) for v, x in X.items()}; nan = (np.full(17, np.nan), [np.nan] * 17); o['prof'].append([e.get(v, nan)[0] for v in VS]); o['sc'].append([e.get(v, nan)[1] for v in VS])
        for v in VS: C[v].append(np.array(check5.crop96(X[v], M)[0]) if v in X else None)
        CM.append(check5.crop96(D, M)[1]); rr = {v: rel(x, q['d' if v == 'real' else 'b'], M) for v, x in X.items() if v in ('real', 'X', 'base')}; o['rel'].append([rr[v][0] if v in rr else np.full(9, np.nan) for v in ('real', 'X', 'base')]); o['gr'].append([rr['real'][1], rr['base'][1]]); Rg = M & ~cg5.dil(K, R_RING); R2 = M & ~cg5.dil((q['T'] > 0) | K, R_RING); o['near'].append(float((q['T'][Rg] > 0).mean()))
        if 'X' not in q: continue
        o['rg'].append([check5.measure(x, Rg, K, Fb)[1][:9] for x in (X['X'], B)]); o['rg2'].append([check5.measure(x, R2, K, Fb)[1][:9] for x in (X['X'], B)]); dl = q['ink_b'].astype(float) - q['zero_b']; y = B[:, M] + dl; o['clip'].append(float(((y < -.5) | (y > 255.5)).mean())); foot = (q['T'] > 0) | K; dist = ndi.distance_transform_edt(~foot)[M]; sp = B[:, M].astype(float).std(1).mean(); sh = []
        for m in (K[M], *((dist > a) & (dist <= b) for a, b in SH)): sh.append([np.nan] * 2 if m.sum() < 40 else [float(np.sqrt((dl[:, m] ** 2).mean()) / sp), float(np.abs(dl[:, m].mean(1)).mean() / sp)])
        o['shell'].append(sh); o['dp'].append(put(np.zeros((cg5.NL, *M.shape)), M, dl)[:, K].mean(1))
    R.update({k: np.array(v) for k, v in o.items()}); R.update({f'cnn_{v}': np.full((len(I), 2), np.nan) for v in ('X', 'paste', 'base')}); return R, (C, CM)
def cnns(R, C, CM):
    t = time.time()
    for v in ('X', 'paste', 'base'):
        if C[v][0] is not None and len(set(R['g'])) > 1: R[f'cnn_{v}'] = check5.disc(C[v], C['real'], CM, R['g'], DEV, 2 if SMOKE else 30)
    say(f'CNN, 3 pairs: {time.time() - t:.0f}s')
def plainfeats(a, b, g):
    """detector5.detect on values that are already on their final scale"""
    k = np.isfinite(a).all(1) & np.isfinite(b).all(1); f = det.feats; det.feats = lambda v: np.array(v, float)
    try: return det.detect(a[k], b[k], g[k], NB) if k.sum() > 3 else [None] * 3
    finally: det.feats = f
def others(st, g, seed):
    """real vs real: components shuffled and paired, same bin, equal numbers"""
    u = np.random.default_rng([51, seed]).permutation(np.unique(g)); a, b, h = [], [], []
    for j in range(len(u) // 2):
        for s in cg5.BINS: x, y = (np.flatnonzero((g == k) & (st == s)).tolist() for k in (u[2 * j], u[2 * j + 1])); n = min(len(x), len(y)); a += x[:n]; b += y[:n]; h += [f'p{j}'] * n
    return a, b, np.array(h)
fm = lambda v, d=3: 'n/a' if v is None or v[0] is None or not np.isfinite(v[0]) else f'{v[0]:.{d}f} [' + ('n/a' if v[1] is None else f'{v[1]:.{d}f},{v[2]:.{d}f}') + ']'
veto = rd.veto; ins, low, pt = rd.old.ins, rd.old.low, rd.old.pt; zero_in = lambda v: rd.has(v) and v[1] <= 0 <= v[2]; BR = [f'band{a}-{b}' for a, b in check5.BANDS] + ['ring_grad', 'ring_band.5-1', 'ring_band1-2', 'ring_in_band.5-1', 'ring_in_band1-2']
def bars(R, j):
    """every bar of one cell (letters j): (check, name, value, test, text, decides)"""
    p, s, g = R['prof'][j], R['sc'][j], R['g'][j]; b = lambda f, n=NB: check5.boot(g, f, n); lr = lambda x, y: b(lambda i: float(np.exp(np.mean(np.log(x[i] + 1e-6) - np.log(y[i] + 1e-6))))); c = lambda v: s[:, vi[v]]; o = []
    def cnn(v): L = R[f'cnn_{v}'][j]; k = np.isfinite(L).all(1); L, h = L[k], g[k]; return check5.boot(h, lambda i: check5.auc(L[i, 0], L[i, 1]), NB) if len(L) > 1 else [None] * 3
    o += [('A* control', f'{n} vs real', det.detect(c(v), c('real'), g, NB), low(det.BAR[v]), f'CI low > {det.BAR[v]}') for v, n in (('paste', 'pasted real ink'), ('ptaper', 'same, 4-px taper'))]
    if not REAL: o += [('A* detector', 'delta vs real', det.detect(c('X'), c('real'), g, NB), veto, 'veto'), ('A* CNN', 'delta vs real', cnn('X'), veto, 'veto')]
    o += [('report', 'CNN, pasted vs real', cnn('paste'), low(.55), 'CI low > .55'), ('report', 'untouched base vs real', det.detect(c('base'), c('real'), g, NB), None, ''), ('report', 'CNN, base vs real', cnn('base'), None, ''), ('report', 'ground only, around M', plainfeats(R['gr'][j][:, 1], R['gr'][j][:, 0], g), None, '')]
    if REAL: return o
    o += [('report', 'v5 plain paint vs real', det.detect(c('plain'), c('real'), g, NB), None, ''), ('report', 'delta, ground removed', plainfeats(R['rel'][j][:, 1], R['rel'][j][:, 0], g), None, ''), ('report', 'base, ground removed', plainfeats(R['rel'][j][:, 2], R['rel'][j][:, 0], g), None, '')]
    o += [('(b) texture', n, lr(c('X')[:, ix[n]], c('real')[:, ix[n]]), ins(.9, 1.1), 'CI in .9-1.1') for n in BR]; df = lambda n, f, t: ('(b) tails', n, b(lambda i: float((c('X')[i, ix[n]] - c('real')[i, ix[n]]).mean())), f, t); o += [df('q1', pt(3), '|point| <= 3'), df('q99', pt(3), '|point| <= 3'), df('q999', pt(5), '|point| <= 5'), df('empty_bins', zero_in, 'CI holds 0'), df('zero', zero_in, 'CI holds 0')]
    m = lambda v, i: p[i, vi[v]].mean(0); cr = check5.corr; o += [('(c) ink', 'amplitude', b(lambda i: float(m('X', i) @ m('real', i) / max(m('real', i) @ m('real', i), 1e-9))), ins(.7, 1.3), 'CI in .7-1.3'), ('(c) ink', 'profile corr', b(lambda i: cr(m('X', i), m('real', i))), low(0), 'CI low > 0'), ('(c) ink', 'corr above base', b(lambda i: cr(m('X', i), m('real', i)) - cr(m('base', i), m('real', i))), low(0), 'CI low > 0')]
    o += [('(d) ring', n, lr(R['rg'][j][:, 0, ix[n]], R['rg'][j][:, 1, ix[n]]), ins(.95, 1.05), 'CI in .95-1.05') for n in ['sd'] + BR[:4]] + [('(d) ring', n, lr(c('X')[:, ix[n]], c('base')[:, ix[n]]), ins(.95, 1.05), 'CI in .95-1.05') for n in BR[4:]]
    o += [('report', f'(d) no ink at all: {n}', lr(R['rg2'][j][:, 0, ix[n]], R['rg2'][j][:, 1, ix[n]]), None, '') for n in ['sd'] + BR[:4]]; return o
def state(v, f, t): return '' if f is None else 'met' if f(v) else 'MISS' if t == 'veto' and rd.has(v) else {'miss': 'MISS', 'open': 'open'}[rd.state(v, f, t)]
TAG = 'SMOKE, NOT A RESULT | ' if SMOKE else 'SCREEN | '
def write(name, P):
    t = '\n'.join(TAG + x for x in P) + '\n'; t = re.sub(r'(?<=[\s\[,.\-+])\d+|nan|n/a|met\b|MISS|open|PASS|FAIL|UNINFORMATIVE|inconclusive', '#', t) if SMOKE else t; p = f'{OUT}/{name}.txt'; open(p, 'w').write(t); print(t if not SMOKE or name.endswith('pooled') and 'inner' in name else '', flush=True); say('wrote', p, m5(p))
HEAD = lambda: [f"DIAG5.md {m5(H + '/DIAG5.md')} | delta5.py {m5(os.path.abspath(__file__))} | filed 46970b9f | halo {RH}, {STEPS} steps, w as filed (2.5 model 0, 1.5 model 1), ring r {R_RING}, device {DEV}", 'X = real CT + (painted with ink - painted at strength 0). Own-fold windows only; no held-out window was opened. A screen can stop v5.1; it is never a pass, and it chooses no setting.']
def own_strength(R, j):
    """the delta's own profile (no papyrus in it) along the mean real ink profile of the same cell; per letter and on average. First CI: that mean profile is held fixed, so papyrus noise is out; second: it is redrawn with the components"""
    d, r, g = R['dp'][j], R['prof'][j][:, 0], R['g'][j]; m = r.mean(0); s = d @ m / (m @ m); a = check5.boot(g, lambda i: float(s[i].mean()), NB); b = check5.boot(g, lambda i: float(d[i].mean(0) @ r[i].mean(0) / (r[i].mean(0) @ r[i].mean(0))), NB); q = np.percentile(s, [10, 50, 90]); n = r @ m / (m @ m); size = lambda v: float(np.sqrt((v ** 2).mean()))
    return f"{fm(a, 2)} {state(a, ins(.7, 1.3), 'CI in .7-1.3')} (profile redrawn {fm(b, 2)}) | letters: sd {s.std():.2f}, 10 / 50 / 90 % {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}, above 0 {100 * (s > 0).mean():.0f} %, inside .7-1.3 {100 * ((s >= .7) & (s <= 1.3)).mean():.0f} % | corr of mean profiles {check5.corr(d.mean(0), m):.2f} | real letters themselves: sd {n.std():.2f} | rms grey: mean delta {size(d.mean(0)):.1f}, mean real {size(m):.1f}"
def report(part, RS, note=''):
    """RS: model -> arrays"""
    W = {'train': 'TRAINING windows: they flatter the model', 'inner': 'inner windows: never trained on, but already used to choose w'}[part]; cat = {f'model {f}': r for f, r in RS.items()}
    if len(RS) == 2: cat['pooled'] = {k: np.concatenate([np.char.add(f'm{f}_', r[k]) if k == 'g' else r[k] for f, r in RS.items()]) for k in RS[0]}
    P = [f'Arm D1, delta painting, {W}{note}', *HEAD(), *[REP[f] for f in RS if f in REP]]; T, S_ = [], {}
    for n, R in cat.items():
        st = R['st']; J = {b: np.arange(len(st)) if b == 'all' else np.flatnonzero(st == b) for b in BINS}; E = {b: bars(R, j) for b, j in J.items() if len(j) > 3 and len(set(R['g'][j])) > 2}; T += ['', f'######## {n} | ' + ' | '.join(f"{b}: n {len(j)}, components {len(set(R['g'][j]))}" for b, j in J.items()) + f" | base spot: same window {int(R['same'].sum())}, same segment {int((~R['same']).sum())}, other scroll 0"]
        if not E: T.append('too few components'); continue
        T.append(f"{'':13s}{'':28s}{'bar':16s}" + ''.join(f'{b:29s}' for b in E)); k0 = next(iter(E.values()))
        for i, (ck, nm, _, f, t) in enumerate(k0):
            c = []
            for b, e in E.items(): v = e[i][2]; s = state(v, f, t); own = ck != 'report' and not (ck == '(c) ink' and b not in ('mid', 'strong')) and not (ck == 'A* detector' and n != 'pooled'); c.append(f'{fm(v)} {s if own or not s else "(" + s + ")"}'); (S_.setdefault((ck, n), []).append(s) if own else None)
            T.append(f'{ck:13s}{nm:28s}{t:16s}' + ''.join(f'{x:29s}' for x in c))
        rr = []
        for q in range(5):
            a, b, h = others(st, R['g'], q); rr += [det.detect(R['sc'][a, 0], R['sc'][b, 0], h, 10)[0]] if len(set(h)) > 2 else []
        T.append('report       real ink vs real ink of other letters, same bin, 5 splits: ' + (f'mean {np.mean(rr):.3f}, {min(rr):.3f} to {max(rr):.3f}' if rr else 'n/a'))
        if REAL: continue
        T += [f'report       strength of the DELTA ITSELF, {b:6s}: {own_strength(R, j)}' for b, j in J.items() if b in E]
        T += [f'report       {t}, {b:6s}: ' + ', '.join(f"{l} {k * R['sc'][j][:, vi[v], ix[s]].mean():.{n}f}" for v, l in (('X', 'delta crop'), ('base', 'untouched base'), ('real', 'real letter'), ('plain', 'v5 plain paint'))) for t, s, k, n in (('voxels at exactly 0, % of M', 'zero', 100, 4), ('darkest 1 % (q1), grey', 'q1', 1, 1)) for b, j in J.items() if b in E]
        z = R['shell']; T.append('report       delta by distance from the painted ink, rms | mean shift, as a share of the papyrus spread: ' + ' ; '.join(f'{l} {np.nanmean(z[:, i, 0]):.3f} | {np.nanmean(z[:, i, 1]):.3f}' for i, l in enumerate(['ink'] + [f'{a}-{b} px' for a, b in SH]))); T.append(f"report       voxels of M clipped: {100 * R['clip'].mean():.4f} % | letters with painted ink (own soft edge or a neighbour) inside the ring of (d): {int((R['near'] > 0).sum())} of {len(st)}, {100 * R['near'].mean():.2f} % of its area")
        d = sorted(((max(a, 1 - a), SC[i], a) for i in range(17) for a in [det.auc(R['sc'][:, 1, i], R['sc'][:, 0, i])]), reverse=True)[:6]; T.append('report       single statistics, delta vs real (above .5 = delta higher): ' + ', '.join(f'{b} {c:.2f}' for a, b, c in d))
    both = len(RS) == 2; P += ['', 'SUMMARY' + ('' if both else ': one model only. A* needs both models pooled, so it is open here')]; ge = lambda k: [s for (c, n), v in S_.items() if c == k for s in v]; ctl, vt = ge('A* control'), ge('A* detector') + ge('A* CNN')
    if REAL: P.append(f"A* controls (no painter involved): {ctl.count('met')} of {len(ctl)} bars met" + ('' if ctl.count('met') == len(ctl) else '. A* would be UNINFORMATIVE here, whatever the painter does'))
    else:
        a = 'FAIL: a veto fires' if 'MISS' in vt else 'UNINFORMATIVE: a control misses' if set(ctl) != {'met'} else 'open' if not both or 'open' in vt else 'bars met (screen, not a pass)'; P.append(f"A*: {a} | controls {ctl.count('met')} of {len(ctl)} met | vetoes that fire {vt.count('MISS')} of {len(vt)}"); P += [f"{k}: {v.count('met')} met, {v.count('MISS')} missed, {v.count('open')} can't tell (CI too wide), of {len(v)}" for k in ('(b) texture', '(b) tails', '(c) ink', '(d) ring') for v in [ge(k)]]; P.append("Check A is met by construction and says nothing. Ink strength is v5's own new-spot contrast; delta painting cannot repair it.")
    write(f"{'REAL' if REAL else 'REPORT'}_D1_{part}_{'pooled' if both else 'model' + str(next(iter(RS)))}", P + T); return cat
# ---------------------------------------------------------------- run
class Lazy(dict):
    def __missing__(self, k): self[k] = items(*k); return self[k]
ALL = Lazy(); PARTS = ('train', 'inner'); G = {p: {} for p in PARTS}
for f in (0, 1):
    for p in PARTS:
        I = ALL[f, p]
        if not REAL: paint(I, 'b'); integrity(I)
        if '1' in STG:
            G[p][f], CC = measure(I)
            if not REAL: report(p, {f: G[p][f]}, ' WITHOUT the CNN yet')                         # first look; the same file is rewritten once the CNN is done
            cnns(G[p][f], *CC); report(p, {f: G[p][f]})
if '1' in STG: [report(p, G[p]) for p in PARTS]; say('stage 1 done')
if '2' in STG:
    P = ['Arm D1, stage 2, report-only: the delta ALONE in place against the real ink there (the CT already holds that ink, so nothing is added), mid + strong', *HEAD(), 'share of real ink, the judge-1 formula: (painted - strength 0) projected on (real - strength 0); CI over components', '']
    for p in PARTS:
        Z = []
        for f in (0, 1): I = [q for q in ALL[f, p] if q['st'] != 'faint']; paint(I, 'd'); Z += I
        pr = {n: np.array([put(np.zeros((cg5.NL, *q['M'].shape), np.float32), q['M'], q[n])[:, q['K']].mean(1) for q in Z], float) for n in ('ink_d', 'zero_d', 'ink_b', 'zero_b')}; R = np.array([cg5.prof(q['d']['x'], q['K']) for q in Z]); fo, st, g = (np.array([q[k] for q in Z]) for k in ('f', 'st', 'g')); g = np.char.add(np.char.add(fo.astype(str), '_'), g)
        for n, k in (('model 0', fo == 0), ('model 1', fo == 1), ('pooled', fo >= 0)):
            for b, h in (('mid', st == 'mid'), ('strong', st == 'strong'), ('both', fo >= 0)):
                j = np.flatnonzero(k & h)
                if len(j) > 3: e = cg5.ink_effect(*[x[j] for x in (R, pr['ink_d'], pr['zero_d'], pr['zero_b'], pr['ink_b'])], g[j], 2 * NB); P.append(f"{p:6s} {n:8s} {b:7s} n {len(j):3d} components {len(set(g[j])):3d} | in place {fm(e['in place'], 2)} {state(e['in place'], ins(.7, 1.3), 'CI in .7-1.3')} | new spot {fm(e['new spot'], 2)} {state(e['new spot'], ins(.7, 1.3), 'CI in .7-1.3')}")
    write('REPORT_D1_in_place', P); say('stage 2 done')
if '3' in STG:
    P = ["Arm D1, stage 3: D (memorisation) on the painter's RAW in-place output, inner letters (mid + strong), against every training window of the model. Training letters are left out: their real patch is itself in the training set", *HEAD(), "bar: distance painted / real, CI low >= .95", '']; V = []
    for f in (0, 1):
        I = [q for q in ALL[f, 'inner'] if q['st'] != 'faint']; paint(I, 'd'); Tn = cg5.Pack(PACK, f, 'train'); r = np.random.default_rng(5); ctl = []
        if SMOKE: Tn.N = 2
        for c in r.choice(len(Tn.comps), 10, replace=False):
            d = Tn.pos(np.random.default_rng([13, int(c)]), comp=int(c), r=8, mode='own')
            if d is not None: q = check5.patch_at(d['x'], d['K']); ctl.append(q + r.standard_normal(q.shape).astype(np.float32) * .3 * q.std())
        t = time.time(); D = check5.nn_dist([check5.patch_at(put(q['d']['x'], q['M'], np.clip(np.floor(q['ink_d']), 0, 255).astype(np.uint8)), q['K']) for q in I] + [check5.patch_at(q['d']['x'], q['K']) for q in I] + ctl, Tn, DEV); say(f'D, model {f}: {Tn.N} windows, {time.time() - t:.0f}s'); n = len(I); V += [(f'm{f}_' + q['g'], D[i], D[n + i], f) for i, q in enumerate(I)]; P.append(f'model {f}: noisy training patches (must be much nearer) {np.median(D[2 * n:]):.3f}, real {np.median(D[n:2 * n]):.3f}')
    for n, k in (('model 0', (0,)), ('model 1', (1,)), ('pooled', (0, 1))): z = [v for v in V if v[3] in k]; a, b = (np.array([v[i] for v in z]) for i in (1, 2)); e = check5.boot(np.array([v[0] for v in z]), lambda i: float(np.median(a[i]) / np.median(b[i])), NB); P.append(f"{n:8s} n {len(z)} | {fm(e)} {state(e, lambda v: rd.has(v) and v[1] >= .95, 'CI low >= .95')}")
    write('REPORT_D1_D', P); say('stage 3 done')
say('DONE')
