"""cgen v5 diagnosis (DIAG5.md, written before the first run): where does the excess fine texture on painted blank papyrus come from? Exploratory, own-fold windows only, no held-out window, no ink reader.

The low-pass weight (1.7 -> 4.4) cannot be separated from the other training changes without retraining."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.pop('CGEN5_CFG', None)
import ctypes, hashlib, json, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2, torch; from scipy import ndimage as ndi; import cg5, cg4_v41, check5, detector5 as det; from read_v5 import ckpt
S = os.path.dirname(os.path.dirname(H)); PACK = f'{S}/data/cgen5/pack'; A = sys.argv[1:]; OUT = A[0]; SMOKE = '--smoke' in A; opt = lambda k, d: A[A.index(k) + 1] if k in A else d; DEV = opt('--device', 'cpu'); STAGES = opt('--stages', '1234'); T0 = time.time(); m5 = cg5.md5f; torch.set_num_threads(4); cv2.setNumThreads(1); os.makedirs(OUT, exist_ok=True)
N_IN, N_TR, N_SUB = (2, 2, 2) if SMOKE else (48, 32, 32); STEP = (lambda s: s // 16) if SMOKE else (lambda s: s); RS = (8, 12, 20); BANDS = check5.BANDS[:3]; DEPTH = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 25), (25, 99)]
assert m5('LABS/READERWORK/ds/LIST_b0c.json') == '1da6cdbcf57055debbbb2dcf4c488542'; RESV = {s for v in json.load(open('LABS/READERWORK/ds/LIST_b0c.json'))['reserved'].values() for s in v}
KIT = json.load(open(f'{S}/data/cgen5/kit/MANIFEST.json')); assert all(m5(f'{H}/{n}') == KIT[n] for n in ('cg5.py', 'check5.py', 'detector5.py', 'CFG5.json')) and m5(f'{H}/cg4_v41.py') == '13aa4659ad7d72e0c1246d9571ec6df0'; MF = json.load(open(f'{PACK}/MANIFEST_V5.json')); assert m5(f'{PACK}/MANIFEST_V5.json') == KIT['MANIFEST_V5.json']
WIN = lambda f, *p: {q['win'] for q in MF['windows'] if q['fold'] == f and q['part'] in p}; HELD = json.load(open(f'{S}/data/cgen5/LIST_3e3.json')); J1, J2 = (json.load(open(f'{S}/data/{n}'))['cgen'] for n in ('WINCLEAN_1215.json', 'WINCLEAN_REV_1215.json')); OLD = {g: set(json.load(open(f'{S}/data/cgen4/pack_v1/fold{g}.json'))['windows']) for g in (0, 1)}
def say(*a): print(f'{time.time() - T0:6.0f}s', *a, flush=True)
def footprint():
    b = (ctypes.c_uint64 * 64)(); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 2, ctypes.byref(b)); return b[9] / 2 ** 30
for M in (cg5, cg4_v41):                                                                  # the starting noise is always coloured on the CPU: same bytes on every device, and no complex numbers on the Mac GPU
    def wrap(x, L, f=M.color): return f(x.cpu(), L.cpu()).to(x.device)
    M.color = wrap
NET = {}
def net(kind, f):
    """kind: 'final', 'ema_005000', 'ema_010000' (v5, model f) or 'v41' (v4.1, model f). Checkpoints are read as plain data and must be the filed ones"""
    if (kind, f) not in NET:
        if kind == 'v41': p = f'{S}/data/cgen4/cloud_out_v1/cgen4/fold{f}/final.pt'; assert m5(p) == {0: 'a6e81c07fc0c3569e2361422b8d5f938', 1: 'dd0b32536d4bae4bd519c0a360cf9e0e'}[f]; M = cg4_v41
        else:
            o = f'{S}/data/pod_out/cgen5-f{f}/out'; n = f"fold{f}/{'final_w' if kind == 'final' else kind}.pt"; p = f'{o}/{n}'; assert m5(p) == json.load(open(f'{o}/RESULT_POD5.json'))['out_md5'][n]; M = cg5
        k = ckpt(p); c = k['cfg']; assert c['fold'] == f and (kind == 'v41' or set(c['wins']) == WIN(f, 'train')); n = M.build(tuple(c['ch'])); n.load_state_dict(k['ema']); n.prior = torch.from_numpy(np.asarray(k['prior']['L'])); n.w = float(k.get('w', 1.)); NET.clear(); NET[kind, f] = (M, n.eval().to(DEV))
    return NET[kind, f]
# ---------------------------------------------------------------- spots
_OK = set()
def whole(P, i):
    """reads a used window in one go (fast on a busy disk) and checks its voxel md5; the other windows are never read"""
    q = P.w[i]
    if q['win'] in _OK: return
    v = P.sv[i]; n = v.nbytes; o = np.load(f"{PACK}/sv_{q['store']}.npy", mmap_mode='r').offset + q['index'] * n
    with open(f"{PACK}/sv_{q['store']}.npy", 'rb') as h: h.seek(o); b = h.read(n)
    assert hashlib.md5(b).hexdigest() == q['md5_sv17'], q['win']; _OK.add(q['win'])
def spots(f, part, n):
    """letters and blank spots of one part of fold f; halo 20 px as drawn, the smaller ones from the same outline"""
    P = cg5.Pack(PACK, f, part); no = WIN(1 - f, 'train', 'inner'); assert not set(P.names) & no and set(P.names) <= WIN(f, part) and not set(P.segs) & RESV and not set(P.names) & set(cg5.CFG['inner_skip']); assert all(q['store'] in (str(f), f'i{f}') for q in P.w), 'a held-out store is open'
    seen = {(q[3], q[4]) for q in HELD[str(1 - f)]}                                         # letters of the other model's look
    for b in P.by: P.by[b] = np.array([c for c in P.by[b] if (P.names[int(P.comps[c, 0])], int(c)) not in seen], int)
    assert part == 'train' or not {q[k] for h in HELD.values() for q in h for k in (3, 8)} & set(P.names); o = []
    used = np.zeros(P.N, int)
    for c, d, _ in cg5.ink_items(P, n, seed=22):
        rb = np.random.default_rng([32, c]); hit = None                                    # cg5's own draw takes windows by blank area: for model 1 all 48 inner spots came from ONE window. Here the least used window that has room is taken
        for i in sorted(range(P.N), key=lambda i, t=rb.random(P.N): (used[i], t[i])):
            if P.pw[i] > 0 and (hit := P.blank_for(d['M'], rb, 1500, win=i)): break
        if hit is None: continue
        i, y, x = hit; used[i] += 1; s1 = (slice(y, y + cg5.S), slice(x, x + cg5.S)); b = dict(x=P.sv[i][(slice(None),) + s1], T=cg5.clean_t(P.t[i][s1]), pap=P.pap[i][s1], win=P.names[i], wi=i, Tsrc=np.where(d['M'], d['T'], 0).astype(np.uint8))
        sl = (slice(d['y0'], d['y0'] + cg5.S), slice(d['x0'], d['x0'] + cg5.S)); foot = (P.hal[d['wi']][sl] == int(P.comps[c, 1])) | d['K']; M = {r: cg5.dil(foot, r) for r in RS}; assert np.array_equal(M[20], d['M']) and not b['T'][M[20]].any(); r = np.random.default_rng([31, c]); q = P.blank_for(M[20], r, 4000, win=b['wi'])
        if q is None: continue
        whole(P, d['wi']); whole(P, b['wi']); i, y, x = q; s2 = (slice(y, y + cg5.S), slice(x, x + cg5.S)); oth = np.array(P.sv[i][(slice(None),) + s2]); w = b['win']; own = [g for g in (0, 1) if w in OLD[g]]; cl = [g for g in (0, 1) if w not in OLD[g] and w in J1[f'model{g}_win'] and max(J1[f'model{g}_win'][w], J2[f'model{g}'].get(w, 0)) < .01]
        o.append(dict(f=f, part=part, c=int(c), M=M, K=d['K'], d=dict(x=np.array(d['x']), T=d['T'], pap=d['pap'], win=d['win']), b=dict(x=np.array(b['x']), T=b['T'], Tsrc=b['Tsrc'], pap=b['pap'], win=w), oth=dict(x=oth, T=cg5.clean_t(P.t[i][s2]), pap=P.pap[i][s2]), gd=P.unit[d['wi']], gb=P.unit[b['wi']], st=d['st'], old_own=own[0] if own else None, old_clean=cl[0] if own and cl else None))
    say('spots, model', f, part, len(o), 'windows', len({q['b']['win'] for q in o}), 'components', len({q['gb'] for q in o})); return o
# ---------------------------------------------------------------- painting
def arm(name, I, kind, r, steps, job='blank', w=None):
    """paints job ('blank' = no ink on the blank spot; 'tp' = the letter there; 'gen0' = no ink at the letter's own spot) for the items I (all of one v5 model); kind 'v41:own' / 'v41:clean' picks the v4.1 model per spot. -> list of full crops"""
    f = I[0]['f']; p = f'{OUT}/arms/{name}_m{f}_{I[0]["part"]}.npz'; os.makedirs(f'{OUT}/arms', exist_ok=True); side = 'd' if job == 'gen0' else 'b'; key = hashlib.md5(json.dumps([name, kind, r, steps, job, w, [(q['c'], q[side]['win']) for q in I], DEV, m5(os.path.abspath(__file__))]).encode()).hexdigest()
    if os.path.exists(p) and str((z := np.load(p))['key']) == key: V = z['V']
    else:
        V = [None] * len(I); groups = {(kind, f): list(range(len(I)))} if not kind.startswith('v41') else {('v41', g): [i for i, q in enumerate(I) if q[f"old_{kind[4:]}"] == g] for g in (0, 1)}; t = time.time()
        for (kd, g), ix in groups.items():
            if not ix: continue
            M_, nt = net(kd, g); base = dict(blank=300000, tp=400000, gen0=200000)[job]
            for a in range(0, len(ix), 8):
                q = [I[i] for i in ix[a:a + 8]]; s = [k[side] for k in q]; Ms = [k['M'][r] for k in q]; T = [np.where(m, 0, e['T']).astype(np.uint8) if job == 'gen0' else np.maximum(e['T'], np.where(m, e['Tsrc'], 0)).astype(np.uint8) if job == 'tp' else e['T'] for e, m in zip(s, Ms)]
                v = M_.generate(nt, [e['x'] for e in s], Ms, T, [base + k['c'] for k in q], steps=STEP(steps), paps=[e['pap'] for e in s], device=DEV, **({} if kd == 'v41' else dict(w=w)))
                for i, x, e, m in zip(ix[a:a + 8], v, s, Ms): assert np.array_equal(x[:, ~m], e['x'][:, ~m]); V[i] = x[:, m]
                if footprint() > 16: say('ABORT: memory', footprint()); os._exit(3)
        n = [v.shape[1] for v in V]; V = np.concatenate(V, 1); np.savez(p[:-4] + '.tmp.npz', V=V, n=n, key=key); os.replace(p[:-4] + '.tmp.npz', p); say(f'painted {name}, model {f} {I[0]["part"]}: {len(I)} spots, {time.time() - t:.0f}s')
    o, a = [], 0
    for q in I: m = q['M'][r]; k = int(m.sum()); x = q[side]['x'].copy(); x[:, m] = V[:, a:a + k]; a += k; o.append(x)
    return o
# ---------------------------------------------------------------- numbers of one blank spot
SC = check5.SC; ix = {s: i for i, s in enumerate(SC)}; LG = det.LOG
def stats(x, q, r, src='b'): e = q[src]; M = q['M'][r]; return check5.measure(x, M, q['K'], check5.FF(e, M=M, T=np.where(M, 0, e['T']).astype(np.uint8)))[1]
def rings(x, M):
    """band power, per-layer spread and 1st percentile in shells of distance from the visible papyrus"""
    X = np.ascontiguousarray(np.moveaxis(x.astype(np.float32), 0, -1)); g = {s: cv2.GaussianBlur(X, (0, 0), s) for s in (.5, 1, 2, 4)}; D = ndi.distance_transform_edt(M); o = []
    for a, b in DEPTH:
        m = M & (D > a) & (D <= b); o.append([np.nan] * 5 if m.sum() < 40 else [*(float(((g[p] - g[s])[m] ** 2).mean()) for p, s in BANDS), float(X[m].std(0).mean()), float(np.percentile(X[m], 1))])
    return o
def boot(v, g, n=2000):
    """mean of v over spots with a 95 % CI over whole components"""
    v, g = np.asarray(v, float), np.asarray(g); k = np.isfinite(v); v, g = v[k], g[k]; u, i = np.unique(g, return_inverse=True)
    if len(v) < 2 or len(u) < 3: return [float(v.mean()) if len(v) else np.nan, np.nan, np.nan]
    s, c = np.bincount(i, v), np.bincount(i); r = np.random.default_rng(0).integers(len(u), size=(n, len(u))); b = s[r].sum(1) / c[r].sum(1); return [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
pc = lambda v: f'{100 * np.expm1(v[0]):+6.1f} % [{100 * np.expm1(v[1]):+6.1f}, {100 * np.expm1(v[2]):+6.1f}]'; nm = lambda v, d=3: f'{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]' if v[0] is not None else 'n/a'
DB = {}                                                                                      # name -> {model, part: dict(sc, e, rings, ...)}
def blank_arm(name, I, kind, r, steps, w=None):
    """paint, measure; kept as painted and untouched numbers per spot"""
    if not I: return
    X = arm(name, I, kind, r, steps, 'blank', w); A_ = np.array([stats(x, q, r) for x, q in zip(X, I)]); B_ = np.array([stats(q['b']['x'], q, r) for q in I]); R_ = np.array([[rings(x, q['M'][r]), rings(q['b']['x'], q['M'][r])] for x, q in zip(X, I)]); e8 = np.array([[check5.measure(y, q['M'][8], q['K'], np.zeros_like(y, np.float32))[1] for y in (x, q['b']['x'])] for x, q in zip(X, I)])
    DB.setdefault(name, {})[I[0]['f'], I[0]['part']] = dict(a=A_, b=B_, rings=R_, out8=e8, c=[q['c'] for q in I], g=[q['gb'] for q in I], r=r, src=[q['b']['win'] for q in I])
B3 = [ix[f'band{a}-{b}'] for a, b in BANDS]; ex = lambda a, b: np.log(a[..., B3] + 1e-6) - np.log(b[..., B3] + 1e-6)
def get(name, part, f=None):
    """-> excess per spot (log, mean of three bands), outer-8-px excess, keys, components"""
    D = [((g, p), v) for (g, p), v in sorted(DB.get(name, {}).items()) if p == part and f in (None, g)]
    if not D: return None
    return dict(e=np.concatenate([ex(v['a'], v['b']).mean(1) for _, v in D]), e8=np.concatenate([ex(v['out8'][:, 0], v['out8'][:, 1]).mean(1) for _, v in D]), key=[(k[0], c) for k, v in D for c in v['c']], g=np.array([q for _, v in D for q in v['g']]), a=np.concatenate([v['a'] for _, v in D]), b=np.concatenate([v['b'] for _, v in D]), rings=np.concatenate([v['rings'] for _, v in D]))
def paired(n1, n2, part, k='e', k2=None, f=None):
    a, b = get(n1, part, f), get(n2, part, f)
    if a is None or b is None: return None
    j = {q: i for i, q in enumerate(b['key'])}; i1 = [i for i, q in enumerate(a['key']) if q in j]; i2 = [j[a['key'][i]] for i in i1]; return boot(a[k][i1] - b[k2 or k][i2], a['g'][i1]), len(i1)
shown = lambda v: 'n/a' if v is None or not np.isfinite(v[1]) else 'HIGHER' if v[1] > 0 else 'LOWER' if v[2] < 0 else 'not shown'
def compare(P, n1, n2, what, k='e', parts=('inner', 'train')):
    o = {}
    for part in parts:
        v = paired(n1, n2, part, k)
        if v: o[part] = v[0]; P(f'  {what:62s}{part:6s} n {v[1]:3d}  {pc(v[0])}  {shown(v[0])}')
    return o
def table(P, names, parts=('inner', 'train')):
    P(f"  {'':26s}{'':7s}{'':8s}{'n':>3s} {'G':>3s}  {'E = excess, mean of 3 bands':32s}{'.5-1 px':28s}{'1-2 px':28s}{'2-4 px':28s}")
    for n in names:
        for part in parts:
            for f in (None, 0, 1):
                d = get(n, part, f)
                if d: z = ex(d['a'], d['b']); P(f"  {n:26s}{part:7s}{'pooled' if f is None else f'model {f}':8s}{len(d['e']):3d} {len(set(d['g'])):3d}  {pc(boot(d['e'], d['g'])):32s}" + ''.join(f"{pc(boot(z[:, i], d['g'])):28s}" for i in range(3)))
def more(P, names, part='inner'):
    P(f'  other statistics, {part} windows, pooled (ratio painted / untouched, or difference in grey)'); L = [s for s in SC if 'ring' in s or s in ('sd', 'band4-8')]; P(f"  {'':26s}" + ''.join(f'{s:18s}' for s in L + ['q1', 'q99', 'mean']))
    for n in names:
        d = get(n, part)
        if d: P(f'  {n:26s}' + ''.join(f"{np.exp(v[0]):.3f} [{np.exp(v[1]):.2f},{np.exp(v[2]):.2f}] " for s in L for v in [boot(np.log(d['a'][:, ix[s]] + 1e-6) - np.log(d['b'][:, ix[s]] + 1e-6), d['g'])]) + ''.join(f"{v[0]:+5.2f} [{v[1]:+5.1f},{v[2]:+5.1f}] " for s in ('q1', 'q99', 'mean') for v in [boot(d['a'][:, ix[s]] - d['b'][:, ix[s]], d['g'])]))
def depth(P, names, part='inner'):
    P(f'  excess by distance from the halo border, {part} windows, pooled: mean of 3 bands | spread ratio | darkest 1 %, grey'); P(f"  {'':26s}" + ''.join(f"{f'{a}-{b} px' if b < 99 else f'> {a} px':34s}" for a, b in DEPTH))
    for n in names:
        d = get(n, part)
        if d is None: continue
        o = ''
        for j in range(len(DEPTH)): r = d['rings'][:, :, j]; v = boot((np.log(r[:, 0, :3] + 1e-6) - np.log(r[:, 1, :3] + 1e-6)).mean(1), d['g']); o += f"{100 * np.expm1(v[0]):+5.1f}% [{100 * np.expm1(v[1]):+.0f},{100 * np.expm1(v[2]):+.0f}] {np.exp(np.nanmean(np.log(r[:, 0, 3] / r[:, 1, 3]))) if np.isfinite(r[:, 0, 3]).any() else np.nan:.2f} {np.nanmean(r[:, 0, 4] - r[:, 1, 4]) if np.isfinite(r[:, 0, 4]).any() else np.nan:+.1f}".ljust(34)
        P(f'  {n:26s}{o}')
def detector(P, I, names):
    """the frozen detector on these spots: painted, another untouched spot, paste; a spot is never scored by a model that saw its component"""
    P('  17-statistic detector against the untouched spot (AUC). Few spots: read it beside its own controls, not against the filed bars'); ctl = {}
    for part in ('inner', 'train'):
        for n in names:
            D = get(n, part)
            if D is None: continue
            r = next(iter(DB[n].values()))['r']; K = {(q['f'], q['c']): q for f in (0, 1) for q in I[f, part]}; Q = [K[k] for k in D['key']]
            if (part, r) not in ctl or n.startswith('v4.1'): o = np.array([stats(q['oth']['x'], q, r, 'oth') for q in Q]); p = np.array([stats(det.controls(q['b']['x'], q['oth']['x'], q['M'][r])[0], q, r) for q in Q]); v = [det.detect(z, D['b'], D['g']) for z in (o, p)]; ctl.setdefault((part, r), v)
            else: v = ctl[part, r] if len(Q) == len(I[0, part]) + len(I[1, part]) else [det.detect(z, D['b'], D['g']) for z in (np.array([stats(q['oth']['x'], q, r, 'oth') for q in Q]), np.array([stats(det.controls(q['b']['x'], q['oth']['x'], q['M'][r])[0], q, r) for q in Q]))]
            P(f"  {n:26s}{part:7s}n {len(Q):3d} G {len(set(D['g'])):3d}  painted {nm(det.detect(D['a'], D['b'], D['g'])):24s}real vs real {nm(v[0]):24s}paste {nm(v[1])}")
        d = get(names[0], part)
        if d is not None: s = sorted(((max(q, 1 - q), SC[i], q) for i in range(17) for q in [det.auc(det.feats(d['a'])[:, i], det.feats(d['b'])[:, i])]), reverse=True)[:6]; P(f'    single statistics that tell {names[0]} best ({part}; AUC, above .5 = painted higher): ' + ', '.join(f'{b} {c:.2f}' for a, b, c in s))
def write(st, P, T): p = f'{OUT}/REPORT_{st}.txt'; t = '\n'.join(T) + '\n'; open(p, 'w').write(t); print(t, flush=True); say(p, m5(p)); json.dump({n: {f'{k[0]}|{k[1]}': {a: (b.tolist() if hasattr(b, 'tolist') else b) for a, b in v.items()} for k, v in d.items()} for n, d in DB.items()}, open(f'{OUT}/NUMBERS.json', 'w'))
def head(st, txt): T = []; P = lambda *a: T.append(('SMOKE, NOT A RESULT | ' if SMOKE else '') + ' '.join(map(str, a))); P(f'diag5 stage {st}: {txt}'); P(f'DIAG5.md {m5(H + "/DIAG5.md")} | diag5.py {m5(os.path.abspath(__file__))} | device {DEV} | exploratory, own-fold windows only, no held-out window. CI = whole surface components. Excess = painted / untouched power minus 1.'); return P, T
# ---------------------------------------------------------------- stages
I = {(f, p): spots(f, p, n) for f in (0, 1) for p, n in (('inner', N_IN), ('train', N_TR))}; sub = {f: I[f, 'inner'][:N_SUB] for f in (0, 1)}; has = lambda q, k: q[f'old_{k}'] is not None
if '--count' in A:
    for p in ('inner', 'train'): print(p, 'spots', [len(I[f, p]) for f in (0, 1)], {k: (sum(has(q, k) for f in (0, 1) for q in I[f, p]), 'windows', len({q['b']['win'] for f in (0, 1) for q in I[f, p] if has(q, k)})) for k in ('own', 'clean')}, {b: sum(q['st'] == b for f in (0, 1) for q in I[f, p]) for b in cg5.BINS})
    sys.exit(0)
for f in (0, 1):                                                                             # the base arms: every stage compares with them
    for p in ('inner', 'train'):
        for r in RS: blank_arm(f'v5 halo {r}', I[f, p], 'final', r, 16)
if '1' in STAGES:
    for f in (0, 1):
        for p in ('inner', 'train'):
            for k in ('own', 'clean'): blank_arm(f'v4.1 halo 8 ({k})', [q for q in I[f, p] if has(q, k)], f'v41:{k}', 8, 16)
    P, T = head(1, 'halo at use time on blank papyrus, 16 steps'); V = [f'v5 halo {r}' for r in RS]; O = ['v4.1 halo 8 (own)', 'v4.1 halo 8 (clean)']
    for k, t in (('own', 'the v4.1 model that trained on the window'), ('clean', 'the v4.1 model for which the window is clean')): P(f'v4.1 {k} = {t}: ' + ', '.join(f'{p} {sum(has(q, k) for f in (0, 1) for q in I[f, p])} spots in {len({q["b"]["win"] for f in (0, 1) for q in I[f, p] if has(q, k)})} windows' for p in ('inner', 'train')) + f' (of {len(I[0, "inner"]) + len(I[1, "inner"])} and {len(I[0, "train"]) + len(I[1, "train"])} spots)')
    P(); P('== Excess fine texture'); table(P, V + O); P(); P('== Paired comparisons')
    a = compare(P, 'v5 halo 20', 'v5 halo 8', 'halo 20 against halo 8, each in its own area'); compare(P, 'v5 halo 20', 'v5 halo 12', 'halo 20 against halo 12'); compare(P, 'v5 halo 12', 'v5 halo 8', 'halo 12 against halo 8'); compare(P, 'v5 halo 20', 'v5 halo 8', 'the SAME outer voxels (8-px area), painted in halo 20 against 8', 'e8'); b = {k: compare(P, 'v5 halo 8', f'v4.1 halo 8 ({k})', f'v5 at 8 against v4.1 at 8 ({k})') for k in ('own', 'clean')}
    for n in V: i, t = get(n, 'inner'), get(n, 'train'); d = [boot(i['e'], i['g']), boot(t['e'], t['g'])]; w = [(q[2] - q[1]) / 3.92 for q in d]; s = 1.96 * np.hypot(*w); x = d[0][0] - d[1][0]; P(f'  {n}: inner against training windows (unpaired)'.ljust(80) + f'{pc([x, x - s, x + s])}  {shown([x, x - s, x + s])}')
    P(); depth(P, V + O); P(); depth(P, V, 'train'); P(); more(P, V + O); P(); detector(P, I, ['v5 halo 20', 'v5 halo 12', 'v5 halo 8'] + O)
    e8, e20 = (boot(get(f'v5 halo {r}', 'inner')['e'], get(f'v5 halo {r}', 'inner')['g']) for r in (8, 20)); lo, hi = np.log(.95), np.log(1.05); kind = 'clean' if (get(O[1], 'inner') or dict(e=[]))['e'].__len__() >= 10 else 'own'; o8 = get(f'v4.1 halo 8 ({kind})', 'inner'); hH = 'inner' in a and a['inner'][1] > 0 and e8[1] <= hi and e8[2] >= lo; hT = e8[1] > 0 and 'inner' in b[kind] and b[kind]['inner'][1] > 0
    P(); P('== Reading by DIAG5.md (inner windows, pooled)'); P(f"H, halo at use time: {'YES' if hH else 'not shown'} | E(20) {pc(e20)}, E(8) {pc(e8)}"); P(f"T, training: {'YES' if hT else 'not shown'} | v4.1 partner used: {kind}" + (f', its own excess {pc(boot(o8["e"], o8["g"]))}' if o8 else '')); P('T cannot be split into halo mix, low-pass weight (1.7 -> 4.4), warped samples, new windows and longer training without retraining.'); write(1, P, T)
if '2' in STAGES:
    for s in (32, 64):
        for f in (0, 1): blank_arm(f'v5 halo 20, {s} steps', sub[f], 'final', 20, s)
    P, T = head(2, 'sampler steps at halo 20, inner windows'); V = ['v5 halo 20'] + [f'v5 halo 20, {s} steps' for s in (32, 64)]; table(P, V, ('inner',)); P('  (the 16-step row holds more spots; the comparisons below use the same spots)'); a = compare(P, V[1], V[0], '32 steps against 16', parts=('inner',)); compare(P, V[2], V[1], '64 steps against 32', parts=('inner',)); compare(P, V[2], V[0], '64 steps against 16', parts=('inner',)); more(P, V); depth(P, V)
    e = get(V[0], 'inner'); k = set(get(V[1], 'inner')['key']); e16 = float(np.mean([v for v, q in zip(e['e'], e['key']) if q in k])); v = a['inner']; P(f"S, sampling error: {'YES' if v[2] < 0 and -v[0] >= .5 * e16 and e16 > 0 else 'not shown'} | excess at 16 steps on these spots {100 * np.expm1(e16):+.1f} %, change with 32 steps {pc(v)}"); write(2, P, T)
if '3' in STAGES:
    wv = {f: float(json.load(open(f'{S}/data/pod_out/cgen5-f{f}/out/fold{f}/final_w.json'))['w']) for f in (0, 1)}; Q = {}
    for f in (0, 1):
        J = I[f, 'inner']; pr = lambda X, J=J: np.array([cg5.prof(x, q['K']) for x, q in zip(X, J)]); Q[f] = dict(real=pr([q['d']['x'] for q in J]), gen0=pr(arm('ink gen0 halo 20', J, 'final', 20, 16, 'gen0', 1.)), g=np.array([q['gd'] for q in J]), st=np.array([q['st'] for q in J]), **{f'b{r}': pr(arm(f'v5 halo {r}', J, 'final', r, 16, 'blank')) for r in RS}, **{f't{r}': pr(arm(f'ink new spot halo {r}', J, 'final', r, 16, 'tp', wv[f])) for r in RS})
    P, T = head(3, 'ink strength at a NEW spot, inner windows only'); P(f'w = {wv} was chosen at halo 20. At 8 and 12 it is the same w, not a re-chosen one. Strength = painted minus no-ink at the same spot, as a share of real minus no-ink (reference: halo 20 for every row). CIs over surface components.'); P(f"  {'':18s}{'n':>3s} {'G':>3s}  " + ''.join(f'{f"halo {r}":26s}' for r in RS) + 'halo 8 minus 20             halo 12 minus 20')
    for m, fs in (('pooled', (0, 1)), ('model 0', (0,)), ('model 1', (1,))):
        Z = {k: np.concatenate([Q[f][k] for f in fs]) for k in Q[0]}
        for b in ('mid + strong', 'mid', 'strong'):
            j = np.flatnonzero(np.isin(Z['st'], b.split(' + '))); g = Z['g'][j]; u = np.unique(g)
            if len(j) < 2: continue
            def eff(i): r = (Z['real'][i] - Z['gen0'][i]).mean(0); e = [(Z[f't{q}'][i] - Z[f'b{q}'][i]).mean(0) @ r / (r @ r) for q in RS]; return e + [e[0] - e[2], e[1] - e[2]]
            by = [j[g == q] for q in u]; rg = np.random.default_rng(3); bt = np.percentile([eff(np.concatenate([by[k] for k in rg.integers(len(u), size=len(u))])) for _ in range(2000)], [2.5, 97.5], 0) if len(u) > 2 else np.full((2, 5), np.nan); v = [[a, *c] for a, c in zip(eff(j), bt.T)]; P(f'  {m:8s}{b:13s}{"":0s}{len(j):3d} {len(u):3d}  ' + ''.join(f'{nm(q, 2):26s}' for q in v[:3]) + ''.join(f'{nm(q, 2) + " " + shown(q):36s}' for q in v[3:]))
    P('A difference is named only if its CI excludes zero. Wide CIs mean: not measurable here.'); write(3, P, T)
if '4' in STAGES:
    for k in ('ema_005000', 'ema_010000'):
        for f in (0, 1):
            for r in (20, 8): blank_arm(f'v5 {int(k[4:])} halo {r}', sub[f], k, r, 16)
    P, T = head(4, 'weights at 5,000 / 10,000 / 15,000 steps, inner windows'); V = [f'v5 {k} halo {r}' if k else f'v5 halo {r}' for r in (20, 8) for k in (5000, 10000, None)]; table(P, V, ('inner',)); P("  ('v5 halo r' = final weights, 15,000 steps, more spots; the comparisons use the same spots)")
    for r in (20, 8): compare(P, f'v5 10000 halo {r}', f'v5 5000 halo {r}', f'halo {r}: 10,000 against 5,000', parts=('inner',)); compare(P, f'v5 halo {r}', f'v5 10000 halo {r}', f'halo {r}: 15,000 against 10,000', parts=('inner',)); compare(P, f'v5 halo {r}', f'v5 5000 halo {r}', f'halo {r}: 15,000 against 5,000', parts=('inner',))
    more(P, V); write(4, P, T)
say('DONE')
