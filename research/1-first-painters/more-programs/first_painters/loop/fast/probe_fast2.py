"""
Idea: the three finished PUB readers (T3__MB__0B__s511-513; no Paris4 ink) stay frozen. Their inner features (168 numbers a pixel) are read out by one linear layer, solved directly (weighted ridge) on an arm's own first 200 training
batches, made by the painter lab's trainers' build functions, imported unchanged. Solved, not trained: no run-to-run training noise. CPU only.
LETTERS: only faint letters at EVEN places (md5(place + 'V4FIT') even), P4A's 807 / 79 and P4B's; the odd ones are dropped before any window is opened by a reader.
  letters HALF                    the letter list after the filter; prints counts and every place used -> out/LETTERS_<HALF>.json (no reader, no score)
  feats HALF                      the three PUB readers over the even places' windows: smoothed features at letter px, NEAR px and 10 000 bare px a window -> big/F_<HALF>_<BB>_<window>.npz (no score)
  stream STREAM SEED [N]          an arm's batches 0..N-1 (N = 200) through the three PUB readers -> big/M_<ARM>_<SEED>.npz (sums only; no letter, no score); checks each batch's md5 against the arm's own training log
  score GO OUT                    CALIBRATION (once; needs the judge's line in the GO file) | selftest
STREAM = a key of STREAMS, or NEW=<name>:<painter dir>:<side-A dials json> (a painter to rank, dose 4, trained-on half P4B)."""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
os.environ.setdefault('PROXY_GB', '12'); os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
import sys, json, time, hashlib, argparse, importlib.util, resource
import numpy as np
F = 'LABS/first_painters/'; NX = f'{F}/code/proxy4/next'; P4D = f'{F}/data/teach/paris4'; LB = 'LABS/'; ME = f'{LB}/fasteval'; BIG0 = f'{ME}/big'; BIG, OUT = os.environ.get('OUT_BIG', BIG0), f'{ME}/out'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cores import Pool
sys.path.insert(0, NX); md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); md5b = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest(); stop = lambda m: sys.exit(f'REFUSED: {m}')
even = lambda place: int(hashlib.md5((place + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0          # the painter lab read_p4paint 568a911f's own rule
PINS = {'read_p4.py': 'f5c82d99b2879caa9fabc1cc32747735', 'read_p4m.py': '38aa64c644d3e4cf8a44914209ef0f77', 'read_mix.py': 'cd485b4b9b53474a4087fa1fd618e2bb', 'train3p4r2.py': '6dacd7bbde82519cd08b5fc5d94c5de9', 'dv_run_v8.py': 'dc16fbba1daeb07623f7eef12589d2c7',
        'train3p4fu5.py': '9dbebef4c599ca06dced312d985f8861', 'train3p4bsl.py': '5f580f3fde7650cdf8aa84d7a45eb716', 'train3c6.py': '2b10a50834c9365a51bc0eb4ed271364'}
PUB = {511: ('mix-0b-a', '01eca415b9bcdbea412531d51db54abc'), 512: ('mix-0b-a', 'c592574b232acb17c102db3bac6fd9d8'), 513: ('mix-0b-b', '6bae984514f0b2b1f0076ec6a6e814f4')}
BBS = (511, 512, 513); NC = 168; N, NBL = 200, 4; LAM = 1e-2; NBARE, CAP = 10000, 600;
HALVES = {'P4A': 807, 'P4B': 912}
R0 = list(range(16)); pr = lambda o, n: list(range(o, o + 2 * n))
# stream -> (half it is SCORED on, {arm: (crop slots of the stream's batch, training log)}); the arms of one stream share every crop, as their trainers do
LOG = lambda j, t: f'{F}/data/pod_out/{j}-SEED/out/T3__{t}__0B__sSEED.steplog.json'
STREAMS = {
    'DVA8': ('P4A', {'PUB': (R0, None), 'DVA1': (R0[:12] + pr(21, 2), LOG('r3-dva1', 'DVA1')), 'DVA4': (R0 + pr(21, 8), LOG('r3-dva4', 'DVA4')), 'DVA8': (list(range(53)), LOG('r3-dva8', 'DVA8'))}),
    'DVA4': ('P4A', {'DVA4': (list(range(32)), LOG('r3-dva4', 'DVA4'))}),          # today's painter alone, for the same-arm-twice run
    'U4R0': ('P4A', {'U1R0': (R0[:12] + pr(16, 2), LOG('r2-u1r0', 'R2U1R0')), 'U4R0': (list(range(32)), LOG('r2-u4r0', 'R2U4R0'))}),
    'T4R0': ('P4A', {'T1R0': (R0[:12] + pr(16, 2), LOG('r2-t1r0', 'R2T1R0')), 'T2R0': (R0[:14] + pr(16, 4), LOG('r2-t2r0', 'R2T2R0')), 'T4R0': (list(range(32)), LOG('r2-t4r0', 'R2T4R0'))}),
    'A40': ('P4A', {'A40': (R0, LOG('r2-a40', 'R2A40'))}), **{x: ('P4A', {x: (list(range(22)), LOG('r2-' + x.lower(), 'R2' + x))}) for x in ('T2R10', 'T2R40', 'T2Rall')},
    'T1R0': ('P4A', {'T1R0': (R0, LOG('r2-t1r0', 'R2T1R0'))}), 'Tp1R0': ('P4A', {'Tp1R0': (R0, LOG('r2-tp1r0', 'R2Tp1R0'))}),
    'C6': ('P4A', {'C6': (R0, LOG('r3-c6', 'C6'))}), 'C6T': ('P4A', {'C6T': (R0, LOG('r3-c6t', 'C6T'))}), 'AR': ('P4A', {'AR': (R0, LOG('r2-ar', 'R2AR'))}),
    'FU5': ('P4B', {'PUBFM0': (R0[:12] + pr(16, 2), f'{P4D}/r3/fu5/L1_SEED/T3__FU5L1__0B__sSEED.steplog.json'), 'FU5': (list(range(32)), LOG('r3-fu5', 'FU5'))}),
    'BSL4': ('P4B', {'BSL4': (list(range(32)), LOG('r3-bsl4', 'BSL4'))}), 'DVB4': ('P4B', {'DVB4': (list(range(32)), LOG('r3-dvb4', 'DVB4'))}), 'PUBR': ('P4B', {'PUBR': (R0, None)}), 'PUBQ': ('P4B', {'PUBQ': (R0, None)}),
    'TUNED_B': ('P4B', {'PUBFC': (R0[:12] + pr(16, 2), None), 'C2': (R0[:14] + pr(16, 4), LOG('p4-c2', 'C2')), 'CMOST': ([0, 1, 8, 9, 10, 11] + pr(16, 5), LOG('p4-cmost', 'CMOST'))})}
def pins(): [md5f(f'{NX}/{f}') == m or stop(f'{f} is not {m[:8]}') for f, m in PINS.items()]
def pin(f): open(f'{BIG}/PINS.txt', 'a').write(f'{md5f(f)}  {os.path.basename(f)}\n')          # md5 written the moment a file is; score() checks every file it reads
def pinned(f, c={}):
    c or c.update({l.split()[1]: l.split()[0] for l in open(f'{BIG}/PINS.txt')}); c.get(os.path.basename(f)) == md5f(f) or stop(f'{os.path.basename(f)} is not as pinned'); return f
def imp(name):
    a = sys.argv; sys.argv = a[:1]
    try: return importlib.import_module(name)
    finally: sys.argv = a
def frozen():
    R2 = imp('train3p4r2'); cg5, px, a2, run = R2.A.frozen(); R2.stem3.add(px, a2); import torch, cv2; torch.set_num_threads(1); R2.stem3.full_precision(); cv2.setNumThreads(1); torch.use_deterministic_algorithms(True); return R2, px, a2, torch
def reader(bb, px, a2, torch):
    j, m = PUB[bb]; f = f'{F}/data/pod_out/{j}/out/T3__MB__0B__s{bb}.pt'; md5f(f) == m or stop(f'PUB s{bb} is not {m[:8]}'); n = px.build_net(a2.NETS['HS']); n.load_state_dict(torch.load(f, map_location='cpu')); return n.eval()
def hyper(net, x, torch):
    """(B, 17, H, W) -> (B, 168, H, W): first encoder block 24, decoder blocks 72 / 48 / 24, each at full size; the reader's own output = its last layer on the last 24"""
    import torch.nn.functional as Fn
    b = net.body; h = []; x = net.stem(x[:, None])
    for i, e in enumerate(b.e): x = e(x if i == 0 else Fn.max_pool2d(x, 2)); h.append(x)
    o = [h[0]]; h.pop()
    for i, d in enumerate(b.d): x = d(torch.cat([Fn.interpolate(x, scale_factor=2.0, mode='nearest'), h.pop()], 1)); s = 2 ** (len(b.d) - 1 - i); o.append(Fn.interpolate(x, scale_factor=float(s), mode='nearest') if s > 1 else x)
    return torch.cat(o, 1)
# ------------------------------------------------------------------ letters
def letters(half):
    """the painter lab's own letter list of the half, then the filter: EVEN places only"""
    pins(); RM = imp('read_p4m'); P, L, C = RM.letters_p4m() if half == 'P4A' else RM.P.letters_p4(); K = [e for e in L if even(e['place'])]; HALVES[half] == len(K) or stop(f'{half}: {len(K)} even letters, not {HALVES[half]}')
    all(even(e['place']) for e in K) or stop('an odd place'); ws = {e['w'] for e in K}; inside = sum(e['w'] in ws for e in L if not even(e['place'])); inside and stop(f'{inside} odd letters lie in windows of even letters')
    return P, K, dict(odd_letters_in_these_windows=inside, all_letters=len(L), even_letters=len(K), odd_dropped=len(L) - len(K), even_places=len({e['place'] for e in K}), windows=len({e['w'] for e in K}))
def cmd_letters(half):
    P, K, C = letters(half); by = {}
    for e in K: by.setdefault(e['place'], [0, set()]); by[e['place']][0] += 1; by[e['place']][1].add(e['n'])
    odd = [p for p in by if not even(p)]; odd and stop('odd places in the list'); os.makedirs(OUT, exist_ok=True); f = f'{OUT}/LETTERS_{half}.json'; json.dump(dict(half=half, counts=C, places={p: dict(letters=n, windows=sorted(w)) for p, (n, w) in sorted(by.items())}, code=md5f(os.path.abspath(__file__))), open(f, 'w'), indent=1)
    print(half, C); print('PLACES USED (place: letters):', ', '.join(f'{p}: {n}' for p, (n, _) in sorted(by.items()))); print(f, md5f(f))
def cmd_feats(half):
    fz = frozen(); PKC = letters(half); [feats(half, bb, *fz, *PKC) for bb in BBS]
def feats(half, bb, R2, px, a2, torch, P, K, C):
    net = reader(bb, px, a2, torch); import cv2; os.makedirs(BIG, exist_ok=True); byw = {}; [byw.setdefault(e['w'], []).append((i, e)) for i, e in enumerate(K)]; t0 = time.time()
    for c, (w, E) in enumerate(sorted(byw.items())):
        f = f'{BIG}/F_{half}_{bb}_{P.names[w]}.npz'
        if os.path.exists(f): continue
        all(even(e['place']) for _, e in E) or stop('odd place'); v, pap = P.sv[w], P.pap[w]; st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: v), P=staticmethod(lambda x: pap))), [P.names[w]], {})[0]; r = np.random.default_rng([8128, w]); H = px.HW
        M = np.empty((NC, H, H), np.float32); cc = ((0, 0, 512), (448, 512, 1024)); x = np.asarray(v)          # px.infer's own four tiles
        with torch.no_grad():
            for y0, ya, yb in cc:
                for x0, xa, xb in cc: M[:, ya:yb, xa:xb] = hyper(net, torch.from_numpy(((x[:, y0:y0 + 576, x0:x0 + 576].astype(np.float32) - st[0]) / st[1])[None]), torch)[0].numpy()[:, ya - y0:yb - y0, xa - x0:xb - x0]
        for i in range(NC): M[i] = cv2.GaussianBlur(M[i], (0, 0), 1.5)                                         # px.smooth's blur, on the features
        ii, tag = [], []; b = np.flatnonzero(px.allow_of(P.t[w], P.pap[w])); b = b if len(b) <= NBARE else r.choice(b, NBARE, replace=False); ii.append(b); tag.append(np.full((len(b), 2), -1))
        for i, e in E:
            q = np.argwhere(e['k'])
            for z, p in enumerate([e['own']] + list(e['near'])): s = q if len(q) <= CAP else q[r.choice(len(q), CAP, replace=False)]; ii.append((s[:, 0] + p[0]) * H + s[:, 1] + p[1]); tag.append(np.tile([i, z], (len(s), 1)))
        ii = np.concatenate(ii); np.savez(f + '.tmp.npz', X=M.reshape(NC, -1)[:, ii].T.astype(np.float16), tag=np.concatenate(tag).astype(np.int32)); os.replace(f + '.tmp.npz', f); pin(f); print(half, bb, f'{c + 1} / {len(byw)}', P.names[w], len(E), 'letters', len(ii), 'px', f'{time.time() - t0:.0f} s', flush=True)
    print('FEATS DONE', half, bb, C, f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB')
# ------------------------------------------------------------------ batches
def build(stream, seed, px, a2, R2):
    side = 'P4A' if stream.startswith('NEW=') else STREAMS[stream][0]; LBM = f'{LB}/p4mirror'
    a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='', todo='', items=f'{P4D}/items', r10=None, steps=19200, device='cpu', helpers=0, dry=False,
                           kit=f'{P4D}/kits/kit_{side}', hosts=f'{LBM}/big/HOSTS_P4M.npz' if side == 'P4A' else f'{P4D}/g2/HOSTS_P4v3.npz', cfile=f'{LBM}/out/C_PUBF_M.json' if side == 'P4A' else f'{P4D}/podkit_g2b/g2/C_PUBF.json')
    sp = json.load(open(a.split)); R2.F0.m0_check(); R2.CELL = side; g = (a, px, a2, '0B', seed, sp)
    if stream.startswith('NEW='):
        _, d, dl = stream[4:].split(':'); z, Fe, info = R2.build(*g, 'U4R0'); Fe == 1.36 or stop('F'); q = importlib.util.spec_from_file_location('dv_new', f'{d}/dv.py'); m = importlib.util.module_from_spec(q); q.loader.exec_module(m); D = json.load(open(dl)); D['side'] == 'A' or stop('dials side'); m.install(z.paint, z.paint.ink_, px, R2.X15, dict(m.OFF, **D['dials'])); return z
    if stream in ('DVA8', 'DVA4', 'DVB4'): V = imp('dv_run_v8'); D, _ = V.load_dials(f'{NX}/DIALS_{"A" if side == "P4A" else "B"}_c2off.json', False, 'A' if side == 'P4A' else 'B'); return V.build(*g, stream, D)[0]
    if stream in ('C6', 'C6T'): return imp('train3c6').build(*g, dict(C6=.505, C6T=.299)[stream], 'strict')[0]
    if stream == 'BSL4': B = imp('train3p4bsl'); return B.build(*g, 'BSL4')[0]
    if stream == 'PUBQ':                                                                                       # train3p4 f77560fd's own rule: every 4th source window
        D, TU, W, src, _ = R2.T3.world(a, px, a2, '0B', seed, sp, False); p0 = R2.T3.pool('RP', a2, px, D, TU, W, '0B', seed, src, None); DP, TUP, WP, srcP = R2.mbuild.world(R2.A, a2, R2.P4.S, a.kit, a.items, px, seed, side)
        return R2.mbuild.union_full(a2, px, p0, DP, TUP, WP, sorted(srcP)[::4], seed, R2.M.ts('0B', seed))[0]
    return R2.build(*g, {'FU5': 'U4R0', 'PUBR': 'AR', 'TUNED_B': 'T4R0'}.get(stream, stream))[0]
class Mine(Pool):
    def limit(s): return max(1, super().limit() - HELP)
HELP = int(os.environ.get('HELP', '4'))
def cmd_stream(stream, seed, n=N):
    seed = int(seed); n = int(n); R2, px, a2, torch = frozen(); pins(); new = stream.startswith('NEW='); nm = stream[4:].split(':')[0] if new else stream; arms = {nm: (R0 + pr(16, 8), None)} if new else STREAMS[stream][1]; os.makedirs(BIG, exist_ok=True)
    todo = [x for x in arms if not os.path.exists(f'{BIG}/M_{x}_{seed}.npz')]
    if not todo: print('done already'); return
    logs = {x: json.load(open(q.replace('SEED', str(seed))))['batches'] if q and os.path.exists(q.replace('SEED', str(seed))) else None for x, (_, q) in arms.items()}; nets = [reader(b, px, a2, torch) for b in BBS]; t0 = time.time(); z = build(stream, seed, px, a2, R2); z = imp('cutter').Ahead(z, HELP, n); print(stream, seed, 'built', f'{time.time() - t0:.0f} s', flush=True)
    D = NC + 1; A = {x: np.zeros((3, NBL, D, D)) for x in arms}; B = {x: np.zeros((3, NBL, D)) for x in arms}; same = {x: [0, 0, 0] for x in arms}; rng = np.random.default_rng([R2.M.ts('0B', seed), 4242]); used = sorted({i for s, _ in arms.values() for i in s})
    cf = f'{BIG0}/BASE_{seed}.npy'; ck = f'{BIG0}/BASE_{seed}.json'; key = json.load(open(ck)) if os.path.exists(ck) else {}; len(key) == 3200 or stop('the crop cache is not complete'); base = np.lib.format.open_memmap(cf, 'r'); tp = tn = 0
    def one(a):
        """one crop through one reader, one thread: its ink and blank sums"""
        x, y, bi = a
        with torch.no_grad(): H = hyper(nets[bi], torch.from_numpy(x[None]), torch)[0].reshape(NC, -1).numpy()
        y = y.reshape(-1); o = np.zeros((2, D, D))
        for cl in (0, 1): q = np.flatnonzero(y == cl); u = np.ones((len(q), D), np.float64); u[:, :NC] = H[:, q].T; o[cl] = u.T @ u
        return o
    def make(k):
        t = time.time(); X, Y = z.batch(rng); T[0] += time.time() - t; X = np.ascontiguousarray(X); Y = np.ascontiguousarray(Y)
        for x, (s, _) in arms.items():
            if logs[x] and k < len(logs[x]):
                q = logs[x][k]; eq = md5b(X[s]) == q['x_md5'] and md5b(Y[s]) == q['y_md5']; near = eq or abs(float(X[s].astype(np.float64).sum()) - q['x_sum']) <= 1e-6 * max(1., np.abs(X[s]).astype(np.float64).sum()); same[x][0 if eq else 1 if near else 2] += 1
        h = {i: md5b(X[i]) + md5b(Y[i]) for i in used if i < 16}; new_i = [i for i in used if key.get(f'{k}_{i}') != h.get(i, '-')]; all(i >= 16 for i in new_i) or stop('a crop is not in the cache')
        return new_i, {(i, bi): pool.submit(one, (X[i], Y[i], bi)) for i in new_i for bi in range(3)}
    T = [0., 0.]; pool = Mine('t1', nm + ' ' + str(seed), int(os.environ.get('MOST', '15'))).__enter__(); nxt = make(0)
    for k in range(n):
        new_i, fu = nxt; nxt = make(k + 1) if k + 1 < n else None; t = time.time(); G = {i: np.asarray(base[k, i], np.float64) for i in used if i not in new_i}; G.update({i: np.stack([fu[i, bi].result() for bi in range(3)]) for i in new_i}); tp, tn = T[0], tn
        for x, (s, _) in arms.items():                                                                        # the trainer's own weighting: ink px and blank px weigh one half each in every batch
            S = sum(G[i] for i in s); bl = k * NBL // n
            for bi in range(3):
                for cl in (0, 1): m = S[bi, cl]; w = .5 / max(m[-1, -1], 1.); A[x][bi, bl] += w * m; B[x][bi, bl] += (1. if cl else -1.) * w * m[:, -1]
        tn += time.time() - t
        if k % 10 == 9: print(stream, seed, k + 1, f'paint {tp / (k + 1):.2f} s a batch, readers {tn / (k + 1):.2f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB', 'log match (equal, near, OTHER):', same, flush=True)
    pool.__exit__(); print('cores used:', sorted(set(pool.seen)), flush=True)
    for x in todo: np.savez(f'{BIG}/M_{x}_{seed}.npz', A=A[x], B=B[x], n=n, match=same[x], logged=logs[x] is not None, code=md5f(os.path.abspath(__file__))); pin(f'{BIG}/M_{x}_{seed}.npz')
    print('STREAM DONE', stream, seed, same, f'{time.time() - t0:.0f} s', flush=True)
# ------------------------------------------------------------------ solve, score, lines
def solve(A, B, mu, sd):
    """ridge on features scaled by PUB's own mean and sd (the same scale for every arm); the constant is free"""
    D = len(B); T = np.eye(D); T[:-1, :-1] = np.diag(1 / sd); T[-1, :-1] = -mu / sd; A = T.T @ A @ T; B = T.T @ B; L = LAM * np.eye(D) * A[-1, -1]; L[-1, -1] = 0; return (T @ np.linalg.solve(A + L, B))[:-1]
def scale(A): m = A[-1, :-1] / A[-1, -1]; return m, np.sqrt(np.maximum(np.diag(A)[:-1] / A[-1, -1] - m ** 2, 1e-8))
def letter_scores(files, W, nl):
    """files of one reader; W (arms, 168) -> (arms, letters): mean rank of the letter's px among the window's bare px, minus the same for its NEAR sites"""
    S = np.full((len(W), nl), np.nan)
    for f in files:
        with np.load(f) as Q: V = Q['X'].astype(np.float32) @ W.T.astype(np.float32); tg = Q['tag']
        b = tg[:, 0] < 0
        for a in range(len(W)):
            s = np.sort(V[b, a]); r = (np.searchsorted(s, V[~b, a], 'left') + np.searchsorted(s, V[~b, a], 'right')) / (2. * len(s)); t = tg[~b]
            for i in np.unique(t[:, 0]): q = t[:, 0] == i; S[a, i] = r[q & (t[:, 1] == 0)].mean() - np.mean([r[q & (t[:, 1] == z)].mean() for z in np.unique(t[q, 1]) if z > 0])
    return S
class Places:
    """the painter lab's place weights (sqrt of letters a place) and place bootstrap (rng 59, 4 000 draws)"""
    def __init__(s, pl): s.u, s.g = np.unique(pl, return_inverse=True); s.n = np.bincount(s.g); r = np.random.default_rng(59); s.W = np.stack([np.bincount(r.integers(0, len(s.u), len(s.u)), minlength=len(s.u)) for _ in range(4000)])
    def pm(s, v): return np.sqrt(s.n) * np.bincount(s.g, v, len(s.u)) / s.n
    def f(s, v): return float(s.pm(v).sum() / np.sqrt(s.n).sum())
    def sd(s, v): return float(((s.W @ s.pm(v)) / (s.W @ np.sqrt(s.n))).std(ddof=1))
# full-test words, copied: which orders were SHOWN and which were NOT (READ_R2_1, READ_DVA, READ_DVA8, READ_C6, READ1, READ_FU5, READ_DVB, READ_BSL4)
# (arm a, arm b, the full test's printed gap a - b, its interval, tier). Tier 1 = must have the right sign; tier 2 = seed-sensitive, must only not be contradicted
SHOWN = [('AR', 'PUB', .1430, .1169, .1691, 1), ('T2Rall', 'PUB', .1260, .0968, .1551, 1), ('T2Rall', 'T2R0', .1009, .0701, .1318, 1), ('AR', 'DVA4', .1002, .0750, .1253, 1), ('AR', 'DVA8', .1237, .0984, .1491, 1), ('U4R0', 'PUB', .0463, .0182, .0744, 1), ('DVA4', 'PUB', .0429, .0185, .0672, 1),
         ('T2R40', 'PUB', .0354, .0076, .0632, 1), ('T1R0', 'PUB', .0291, .0041, .0541, 1), ('T2R10', 'PUB', .0282, .0002, .0563, 1), ('DVA4', 'DVA1', .0446, .0176, .0716, 1), ('DVA4', 'A40', .0241, .0002, .0481, 1), ('U4R0', 'DVA8', .0270, .0030, .0510, 1), ('T1R0', 'DVA1', .0308, .0077, .0539, 1),
         ('T1R0', 'U1R0', .0546, .0268, .0823, 1), ('Tp1R0', 'U1R0', .0357, .0081, .0633, 1), ('C6T', 'U1R0', .0475, .0224, .0726, 1), ('C6', 'U1R0', .0278, .0028, .0527, 1), ('DVA1', 'U1R0', .0238, .0009, .0467, 1),
         ('PUBR', 'PUB', .1445, .1280, .1613, 1), ('PUBQ', 'PUB', .1198, .1006, .1398, 1), ('PUBFC', 'PUB', .0378, .0228, .0532, 1), ('C2', 'PUB', .0429, .0248, .0607, 1), ('CMOST', 'PUB', .0349, .0168, .0537, 1), ('FU5', 'PUB', .0356, .0158, .0554, 1), ('BSL4', 'PUB', .0374, .0175, .0574, 1), ('DVB4', 'PUB', .0317, .0120, .0514, 1), ('PUBR', 'PUBQ', .0247, .0138, .0354, 1),
         ('DVA4', 'DVA8', .0236, .0017, .0454, 2), ('PUBFM0', 'PUB', .0224, .0010, .0425, 2)]
TIES = [('DVA4', 'U4R0', -.0035, -.0281, .0212), ('C6', 'T1R0', -.0268, -.0554, .0018), ('C6T', 'T1R0', -.0071, -.0354, .0212), ('DVB4', 'FU5', -.0039, -.0193, .0114), ('BSL4', 'FU5', .0018, -.0136, .0172), ('PUBFC', 'PUBFM0', .0154, -.0040, .0338), ('C2', 'PUBFC', .0051, -.0099, .0215)]
REALINK = ('AR', 'PUBR', 'PUBQ', 'A40', 'T2R10', 'T2R40', 'T2Rall')          # arms that saw real Paris4 ink; the painted arms are the rest
REPS = [('DVA4', 'P4A'), ('FU5', 'P4B'), ('T1R0', 'P4A')]
HALF = {x: v[0] for v in STREAMS.values() for x in v[1]}; SEEDC = 511; REPSEED = 512
def table(S, pl, blocks):
    """S[half][arm] (3 readers, letters); blocks[half][arm] (4 leave-a-block-out, 3, letters) -> gap(a, b, half) = value, half-width, parts"""
    Z = {h: Places(pl[h]) for h in pl}; pool = []
    def raw(a, b, h): d = S[h][a] - S[h][b]; return [Z[h].f(x) for x in d], d.mean(0)
    for h in S:
        x = [a for a in S[h] if a != 'PUB' and a not in REALINK and '@' not in a]; [pool.append(np.var(raw(a, x[0], h)[0], ddof=1)) for a in x[1:]]
    vb = float(np.mean(pool)) if pool else 0.
    def gap(a, b, h):
        v, m = raw(a, b, h); sp = Z[h].sd(m); j = np.array([Z[h].f(q) for q in (blocks[h][a] - blocks[h][b]).mean(1)]); vs = float((len(j) - 1) / len(j) * ((j - j.mean()) ** 2).sum()); return dict(value=float(np.mean(v)), hw=1.96 * float(np.sqrt(sp ** 2 + vb / 3 + vs)), places=sp, readers=(vb / 3) ** .5, batches=vs ** .5, each=v)
    return gap, Z
def lines(S, pl, blocks, full):
    """full[half][arm] = the full test's gap to PUB on the same even letters (mean over its seeds). -> text, record"""
    gap, Z = table(S, pl, blocks); o, J = [], {}; pub = lambda h: 'PUB'; pts = [(a, h, gap(a, 'PUB', h)['value'], full[h][a]) for h in S for a in S[h] if a != 'PUB' and '@' not in a and a in full[h]]
    slope = lambda P: sum(p[2] * p[3] for p in P) / sum(p[2] ** 2 for p in P); k = slope(pts); J['slope'] = k; o.append(f'SCALE: one unit of the screen = {k:.3f} of the full test (one slope through 0 over {len(pts)} arms)')
    rep = [(a, h, gap(a + '@2', a, h)) for a, h in REPS if a + '@2' in S[h]]; J['floor'] = [(a, g['value'] * k, g['hw'] * k) for a, _, g in rep]; [o.append(f'NOISE FLOOR (same arm twice, other batches), {a}: {g["value"] * k:+.4f}, half-width {g["hw"] * k:.4f} (places {g["places"] * k:.4f}, readers {g["readers"] * k:.4f}, batches {g["batches"] * k:.4f}), in full-test units') for a, _, g in rep]
    fl = max(max(abs(v), h) for _, v, h in J['floor']); P1 = fl <= .02; o.append(f'P1 NOISE: worst of |same arm twice| and its 95 % half-width {fl:.4f} against .02 -> ' + ('PASS' if P1 else 'FAIL')); ok2, ok3 = [], []
    loo = lambda *x: slope([p for p in pts if p[0] not in x])
    for a, b, v, lo, hi, t in SHOWN:
        h = HALF[a]; g = gap(a, b, h); c = g['value'] > 0 if t == 1 else g['value'] + g['hw'] >= 0; ok2.append(c); o.append(f'SHOWN {a} > {b} (full test {v:+.4f} [{lo:+.4f}, {hi:+.4f}]' + (', seed-sensitive' if t == 2 else '') + f'): screen {g["value"] * k:+.4f} +- {g["hw"] * abs(k):.4f}; full test, even places {full[h][a] - full[h][b]:+.4f} -> ' + (('sign right' if c else 'SIGN WRONG') if t == 1 else 'not contradicted' if c else 'CONTRADICTED'))
    for a, b, v, lo, hi in TIES:
        h = HALF[a]; g = gap(a, b, h); q = loo(a, b); l, u = sorted((q * (g['value'] - g['hw']), q * (g['value'] + g['hw']))); c = not (l > hi or u < lo); ok3.append(c); o.append(f'TIE {a} - {b} (full test {v:+.4f} [{lo:+.4f}, {hi:+.4f}]): screen {q * g["value"]:+.4f} [{l:+.4f}, {u:+.4f}] -> ' + ('inside or overlapping' if c else 'WHOLLY OUTSIDE'))
    P2, P3 = all(ok2), all(ok3); o.append(f'P2 SHOWN ORDERS: {sum(ok2)} of {len(ok2)} hold -> ' + ('PASS' if P2 else 'FAIL')); o.append(f'P3 TIES: {sum(ok3)} of {len(ok3)} hold -> ' + ('PASS' if P3 else 'FAIL'))
    pp = [p for p in pts if p[0] not in REALINK]; e = []; e0 = []
    for i, p in enumerate(pp): rest = [q for q in pts if q is not p]; ks = slope(rest); m = np.mean([q[3] for j, q in enumerate(pp) if j != i]); e.append(ks * p[2] - p[3]); e0.append(m - p[3]); o.append(f'LEAVE ONE OUT, {p[0]} - PUB ({p[1]}): predicted {ks * p[2]:+.4f}, full test {p[3]:+.4f}')
    r, r0 = float(np.sqrt(np.mean(np.square(e)))), float(np.sqrt(np.mean(np.square(e0)))); P4 = r < r0; J.update(loo=r, loo_guess=r0); o.append(f'P4 LEAVE ONE OUT, painted arms: typical miss {r:.4f}, against {r0:.4f} for guessing the mean of the other painted arms -> ' + ('PASS' if P4 else 'FAIL'))
    J.update(P1=P1, P2=P2, P3=P3, P4=P4, word='CALIBRATED' if P1 and P2 and P3 and P4 else 'NOT CALIBRATED'); o.append(f"THE WORD: {J['word']}" + ('' if J['word'] == 'CALIBRATED' else ' (this screen ranks nothing)')); return o, J
def selftest():
    r = np.random.default_rng(3); ok = []
    X = r.normal(size=(4000, NC)); w0 = r.normal(size=NC); y = X @ w0 > 0; H = np.c_[X * 3 + 1, np.ones(4000)]; A = sum(.5 / q.sum() * H[q].T @ H[q] for q in (y, ~y)); B = .5 / y.sum() * H[y].sum(0) - .5 / (~y).sum() * H[~y].sum(0); w = solve(A, B, *scale(A)); c = np.corrcoef(w, w0)[0, 1]; ok.append(c > .95); print('solve finds a planted direction, corr', round(c, 3))
    ok.append(even('x') == (int(hashlib.md5(b'xV4FIT').hexdigest(), 16) % 2 == 0)); tr = dict(PUB=0, AR=.143, T2Rall=.126, T2R40=.0354, T2R10=.0282, T2R0=.025, T4R0=.0204, A40=.0187, DVA1=-.0017, DVA4=.0429, DVA8=.0193, U1R0=-.0254, U4R0=.0463, T1R0=.0291, Tp1R0=.0102, C6=.0023, C6T=.0221, PUBR=.1445, PUBQ=.1198, PUBFM0=.0224, PUBFC=.0378, C2=.0429, CMOST=.0349, FU5=.0356, BSL4=.0374, DVB4=.0317)
    def world(noise, flip=False):
        pl = {h: np.array([f'{h}{i // 10}' for i in range(800)]) for h in ('P4A', 'P4B')}; S = {h: {} for h in pl}; B = {h: {} for h in pl}; full = {h: {} for h in pl}
        for a, v in tr.items():
            for h in (('P4A', 'P4B') if a == 'PUB' else (HALF[a],)):
                b = np.random.default_rng(1).normal(0, .05, 800)
                for nm in [a] + ([a + '@2'] if (a, h) in REPS else []): S[h][nm] = np.stack([b + (-1 if flip else 1) * v / 2 + r.normal(0, noise) + r.normal(0, .02, 800) for _ in range(3)]); B[h][nm] = np.stack([S[h][nm] + r.normal(0, noise / 3) for _ in range(4)])
                full[h][a] = v
        return lines(S, pl, B, full)
    W = [world(.0005) for _ in range(20)]; print('MADE-UP NUMBERS, one of 20 worlds:'); print('\n'.join(W[0][0])); n = sum(j['word'] == 'CALIBRATED' for _, j in W); print('a sound screen passes', n, 'of 20 made-up worlds'); ok.append(n >= 16); _, J = world(.03); ok.append(not J['P1'] and J['word'] == 'NOT CALIBRATED'); _, J = world(.0005, True); ok.append(J['word'] == 'NOT CALIBRATED' or J['slope'] < 0 and not J['P2']); print('SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
def cmd_score(go, out):
    t = open(go).read() if os.path.exists(go) else ''; '[the judge]' in t and 'FASTEVAL CALIBRATION MAY RUN' in t and md5f(os.path.abspath(__file__)) in t or stop("no GO file with the judge's line and this file's md5"); os.path.exists(out + '.json') and stop('read once already'); S, pl, BL, full = {}, {}, {}, {}; import glob
    for half in ('P4A', 'P4B'):
        P, K, C = letters(half); pl[half] = np.array([e['place'] for e in K]); all(map(even, pl[half])) or stop('odd place'); D = np.load(f'{P4D}/devscores/DEV_{half}.npz'); (D['place'] == pl[half]).all() or stop('dev scores: other letters')
        nm = D['names']; g = D['letter'] - D['bare']; Z = Places(pl[half]); cell = lambda x: np.array([i for i, q in enumerate(nm) if q.split('__')[1] == x and q.split('__')[3] in ('s511', 's512', 's513')]); real = {'PUB': 'MB'} | {a: 'R2' + a for a in HALF if any(q.split('__')[1] == 'R2' + a for q in nm)}
        arms = ['PUB'] + [a for a in HALF if HALF[a] == half and a != 'PUB']; miss = [a for a in arms if not len(cell(real.get(a, a)))]; miss and stop(f'no full-test scores for {miss}'); f0 = Z.f(g[cell('MB')].mean(0)); full[half] = {a: Z.f(g[cell(real.get(a, a))].mean(0)) - f0 for a in arms if len(cell(real.get(a, a)))}; src = [(a, a, SEEDC) for a in arms] + [(a + '@2', a, REPSEED) for a, h in REPS if h == half]
        S[half] = {n: [] for n, _, _ in src}; BL[half] = {n: [[] for _ in range(NBL)] for n, _, _ in src}; M = {n: np.load(pinned(f'{BIG}/M_{a}_{s}.npz')) for n, a, s in src}; bad = [(n, q['match'].tolist()) for n, q in M.items() if int(q['n']) != N or bool(q['logged']) and (q['match'][2] or q['match'][:2].sum() != N)]; bad and stop(f'batches are not the ones the reader trained on: {bad}'); print('batches against the training logs (equal, near, OTHER):', {n: q['match'].tolist() if bool(q['logged']) else 'no log' for n, q in M.items()}); M0 = M['PUB']['A']
        for bi, bb in enumerate(BBS):
            ff = sorted(glob.glob(f'{BIG}/F_{half}_{bb}_*.npz')); len(ff) == C['windows'] or stop('feature files'); [pinned(f) for f in ff]; mu, sd = scale(M0[bi].sum(0)); W, ix = [], []
            for n in S[half]: A, B = M[n]['A'][bi], M[n]['B'][bi]; W += [solve(A.sum(0), B.sum(0), mu, sd)] + [solve(A.sum(0) - A[b], B.sum(0) - B[b], mu, sd) for b in range(NBL)]
            Q = letter_scores(ff, np.array(W), len(K)); np.isfinite(Q).all() or stop('a letter without a score')
            for i, n in enumerate(S[half]): S[half][n].append(Q[5 * i]); [BL[half][n][b].append(Q[5 * i + 1 + b]) for b in range(NBL)]
        S[half] = {n: np.array(v) for n, v in S[half].items()}; BL[half] = {n: np.array(v) for n, v in BL[half].items()}
    o, J = lines(S, pl, BL, full); print('\n'.join(o)); open(out + '.log', 'w').write('\n'.join(o) + '\n'); json.dump(dict(J, code=md5f(os.path.abspath(__file__))), open(out + '.json', 'w'), indent=1, default=float); np.savez(out + '_letters.npz', **{f'{h}__{n}': v for h in S for n, v in S[h].items()})
if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]; dict(letters=lambda: cmd_letters(*a), feats=lambda: cmd_feats(*a), stream=lambda: cmd_stream(*a), score=lambda: cmd_score(*a), selftest=lambda: sys.exit(0 if selftest() else 1))[c]()
