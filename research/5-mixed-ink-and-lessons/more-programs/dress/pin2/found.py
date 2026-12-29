"""found.py (lab ownink), version 2: FOUND OUT. A small net learns to tell made crops from untouched ones on one side of the roll and is judged on the other: other strokes, other grounds, other scan heights. .50 = it can only guess.
PAIRS: a twin stands beside THE SAME PLACE untouched, a made stroke beside untouched strokes; both always in one batch, turned alike. (Version 1 took the untouched crops from other windows: the net learned the windows and missed a planted fault, 17:14.)
  found.py cut SIDE WAY N SEED STROKES     N pairs -> T9 OWNINK/crops/SIDE_{ink,twin,ground,real}_WAY_STROKES_SEED.npy, _e.npy (2 the piece, 3 the seam). real: untouched strokes of the side's REAL windows
  found.py learn KIND WAYSEED OUT [STEPS]  KIND: twin (against ground), ink (against real), none (ground against the ground of other places). WAYSEED like v0_38_1, more by comma -> OUT.json
CONTROLS: none must give .50; ways 'hard' (a cut without any blending) and 'smooth' (the piece blurred by .7 px) must be found."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; import own as O; from own import T, Z
D = 'DISK/Prizes/OWNINK/crops'
def cut(side, way, n, seed, strokes):
    import maker as M; t = time.time(); J = json.load(open(f'{O.H}/sides.json'))[side]; os.makedirs(D, exist_ok=True); X = {k: np.zeros((n, Z, T, T), np.uint8) for k in ('ink', 'twin', 'ground', 'real', 'home')}; E = np.zeros((n, T, T), np.uint8); N = np.zeros(n, np.int64); givers = []; r = np.random.default_rng([seed, 3]); S = M.Side(J, strokes, seed); plain = way in ('smooth', 'hard')
    for i in range(n):
        q = M.make(S, 'v0' if plain else way, i, seed); a = q['a']
        if way == 'smooth': q['ink'], q['twin'] = (O.mix(q['ground'], np.stack([O.cv2.GaussianBlur(l, (0, 0), .7) for l in q[k]]), a) for k in ('ink', 'twin'))
        if way == 'hard': h = (a >= .5).astype(np.float32); q['ink'], q['twin'] = O.mix(q['ground'], q['home'], h), O.mix(q['ground'], q['bare'], h)
        for k in ('ink', 'twin', 'ground') + (('home',) if 'home' in q else ()): X[k][i] = q[k]
        N[i] = q['rec'][0]; u = q['src'][q['K']]; u = u[u >= 0]; g = np.unique(np.concatenate([(int(x) + 1) * 100000 + np.unique(S.bank[int(x)].lab.reshape(-1)[u[u // O.W ** 2 == x] % O.W ** 2]).astype(np.int64) for x in np.unique(u // O.W ** 2)])); givers.append([f'{S.bank[int(v) // 100000 - 1].id[0]}:{S.bank[int(v) // 100000 - 1].id[1]}:{int(v) % 100000}' for v in g]); E[i] = np.where(a >= 1, 2, np.where(a > 0, 3, 0))
    d = np.array([[X[k][i][:, E[i] == 2].astype(np.float32).mean(1) for k in ('ink', 'twin')] for i in range(n) if (E[i] == 2).sum() > 400]); d = d[:, 0] - d[:, 1]; print('ink piece less twin by layer', *(f'{a:+.1f}({b:.1f})' for a, b in zip(d.mean(0), 2 * d.std(0) / len(d) ** .5)), flush=True)          # whole piece, papyrus round the stroke with it; in brackets two errors
    del S; P = [p for w in J['real'] for p in O.pieces(O.Win(*w))]
    for i in range(n): X['real'][i] = M.real(None, r, True, None, P)[0]
    for k, V in X.items(): f = f'{D}/{side}_{k}_{way}_{strokes}_{seed}'; np.save(f + '.tmp.npy', V); os.replace(f + '.tmp.npy', f + '.npy')
    json.dump(givers, open(f'{D}/{side}_givers_{way}_{strokes}_{seed}.json', 'w')); np.save(f'{D}/{side}_stroke_{way}_{strokes}_{seed}.npy', N); np.save(f'{D}/{side}_e_{way}_{strokes}_{seed}.npy', E); print(side, way, strokes, seed, n, f'pairs, {time.time() - t:.0f} s CUT DONE', flush=True)
def net(c=16):
    import torch.nn as nn; G = lambda n: nn.GroupNorm(4, n)
    return nn.Sequential(nn.Conv2d(Z, c, 4, 2, 1), G(c), nn.SiLU(), nn.Conv2d(c, 2 * c, 4, 2, 1), G(2 * c), nn.SiLU(), nn.Conv2d(2 * c, 2 * c, 3, 1, 1), G(2 * c), nn.SiLU(), nn.Conv2d(2 * c, 2 * c, 3, 2, 1), G(2 * c), nn.SiLU(), nn.Conv2d(2 * c, 1, 1))          # the inner 96 px, one answer a place of 8 px that sees 26 px
def auc(p, n): o = np.concatenate([p, n]).argsort().argsort() + 1.; return float((o[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
def learn(kind, names, out, steps=250):
    import torch; torch.set_num_threads(1); torch.manual_seed(0); r = np.random.default_rng(0); t = time.time(); rd = lambda s, k: np.concatenate([np.load(f'{D}/{s}_{k}_{q}.npy') for q in names.split(',')]); one, two = dict(twin=('twin', 'ground'), ink=('ink', 'real'), none=('ground', 'ground'))[kind]
    def get(s):
        a = rd(s, one)
        if kind == 'none': h = len(a) // 2; return a[:h], a[h:2 * h]          # two halves, no crop on both sides: only then can this control fail
        return a, rd(s, two)
    A, B = get('learn'); n = len(A); N = net(); o = torch.optim.AdamW(N.parameters(), 3e-3, weight_decay=.05); s = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, steps); x_ = lambda v: torch.from_numpy(np.ascontiguousarray(O.inner(v))).float().sub_(90).div_(40); say = []; y = torch.cat([torch.ones(8), torch.zeros(8)])
    for i in range(steps):
        j = r.choice(n, 8, replace=False); g = int(r.integers(8)); x = np.concatenate([A[j], B[j]]); x = np.rot90(x, g % 4, (2, 3)); x = x[..., ::-1] if g > 3 else x; z = N(x_(x)).mean((1, 2, 3)); l = torch.nn.functional.binary_cross_entropy_with_logits(z, y); o.zero_grad(); l.backward(); o.step(); s.step(); say.append(float(l.detach()))
        if i % 50 == 49: print(i + 1, round(np.mean(say[-50:]), 3), f'{time.time() - t:.0f} s', flush=True)
    del A, B; N.eval(); P = []
    with torch.no_grad():
        for V in get('judge'): P.append(np.concatenate([N(x_(V[i:i + 16]))[:, 0].numpy() for i in range(0, len(V), 16)]))
    a, b = (p.mean((1, 2)) for p in P); m = len(a); q = np.random.default_rng(1); k = [auc(a[i], b[i]) for i in (q.integers(0, m, m) for _ in range(500))]; F = O.inner(rd('judge', 'e')[:m]).reshape(m, 12, 8, 12, 8); seam, piece, rest = (F == 3).any((2, 4)), (F == 2).all((2, 4)), ~(F > 1).any((2, 4)); wh = {w: round(auc(P[0][u], P[1][u] if kind == 'twin' else P[1].ravel()), 3) if u.sum() > 50 else None for w, u in (('seam', seam), ('piece', piece), ('beyond', rest))}
    R = dict(kind=kind, names=names, found=round(auc(a, b), 3), lo=round(float(np.percentile(k, 2.5)), 3), hi=round(float(np.percentile(k, 97.5)), 3), pairs_right=round(float((a > b).mean() + .5 * (a == b).mean()), 3), by_place=wh, pairs=[n, m], loss=round(float(np.mean(say[-50:])), 3), core_seconds=round(time.process_time())); json.dump(R, open(out + '.json', 'w')); print('FOUND OUT', R, flush=True)
def one(a):
    """one step, by words"""
    if a[0] == 'cut': cut(a[1], a[2], int(a[3]), int(a[4]), int(a[5]))
    elif a[0] == 'trace': import tracer; tracer.main(a[1], a[2:])          # THE FOUND OUT that counts, see tracer.py
    elif a[0] == 'net': learn(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 250)
    elif a[0] == 'windows': import yard; yard.windows(a[1], a[2], int(a[3]), int(a[4]), int(a[5]))
    elif a[0] == 'word': import yard; yard.word(a[1])
    elif a[0] == 'teach': import teach; dict(cut=lambda: teach.cut(a[2], a[3], int(a[4]), int(a[5]), int(a[6])), judge=lambda: teach.judge(int(a[2]), int(a[3])), learn=lambda: teach.learn(a[2], a[3], int(a[4]), int(a[5])))[a[1]]()
    elif a[0] == 'run': import runpy; sys.argv = a[1:]; runpy.run_path(f'{O.H}/{a[1]}', run_name='__main__')          # another program of this folder, in the same process
    elif a[0] == 'engine': import subprocess; w = 'DISK/Prizes/OWNINK/look/' + a[1]; subprocess.run(['python3', '-I', 'TOOLS/run_detached.py', f'{O.H}/logs/engine_{a[1]}.log', O.H, f'python -B LABS/ane/guest/guest.py {w}.npz {w}_a.npz; r=$?; print guest rc $r'], check=True)
    else: raise SystemExit('no such step ' + a[0])
def steps(f):
    """a list of steps in ONE process (the lead 17:29: every new process books a whole core). Read again after every step, so lines may be added; a step that fails is said and the next goes on"""
    import traceback, gc; k = 0
    while True:
        L = [l.split() for l in open(f) if l.strip() and l[0] != '#']
        if k >= len(L): break
        t, u = time.time(), time.process_time(); ok = True
        try: one(L[k])
        except BaseException: traceback.print_exc(); ok = False
        gc.collect(); print('STEP', 'DONE' if ok else 'FAILED', ' '.join(L[k]), f'{time.process_time() - u:.0f} core s, clock {time.time() - t:.0f}', time.strftime('%T'), flush=True); k += 1
    print('LIST OVER', flush=True)
if __name__ == '__main__': steps(sys.argv[2]) if sys.argv[1] == 'list' else one(sys.argv[1:])
