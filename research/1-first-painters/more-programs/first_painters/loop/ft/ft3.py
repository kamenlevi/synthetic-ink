"""
One run = one arm x one start: the finished PUB reader of a seed (511-513, no Paris4 ink) trains on for K steps on the arm's own first K batches, made by the painter lab's trainers' own build functions through lab fasteval's probe.build (imported, md5 pinned).


  train STREAM START BATCHSEED K OUTDIR [ARM ...]   -> OUTDIR/<ARM>_p<START>_b<BATCHSEED>.pt / .json (weights and records; no letter, no score); needs the GPU's turn from gpuq (or DEV=cpu)
  
  score HALF START OUTDIR SCOREFILE LOCK TAG [TAG ...]   -> per-letter scores of finished bodies (TAG = file stem in OUTDIR, or START = the untouched PUB reader, or FULL:<weights.pt>); LOCK = the judge's line naming this file's md5"""
import sys, os; sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q
import json, math, time, numpy as np
Q.md5f(Q.__file__) == 'cbdbe6de73e5f8797881f7a268527358' or Q.stop('probe.py is not the checked cbdbe6de'); ME = os.path.abspath(__file__); R10 = f'{Q.P4D}/r2/R10.json'; R114 = '3b23fa1a'
R0 = Q.R0; STREAMS = dict(Q.STREAMS, PUB_A=('P4A', {'PUB': (R0, None)}), PUB_B=('P4B', {'PUB': (R0, None)}))          # PUB's crops are the 16 real / blank ones every painted stream starts with
SRC = {'PUB_A': 'U4R0', 'PUB_B': 'FU5'}
Q.PUB = {**Q.PUB, 514: ('mix-0b-b', 'bb50891c262543a7d1562a71f0362914')}
def side_of(stream): d = json.load(open(stream[4:].split(':')[2])).get('side'); return d if d in ('A', 'B') else Q.stop('dials side')
def build_b(stream, seed, px, a2, R2):
    """probe.build's NEW= lines with side B's inputs (those it uses for DVB4)"""
    import argparse, importlib.util; F, P4D = Q.F, Q.P4D; side = 'P4B'
    a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='', todo='', items=f'{P4D}/items', r10=None, steps=19200, device='cpu', helpers=0, dry=False, kit=f'{P4D}/kits/kit_{side}', hosts=f'{P4D}/g2/HOSTS_P4v3.npz', cfile=f'{P4D}/podkit_g2b/g2/C_PUBF.json')
    sp = json.load(open(a.split)); R2.F0.m0_check(); R2.CELL = side; g = (a, px, a2, '0B', seed, sp); _, d, dl = stream[4:].split(':'); z, Fe, info = R2.build(*g, 'U4R0'); Fe == 1.36 and R2.CELL == side or Q.stop('F or half')
    q = importlib.util.spec_from_file_location('dv_new', f'{d}/dv.py'); m = importlib.util.module_from_spec(q); q.loader.exec_module(m); D = json.load(open(dl)); D['side'] == 'B' or Q.stop('dials side'); m.install(z.paint, z.paint.ink_, px, R2.X15, dict(m.OFF, **D['dials'])); return z
def build(stream, seed, px, a2, R2):
    if stream == 'T2R10':                                                          # lab fasteval stream_r10.py's rule: the one path probe.build leaves empty
        f = R2.real_source
        def rs(a, *q): a.r10 = R10; return f(a, *q)
        R2.real_source = rs
        try: return Q.build(stream, seed, px, a2, R2)
        finally: R2.real_source = f
    if stream.startswith('NEW=') and side_of(stream) == 'B': return build_b(stream, seed, px, a2, R2)
    return Q.build(SRC.get(stream, stream), seed, px, a2, R2)
DIVERSE = ('DVA1', 'DVA4', 'DVA8', 'DVB4'); ALLOW = 10; LOGN = 200
def limit(a): return ALLOW if a in DIVERSE else 0
def against(q, x, y):
    """"""
    eq = Q.md5b(x) == q['x_md5'] and Q.md5b(y) == q['y_md5']; g = abs(float(x.astype(np.float64).sum()) - q['x_sum']) / max(1., np.abs(x).astype(np.float64).sum()); near = eq or g <= 1e-6; return (0 if eq else 1 if near else 2), dict(picture_gap=g, label_sum_diff=float(y.astype(np.float64).sum() - q['y_sum']))
def same(stream, new, bseed, n):
    """the control of change (1): the same painter down both paths gives the same batches"""
    bseed, n = int(bseed), int(n); R2, px, a2, torch = Q.frozen(); Q.pins(); h = []
    for st in (stream, new): z = build(st, bseed, px, a2, R2); h.append([(Q.md5b(x), Q.md5b(y)) for x, y in (z.at(k) for k in range(n))]); del z
    e = sum(a == b for a, b in zip(*h)); L = [v for v in logs_of(STREAMS[stream][1], bseed).values() if v]; g = sum(a[0] == q['x_md5'] and a[1] == q['y_md5'] for a, q in zip(h[1], L[0])) if L else None; print('SAME PATHS', stream, new.split(':')[0], bseed, f'{e} of {n} batches equal;', f'against the pod log: {g} equal' if L else 'no pod log', '->', 'PASS' if e == n else 'FAIL'); e == n or sys.exit(1)
def logs_of(arms, bseed): return {a: json.load(open(q.replace('SEED', str(bseed))))['batches'] if q and os.path.exists(q.replace('SEED', str(bseed))) else None for a, (_, q) in arms.items()}
def count(stream, bseed, out):
    os.path.exists(out) and Q.stop('there already'); bseed = int(bseed); arms = STREAMS[stream][1]; R2, px, a2, torch = Q.frozen(); Q.pins(); z = build(stream, bseed, px, a2, R2); logs = {a: v for a, v in logs_of(arms, bseed).items() if v}; z = R2.C.Ahead(z, int(os.environ.get('HELP', '4')), LOGN); same = {a: [0, 0, 0] for a in logs}; diff = {a: [] for a in logs}
    for k in range(LOGN):
        X, Y = z.batch(None)
        for a in logs: c, d = against(logs[a][k], X[arms[a][0]], Y[arms[a][0]]); same[a][c] += 1; c == 2 and diff[a].append(dict(k=k, **d))
    for a in logs: print('COUNT', stream, bseed, a, 'equal, near, OTHER', same[a], 'limit', limit(a), '->', 'OK' if same[a][2] <= limit(a) else 'OVER', '; '.join(f"batch {q['k']}: picture gap {q['picture_gap']:.1e}, label-sum difference {q['label_sum_diff']:+.0f}" for q in diff[a]))
    json.dump(dict(stream=stream, seed=bseed, counts=same, differing=diff, no_log=[a for a in arms if a not in logs], code=Q.md5f(ME)), open(out, 'w'), indent=1)
def train(stream, start, bseed, K, out, *only):
    start, bseed, K = int(start), int(bseed), int(K); DEV = os.environ.get('DEV', 'mps'); HELP = int(os.environ.get('HELP', '4')); new = stream.startswith('NEW='); nm = stream[4:].split(':')[0]
    arms = {nm: (R0 + Q.pr(16, 8), None)} if new else STREAMS[stream][1]; arms = {a: v for a, v in arms.items() if not only or a in only}; tag = lambda a: f'{out}/{a}_p{start}_b{bseed}'; os.makedirs(out, exist_ok=True); arms = {a: v for a, v in arms.items() if not os.path.exists(tag(a) + '.json')}
    if not arms: print('done already'); return
    R2, px, a2, torch = Q.frozen(); Q.pins(); import torch.nn.functional as F; t0 = time.time(); z = build(stream, bseed, px, a2, R2); logs = logs_of(arms, bseed)
    z = R2.C.Ahead(z, HELP, K); print(stream, 'start', start, 'batches', bseed, 'built', f'{time.time() - t0:.0f} s', flush=True)          #
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.25)
    N = {}; O = {}; same = {a: [0, 0, 0] for a in arms}; diff = {a: [] for a in arms}; tail = {a: [] for a in arms}; sums = {a: Q.hashlib.md5() for a in arms}; used = sorted({i for s, _ in arms.values() for i in s}); pos = {i: j for j, i in enumerate(used)}
    for a in arms:
        n = Q.reader(start, px, a2, torch).to(DEV); n.train(); [p.requires_grad_(False) for p in n.stem.parameters()]; N[a] = n; O[a] = torch.optim.AdamW(n.body.parameters(), lr=px.LR, weight_decay=px.WD)
    stem = N[next(iter(N))].stem; t0 = time.time()
    for k in range(K):
        X, Y = z.batch(None)
        for a, (s, _) in arms.items():
            sums[a].update(np.ascontiguousarray(X[s]).tobytes()); sums[a].update(np.ascontiguousarray(Y[s]).tobytes())
            if logs[a] and k < min(LOGN, len(logs[a])):
                c, d = against(logs[a][k], X[s], Y[s]); same[a][c] += 1; c == 2 and (diff[a].append(dict(k=k, **d)), print('DIFFERS FROM THE POD LOG', a, diff[a][-1], flush=True))
        for a in [a for a in arms if same[a][2] > limit(a)]:
            print(f'ARM DROPPED at step {k + 1}: {a} has {same[a][2]} differing batches, limit {limit(a)}', flush=True); json.dump(dict(arm=a, stream=stream, start=start, batch_seed=bseed, step=k + 1, match=same[a], differing=diff[a], limit=limit(a), code=Q.md5f(ME)), open(tag(a) + '.DROPPED.json', 'w'), indent=1); arms = {b: v for b, v in arms.items() if b != a}
        if not arms: Q.stop('no arm left in this stream')
        x = torch.from_numpy(np.ascontiguousarray(X[used])).to(DEV); y = torch.from_numpy(np.ascontiguousarray(Y[used])).to(DEV)
        with torch.no_grad(): H = torch.cat([stem(x[j:j + 8, None]) for j in range(0, len(x), 8)])
        for a, (s, _) in arms.items():
            j = torch.tensor([pos[i] for i in s], device=DEV); h, yy = H[j], y[j]; o = O[a]
            for g in o.param_groups: g['lr'] = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
            u = N[a].body(h); ink, bl = (yy == 1).float(), (yy == 0).float(); l = F.binary_cross_entropy_with_logits(u, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
            o.zero_grad(set_to_none=True); loss.backward(); o.step()
            if k >= int(.9 * K): tail[a].append(loss.detach())
        if k % 50 == 49 or k == K - 1:
            v = {a: round(float(loss.detach()) if not tail[a] else float(tail[a][-1]), 4) for a in arms}; all(math.isfinite(q) for q in v.values()) or Q.stop('loss not finite'); print(stream, start, bseed, k + 1, f'{(time.time() - t0) / (k + 1):.2f} s a step', 'log match (equal, near, OTHER):', same, f'{torch.mps.driver_allocated_memory() / 1e9:.1f} GB GPU' if DEV == 'mps' else '', flush=True)
    for a in arms:
        f = tag(a); torch.save({q: v.cpu() for q, v in N[a].state_dict().items()}, f + '.pt')
        json.dump(dict(arm=a, stream=stream, start=start, batch_seed=bseed, K=K, device=DEV, match=same[a], differing=diff[a], limit=limit(a), logged=logs[a] is not None, batches=sums[a].hexdigest(), weights=Q.md5f(f + '.pt'), code=Q.md5f(ME), torch=torch.__version__, loss=float(torch.stack(tail[a]).mean()), sec=time.time() - t0), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    print('TRAIN DONE', stream, start, bseed, f'{time.time() - t0:.0f} s', {a: Q.md5f(tag(a) + '.pt')[:8] for a in arms}, flush=True)
_G = {}
def _win(w):
    """one window through the start's stem once, then through every body: per letter (own, mean NEAR), read_mix.score's own steps"""
    R2, px, a2, torch = _G['fz']; P, L, nets = _G['P'], _G['L'], _G['nets']; torch.set_num_threads(1); st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [P.names[w]], {})[0]; x = np.asarray(P.sv[w]); HW = px.HW; M = np.empty((len(nets), HW, HW), np.float32); c = ((0, 0, 512), (448, 512, 1024))
    with torch.no_grad():
        for y0, ya, yb in c:
            for x0, xa, xb in c:
                q = torch.from_numpy(((np.asarray(x[:, y0:y0 + 576, x0:x0 + 576], np.float32) - st[0]) / st[1])[None]); hs = {}
                for i, (n, own) in enumerate(nets):
                    if own not in hs: hs[own] = n.stem(q[:, None])
                    M[i, ya:yb, xa:xb] = torch.sigmoid(n.body(hs[own]))[0].float().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]
    o = {}; al = px.allow_of(P.t[w], P.pap[w])
    for i in range(len(nets)):
        sm = px.smooth(M[i]); sb = np.sort(sm[al]); rk = lambda e, p: float(px.rank_in(sb, sm[p[0]:p[0] + e['k'].shape[0], p[1]:p[1] + e['k'].shape[1]][e['k']]).mean())
        for j, e in enumerate(L):
            if e['w'] == w: o[i, j] = (rk(e, e['own']), float(np.mean([rk(e, p) for p in e['near']])))
    return o
def score(half, start, out, f, lock, *tags):
    t = open(lock).read() if os.path.exists(lock) else ''; '[the judge]' in t and 'SHORT FINE-TUNE MAY SCORE' in t and Q.md5f(ME) in t and R114 in t or Q.stop("no line of the judge's that names this file and (114) 3b23fa1a (105)"); os.path.exists(f) and Q.stop('scored once already'); start = int(start)
    import multiprocessing as mp; fz = Q.frozen(); R2, px, a2, torch = fz; P, K, C = Q.letters(half); all(Q.even(e['place']) for e in K) or Q.stop('odd place'); nets = []; W = []
    for g in tags:
        n = Q.reader(start, px, a2, torch); own = 'start'
        if g != 'START':
            p = g[5:] if g.startswith('FULL:') else f'{out}/{g}.pt'; sd = torch.load(p, map_location='cpu')
            if g.startswith('FULL:'): own = g
            else:
                J = json.load(open(f'{out}/{g}.json')); J['start'] == start and J['weights'] == Q.md5f(p) or Q.stop(f'{g}: record or weights differ'); all(torch.equal(sd[k], v) for k, v in n.state_dict().items() if k.startswith('stem.')) or Q.stop(f'{g}: the stem moved')
            n.load_state_dict(sd); W.append(Q.md5f(p))
        else: W.append(Q.PUB[start][1])
        nets.append((n.eval(), own))
    _G.update(fz=fz, P=P, L=K, nets=nets); ws = sorted({e['w'] for e in K}); S = np.full((2, len(tags), len(K)), np.nan); t0 = time.time()
    with mp.get_context('fork').Pool(int(os.environ.get('MOST', '12'))) as p:
        for o in p.imap_unordered(_win, ws, 1):
            for (i, j), v in o.items(): S[:, i, j] = v
    np.isfinite(S).all() or Q.stop('a letter without a score'); np.savez(f + '.tmp.npz', letter=S[0], bare=S[1], names=np.array(tags), place=np.array([e['place'] for e in K]), weight=np.array(W), start=start, half=half, code=Q.md5f(ME)); os.replace(f + '.tmp.npz', f); print('SCORED', half, start, len(tags), 'readers', len(ws), 'windows', f'{time.time() - t0:.0f} s', Q.md5f(f), flush=True)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(train=lambda: train(*a), count=lambda: count(*a), score=lambda: score(*a), same=lambda: same(*a))[c]()
