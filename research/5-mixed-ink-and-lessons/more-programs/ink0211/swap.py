"""lab ink0211 swap.py: does paint that looks like 0139's ink teach a reader to find REAL 0139 letters better than paint that looks like Paris 4's? (ASK_EXT_1.md item 1, the test page)
Starts: the painter lab's finished readers of fold 1 (T3__RP__1A s121-123, T3__RP__1B s131-133), real public letters only. They never saw a window of fold 0.
Every arm trains on 32 crops a step: 8 real letters + 8 bare crops of the start's OWN training windows (the painter lab's own pool, same recipe) + 8 pairs on bare 0139 papyrus of those same windows. In a pair two letters A and B (outlines from the same windows) have a place each; view 1 has A painted, view 2 has B. Labels: painted letter 1, the other's empty place 0, everything else ignored.
Arms: L139 = 0139's look (looks/LOOK139_<X|Y>_v2.json, set on the half of 0139's segments that this start is NOT scored on) | LP4 = Paris 4's clear-ink look (lab match version 9) | NONE = the same crops unpainted, both places 0 | MIX = the first four pairs from L139, the last four from LP4.
All arms share every crop, outline, place, draw and start; the 3D stem stays as the start left it. Loss, optimiser, schedule: the painter lab's short fine-tune (ftr.py).
Scoring: cell 0B's TRAINING windows of 0139 only (assert), the chance that a letter px scores above a bare px of its window; X-starts on X segments... see SCORED.
  swap.py selftest | build START      first batches, checks, timing, no training | train START K DEV OUT | maps START OUT DEV NAMES (needs LOCK) | read (needs LOCK)"""
import os, sys, json, math, time, hashlib
sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q, numpy as np, cv2
LB = 'LABS/'; H = f'{LB}/ink0211'; F = Q.F; import importlib.util as _U
STARTS = {**{f'1A{s}': ('1A', s, f'{F}/data/pod_out/l3-rp-1a/out/T3__RP__1A__s{s}') for s in (121, 122, 123)}, **{f'1B{s}': ('1B', s, f'{F}/data/pod_out/l3-rp-1b/out/T3__RP__1B__s{s}') for s in (131, 132, 133)}}
LOOK = {'1A': 'X', '1B': 'Y'}; SCORED = {'1A': 'Y', '1B': 'X'}; ARMS = ('L139', 'LP4', 'NONE', 'MIX'); LOCK = f'{H}/LOCK_SWAP.txt'; NP = 8
md5f = Q.md5f; MD = {h: md5f(f'{H}/looks/LOOK139_{h}_v2.json') for h in 'XY'}; 
def _mod(f, m): p = f'{H}/frozen/{f}'; assert md5f(p) == m, f; q = _U.spec_from_file_location(f[:-3], p); x = _U.module_from_spec(q); q.loader.exec_module(x); return x
I9 = _mod('clearink_v9b.py', 'fb112fe00a7143184fcdc6684ce0b265'); P4T = (f'{H}/frozen/INK9_A.json', '85bafc5f278a0972da806a1c89ca8296')          # lab match's version 9: one module for both looks, brightness and fine detail each with their own edge curve from the table
def paint(K, B, k, look):
    """K outline, B (17, 128, 128) uint8 bare -> painted; look 'X' / 'Y' = 0139's, 'P4' = Paris 4's (side A's table)"""
    f, m = P4T if look == 'P4' else (f'{H}/looks/LOOK139_{look}_v2.json', MD[look]); D = I9.paint(B, K, (I9.signed(K) < 11).astype(np.float32), 8, 1., [int(k), 139], f, m)
    return np.where(B > 0, np.clip(np.rint(B + D), 1, 255), 0).astype(np.uint8)
def world(start):
    cell, s, f = STARTS[start]; R2, px, a2, torch = Q.frozen(); import argparse; a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main'); sp = json.load(open(a.split)); c0 = sp['cells']['0B']; tr = set(sp['cells'][cell]['train']); assert not tr & (set(c0['train']) | set(c0['test']))
    D, TU, W, src, _ = R2.T3.world(a, px, a2, cell, s, sp, False); real = R2.T3.pool('RP', a2, px, D, TU, W, cell, s, src, None); assert set(real.w) <= tr; return R2, px, a2, torch, D, TU, real
class Mix:
    """batch k depends on the start's seed and k only"""
    def __init__(s, start, px, D, TU, real):
        s.cell, s.seed, _ = STARTS[start]; s.px, s.real, s.look = px, real, LOOK[s.cell]; s.h = real.spots[np.array(['_0139_' in real.w[i] for i in real.spots[:, 0]])]; s.o = []
        for i, n in enumerate(real.w):
            u = TU[n]
            if not u: continue
            o = np.argsort(u['iu'], kind='stable'); cut = np.searchsorted(u['iu'][o], np.arange(1, u['n']))
            for j in np.split(u['ii'][o], cut):
                if len(j) < 250: continue
                y, x = np.divmod(j, px.HW); h, w = np.ptp(y) + 1, np.ptp(x) + 1
                if max(h, w) <= 96: m = np.zeros((h, w), bool); m[y - y.min(), x - x.min()] = True; s.o.append((n, m))
        assert len(s.o) >= 40 and len(s.h) >= 200, (len(s.o), len(s.h))
    def pair(s, k, j):
        """-> bare crop, two outlines (full crop), window, augmentation numbers"""
        r = np.random.default_rng([930200, s.seed, k, j]); n = s.px.TR
        for _ in range(400):
            i, y, x = (int(q) for q in s.h[r.integers(len(s.h))]); B = np.array(s.real.v[i][:, y:y + n, x:x + n]); lab = s.real.lab[i][y:y + n, x:x + n]; K = []
            for _ in range(2):
                m = s.o[r.integers(len(s.o))][1]; m = np.rot90(m, r.integers(4)); m = m[:, ::-1] if r.random() < .5 else m; a, b = int(r.integers(0, n - m.shape[0] + 1)), int(r.integers(0, n - m.shape[1] + 1)); z = np.zeros((n, n), bool); z[a:a + m.shape[0], b:b + m.shape[1]] = m; K.append(z)
            far = cv2.distanceTransform((~K[0]).astype(np.uint8), cv2.DIST_L2, 5)
            if (far[K[1]] > 14).all() and all((lab[z] == 0).mean() > .98 for z in K): return B, K, i, r
        raise AssertionError('no pair found')
    def at(s, k):
        X, Y = s.real.at(k); n = s.px.TR; z = np.linspace(-1, 1, s.px.NL, dtype=np.float32)[:, None, None]; O = {a: (np.empty((2 * NP, 17, n, n), np.float32), np.full((2 * NP, n, n), 255, np.uint8)) for a in ('L139', 'LP4', 'NONE')}
        for j in range(NP):
            B, K, i, r = s.pair(k, j); g, o, tl = r.standard_normal(3) * .1; q, f = int(r.integers(4)), r.random() < .5; seed = int(r.integers(2 ** 31)); st = s.real.st[i]
            for a, (XX, YY) in O.items():
                for v in (0, 1):
                    V = B if a == 'NONE' else paint(K[v], B, seed + v, s.look if a == 'L139' else 'P4'); V = (V.astype(np.float32) - st[0]) / st[1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; l = YY[2 * j + v]; l[K[0] | K[1]] = 0
                    if a != 'NONE': l[K[v]] = 1
                    V, l = np.rot90(V, q, axes=(1, 2)), np.rot90(l, q); XX[2 * j + v], YY[2 * j + v] = (V[..., ::-1], l[..., ::-1]) if f else (V, l.copy())
        return np.concatenate([X] + [O[a][0] for a in O]), np.concatenate([Y] + [O[a][1] for a in O])          # 16 shared, then 16 of each arm
SL = {'L139': range(16, 32), 'LP4': range(32, 48), 'NONE': range(48, 64), 'MIX': [*range(16, 24), *range(40, 48)]}; SLOT = {a: list(range(16)) + list(r) for a, r in SL.items()}
def net(start, px, a2, torch): f = STARTS[start][2] + '.pt'; n = px.build_net(a2.NETS['HS']); assert md5f(f) == json.load(open(STARTS[start][2] + '.json'))['weights']; n.load_state_dict(torch.load(f, map_location='cpu')); return n
def loss_of(a, u, y, F_, S):
    ink, bl = (y == 1).float(), (y == 0).float()
    l = F_.binary_cross_entropy_with_logits(u, ink * (1 - S) + (1 - ink) * S, reduction='none'); return .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
def train(start, K, DEV, out):
    K = int(K); os.makedirs(out, exist_ok=True); tag = lambda a: f'{out}/{a}_{start}'
    if all(os.path.exists(tag(a) + '.json') for a in ARMS): print('done already', start); return
    R2, px, a2, torch, D, TU, real = world(start); import torch.nn.functional as F_; mix = Mix(start, px, D, TU, real); print(start, 'outlines', len(mix.o), 'host spots', len(mix.h), flush=True); feed = R2.C.Ahead(mix, int(os.environ.get('HELP', '4')), K)
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.25)
    N, O, tail = {}, {}, {a: [] for a in ARMS}
    for a in ARMS: n = net(start, px, a2, torch).to(DEV); n.train(); [p.requires_grad_(False) for p in n.stem.parameters()]; N[a] = n; O[a] = torch.optim.AdamW(n.body.parameters(), lr=px.LR, weight_decay=px.WD)
    stem = N['NONE'].stem; t0 = time.time(); sums = hashlib.md5()
    for k in range(K):
        X, Y = feed.batch(None); sums.update(np.ascontiguousarray(X[::7]).tobytes()); x, y = torch.from_numpy(np.ascontiguousarray(X)).to(DEV), torch.from_numpy(np.ascontiguousarray(Y)).to(DEV)
        with torch.no_grad(): h = torch.cat([stem(x[j:j + 8, None]) for j in range(0, len(x), 8)])
        for a in ARMS:
            for g in O[a].param_groups: g['lr'] = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
            j = torch.tensor(SLOT[a], device=DEV); l = loss_of(a, N[a].body(h[j]), y[j], F_, px.SMOOTH); O[a].zero_grad(set_to_none=True); l.backward(); O[a].step()
            if k >= int(.9 * K): tail[a].append(l.detach())
        if k % 50 == 49 or k in (0, 9, K - 1): print(start, k + 1, f'{(time.time() - t0) / (k + 1):.2f} s a step', flush=True)
    for a in ARMS:
        torch.save({q: v.cpu() for q, v in N[a].state_dict().items()}, tag(a) + '.pt'); v = float(torch.stack(tail[a]).mean()); assert math.isfinite(v)
        json.dump(dict(arm=a, start=start, K=K, device=DEV, batches=sums.hexdigest(), weights=md5f(tag(a) + '.pt'), code=md5f(os.path.abspath(__file__)), looks=MD, loss=v, sec=time.time() - t0), open(tag(a) + '.json', 'w'), indent=1)
    print('TRAIN DONE', start, f'{time.time() - t0:.0f} s', flush=True)
def windows():
    sys.path.insert(0, f'{H}/code'); import mklook; h, _ = mklook.halves(); c = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']; w = sorted(x for x in c['train'] if '_0139_' in x); assert not set(w) & set(c['test']); return {q: [x for x in w if h[x.split('_')[2]] == q] for q in 'XY'}
def locked():
    t = open(LOCK).read() if os.path.exists(LOCK) else ''; assert '[the judge]' in t and 'SWAP MAY SCORE' in t and md5f(os.path.abspath(__file__)) in t, 'REFUSED: no line of the judge that names this file'
def maps(start, out, DEV, *names):
    """names = arms, or START for the untouched reader"""
    locked(); R2, px, a2, torch = Q.frozen(); A = R2.A; D = A.Data(f'{F}/data/cgen5/pack', 0); os.makedirs(f'{out}/maps', exist_ok=True); names = names or ('START',) + ARMS; cell = STARTS[start][0]; N = {}
    for a in names:
        n = net(start, px, a2, torch)
        if a != 'START': J = json.load(open(f'{out}/{a}_{start}.json')); assert J['weights'] == md5f(f'{out}/{a}_{start}.pt'); n.load_state_dict(torch.load(f'{out}/{a}_{start}.pt', map_location='cpu'))
        N[a] = n.to(DEV).eval()
    c = ((0, 0, 512), (448, 512, 1024))
    for w in windows()[SCORED[cell]]:
        st = px.norm_stats(D, [w], {})[0]; x = np.asarray(D.V(w)); M = {a: np.empty((1024, 1024), np.float32) for a in N}
        with torch.no_grad():
            for y0, ya, yb in c:
                for x0, xa, xb in c:
                    h = N[names[0]].stem(torch.from_numpy(((np.asarray(x[:, y0:y0 + 576, x0:x0 + 576], np.float32) - st[0]) / st[1])[None, None]).to(DEV))
                    for a, n in N.items(): M[a][ya:yb, xa:xb] = torch.sigmoid(n.body(h))[0].float().cpu().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]
        for a in N: np.save(f'{out}/maps/{a}__{start}__{w}.npy', px.smooth(M[a]).astype(np.float16))
    print('MAPS', start, len(windows()[SCORED[cell]]), 'windows', names, flush=True)
def boot(v, u, n=4000):
    k, ix = np.unique(u, return_inverse=True); m = np.array([v[ix == i].mean() for i in range(len(k))]); g = np.random.default_rng(930210); b = m[g.integers(0, len(m), (n, len(m)))].mean(1); return float(m.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))
def tint(v): from scipy import stats; v = np.array(v); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return float(v.mean()), float(v.mean() - h), float(v.mean() + h)
def words(d, null):
    """d[(arm, start)] = {window: AUC}; -> the filed comparisons, one value a place: mean over the starts scored there"""
    W = sorted({w for v in d.values() for w in v}); meta = {w['win']: w for w in json.load(open(f'{F}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; pl, sg = np.array([meta[w]['comp'] for w in W]), np.array([meta[w]['seg'] for w in W]); m = {a: np.array([np.mean([v[w] for (b, s), v in d.items() if b == a and w in v]) for w in W]) for a in {a for a, _ in d}}; o = {'places': len(set(pl)), 'segments': len(set(sg)), 'windows': len(W)}
    for a in m: o[a] = boot(m[a], pl)
    for n, (a, b) in dict(look=('L139', 'LP4'), paint=('L139', 'NONE'), old=('LP4', 'NONE'), mix139=('MIX', 'L139'), mixP4=('MIX', 'LP4'), mix=('MIX', 'NONE'), start=('L139', 'START')).items(): x = m[a] - m[b]; o[n] = dict(by_place=boot(x, pl), by_segment=boot(x, sg), by_start=tint([float(np.mean([d[a, s][w] - d[b, s][w] for w in d[a, s]])) for s in STARTS if (a, s) in d]), each_start={s: float(np.mean([d[a, s][w] - d[b, s][w] for w in d[a, s]])) for s in STARTS if (a, s) in d}, without_segment=[float(min(x[sg != s].mean() for s in set(sg))), float(max(x[sg != s].mean() for s in set(sg)))])
    f = lambda q: 'YES' if min(q['by_place'][1], q['by_segment'][1], q['by_start'][1]) > 0 else 'NO, WORSE' if max(q['by_place'][2], q['by_segment'][2], q['by_start'][2]) < 0 else 'NOT SHOWN'; o['WORDS'] = {'0139 look beats Paris 4 look': f(o['look']), '0139 look beats no paint': f(o['paint'])}; o['null'] = null; return o
def read(out):
    locked(); assert not os.path.exists(f'{H}/out/SWAP.json'), 'read once already'; sys.path.insert(0, f'{LB}/reader0211'); import fixes as X; R2, px, a2, torch = Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); d, dc, nul = {}, {}, []
    for s, (cell, _, _) in STARTS.items():
        for w in windows()[SCORED[cell]]:
            T = np.asarray(D.T(w)); ink, bare = X.truth(T, np.asarray(D.P(w)))
            if ink.sum() < 500 or bare.sum() < 5000: continue
            cl = X.clear(T, ink); mv = X.moved(ink, bare, np.random.default_rng([930220, int(hashlib.md5(w.encode()).hexdigest()[:6], 16)]))
            for a in ('START',) + ARMS:
                y = np.load(f'{out}/maps/{a}__{s}__{w}.npy').astype(np.float32); d.setdefault((a, s), {})[w] = X.auc(y, ink, bare)
                if cl.sum() >= 500: dc.setdefault((a, s), {})[w] = X.auc(y, cl, bare)
                if mv: nul.append(np.mean([X.auc(y, m, bare) for m in mv]))
    r = {'CLEAR LETTERS, they decide': words(dc, [float(np.mean(nul)), len(nul)]), 'all letters, printed beside': words(d, None)}; r['all letters, printed beside']['WORDS (no weight)'] = r['all letters, printed beside'].pop('WORDS'); json.dump(r, open(f'{H}/out/SWAP.json', 'w'), indent=1); print(json.dumps(r, indent=1))
def selftest():
    """made-up AUCs through the filed words: a true gain of .02 -> YES, none -> NOT SHOWN, a loss -> WORSE; false YES rate over 200 empty worlds"""
    M = np.load(f'{LB}/fine/big/FM_clearS.npz')['win'].astype(str); W = {q: [w for w in v if w in set(M)] for q, v in windows().items()}; print('windows with clear letters', {q: len(v) for q, v in W.items()}); g = np.random.default_rng(930230); meta = {w['win']: w for w in json.load(open(f'{F}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}
    def one(gain, sp=.03, ss=.01, luck=.015):
        p = {meta[w]['comp']: g.normal(0, sp) for q in W.values() for w in q}; e = {meta[w]['seg']: g.normal(0, ss) for q in W.values() for w in q}; d = {}
        for s, (c, _, _) in STARTS.items():
            for a in ('START',) + ARMS: r = g.normal(0, luck); d[a, s] = {w: .6 + (gain + p[meta[w]['comp']] + e[meta[w]['seg']] + r if a == 'L139' else 0) + g.normal(0, .01) for w in W[SCORED[c]]}
        return words(d, None)['WORDS']['0139 look beats Paris 4 look']
    for k, n in ((0., 200), (.015, 60), (.025, 60), (-.03, 20)): r = [one(k) for _ in range(n)]; print('true gain', k, {q: round(r.count(q) / n, 3) for q in sorted(set(r))})
def build(start):
    t = time.time(); R2, px, a2, torch, D, TU, real = world(start); mix = Mix(start, px, D, TU, real); print(start, 'outlines', len(mix.o), 'host spots', len(mix.h), 'windows', len({int(i) for i in mix.h[:, 0]}), f'built {time.time() - t:.0f} s'); t = time.time(); n = [mix.at(k) for k in range(3)]; print(f'{(time.time() - t) / 3:.2f} s a batch'); X, Y = n[0]
    assert np.array_equal(mix.at(1)[0], n[1][0]) and X.shape == (64, 17, 128, 128) and np.isfinite(X).all(); a, b, c = (slice(16, 32), slice(32, 48), slice(48, 64)); assert np.array_equal(Y[a], Y[b]) and not (Y[c] == 1).any() and np.array_equal(Y[a] == 255, Y[c] == 255)
    for q in range(16, 32): L1 = Y[q] == 1; o = Y[q] == 0; e1, e2 = X[q] - X[q + 32], X[q + 16] - X[q + 32]; print('crop', q, 'ink px', L1.sum(), 'other place', o.sum(), '| change in ink, layers 5-7 / 9-12: 0139', e1[5:8][:, L1].mean().round(3), e1[9:13][:, L1].mean().round(3), 'P4', e2[5:8][:, L1].mean().round(3), e2[9:13][:, L1].mean().round(3), '| in the other place', e1[:, o].any(), e2[:, o].any()) if q < 24 else None
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(build=lambda: build(*a), train=lambda: train(*a), maps=lambda: maps(*a), read=lambda: read(*a), selftest=selftest, windows=lambda: print({k: len(v) for k, v in windows().items()}))[c]()
