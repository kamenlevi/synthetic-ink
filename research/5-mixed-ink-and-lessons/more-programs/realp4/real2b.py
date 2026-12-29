"""real2.py (lab realp4): REAL2 = today's letters + REAL1's 0139 letters + Paris 4's real letters in doses, a fixed part of every batch. Real letters only.
  train P4PACK NEW|- OUT K START[,START] ARM ..   all arms side by side on one card -> OUT/T3__<ARM>__0B__s<START>.pt / .json. REAL_MINUTES = time allowed; if it runs short, arms leave from the END of the given list
  test                                            self-checks on made-up Paris 4 windows; no scored letter, no score
ARMS: P<16ths of the listed Paris 4 windows>[L][D|H]: P1, P4, P16 = nested doses; L = Paris 4 through the 0211-like filter; D / H = the 10 M / 107 M reader (kill2.py's, unchanged) on top of today's net, both from scratch. P0 = no Paris 4.
Pools, crops, loss and learning rate are REAL1's and the painter lab's (real1.py, md5 pinned). NEW THINGS: the fixed half (in REAL1 the share follows the number of letters, so a big Paris 4 stock would push 0211's own kind of scan out of the batch); the filter on the graphics card; the bigger reader.
TRAINING ONLY. Nothing here opens a scored letter, a closed list or 0211."""
import sys, os, re
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = 'LABS/'; sys.path[:0] = [f'{LB}/scale128/code', HERE]
import real1 as R, real1s as RS; import json, math, time, hashlib, resource, numpy as np
Q, stop, md5f = R.Q, R.stop, R.md5f; PINS = {R.__file__: '2e47740436e6102031794438a4e55095', RS.__file__: 'a425b63e11812adc3da5fd8b13ad2a63'}; SHARE = dict(letters=(0., 2 / 3, 2 / 3), bare=.5);          # Paris 4's part of the faint, middle and strong letters and of the bare crops. No faint ones: the test page leaves clear marks only. With the painter lab's mix (45 / 35 / 20 %) that is 37 % of all letter crops
K2 = f'{LB}/scale128/code/kill2.py', '266d6216587142d81d82596892035447'
def arm(a): m = re.fullmatch(r'P(\d+)(L?)([DH]?)', a) or stop(f'arm {a}'); d = int(m[1]); d in (0, 1, 2, 4, 8, 16) and (d or not m[2]) or stop(f'arm {a}'); return d, bool(m[2]), m[3]
class P4:
    """p4pack.py's pack: scans stored y, x, layer; read as layer, y, x"""
    def __init__(s, d): J = json.load(open(f'{d}/MANIFEST_V5.json'))['windows']; st = json.load(open(f'{d}/STORES.json'))['stores']; s.q = {w['win']: w for w in J}; s.names = [w['win'] for w in sorted(J, key=lambda w: w['rank'])]; s.row = {n: st[n][1] for n in s.names}; s.a = {k: np.load(f'{d}/{k}_0.npy', mmap_mode='r') for k in ('svt', 't', 'pap')}; all(w['sample'] == 'PHercParis4' for w in J) or stop('not Paris 4'); F = json.load(open(f'{d}/FETCHED.json')); s.listed = F['listed']; s.reached = F.get('looked_at', s.listed) - sum(r['why'].startswith('LOST') for r in F.get('windows', []))
    def V(s, n): return s.a['svt'][s.row[n]].transpose(2, 0, 1)
    def T(s, n): return np.asarray(s.a['t'][s.row[n]])
    def P(s, n): return np.unpackbits(s.a['pap'][s.row[n]], axis=-1).astype(bool)
def dose(Z, d): return [n for n in Z.names if Z.q[n]['rank'] < Z.listed * d / 16]          # by the place in the filed list, so every machine's doses are the same windows even if one lost some; each dose lies inside the next one
class Half(R.Stream):
    """REAL1's stream with fixed shares: SHARE says what part of each strength and of the bare crops comes from the last pool; the others share the rest by their numbers"""
    def __init__(s, pools, seed, px, C, last=SHARE):
        super().__init__(pools, seed, px, C)
        if last is None: return
        f = lambda n, q: np.concatenate([n[:-1] / np.maximum(n[:-1].sum(0), 1) * (1 - q), q[None]]); n = s.n.astype(float); q = np.array(last['letters'], float); (n[:-1].sum(0) > 0).all() and (n[-1][q > 0] > 0).all() or stop(f'a strength class is empty on one side: {s.n.tolist()}'); s.cb = np.cumsum(f(n, q), 0); s.cs = np.cumsum(f(np.array([len(p.spots) for p in pools], float)[:, None], np.array([last['bare']], float))[:, 0])
def look(V, torch, a=1., c=2.):
    """p4pack.look on a batch of crops, uint8 -> uint8"""
    F = torch.nn.functional; g = lambda sd, r: (lambda w: w / w.sum())(torch.exp(-torch.arange(-r, r + 1, device=V.device, dtype=torch.float32) ** 2 / (2 * sd * sd))); B, N, H, W = V.shape; x = V.float().reshape(B * N, 1, H, W)
    def xy(x, sd, r): w = g(sd, r); x = F.pad(x, (r, r, r, r), mode='reflect'); return F.conv2d(F.conv2d(x, w.view(1, 1, -1, 1)), w.view(1, 1, 1, -1))
    y = xy(x, a, 4).reshape(B, N, H * W); r = 4; i = torch.arange(-r, N + r, device=V.device); i = torch.where(i < 0, -i - 1, i); i = torch.where(i >= N, 2 * N - 1 - i, i); y = F.conv1d(y[:, i].transpose(1, 2).reshape(-1, 1, N + 2 * r), g(a, r).view(1, 1, -1)).reshape(B, H * W, N).transpose(1, 2).reshape(B * N, 1, H, W); y = y + c * (y - xy(y, 1.2, 5)); return y.round().clamp(0, 255).to(torch.uint8).reshape(B, N, H, W)
def looked(p, D):
    """the same pool; its scale is the filtered scan's, stored negative as the sign that these crops go through the filter"""
    o = R.Pool.__new__(R.Pool); o.__dict__.update(p.__dict__); z = np.array([D.q[n]['look_st'] for n in p.w], np.float32); o.st = np.stack([z[:, 0], -z[:, 1]], 1); return o
def ready(V, L, A, torch):
    m = A[:, 1] < 0
    if m.any(): V = V.clone(); V[m] = look(V[m], torch); A = A.clone(); A[:, 1] = A[:, 1].abs()
    return R.finish(V, L, A, torch)
def reader(px, a2, seed, big, torch):
    torch.manual_seed(seed); n = px.build_net(a2.NETS['HS'])
    if not big: return n, torch.optim.AdamW(n.parameters(), lr=px.LR, weight_decay=px.WD), None
    md5f(K2[0]) == K2[1] or stop('kill2.py'); import kill2 as KB, study64; study64.on(); n = KB.grow(n, big, seed)
    def opt(n):
        g = KB.optim(n, px).param_groups[1:]; own = {id(p) for q in g for p in q['params']}; return torch.optim.AdamW([dict(params=[p for p in n.parameters() if id(p) not in own], lr0=px.LR, warm=px.WARM, weight_decay=px.WD)] + [dict(params=q['params'], lr0=q['lr0'], warm=q['warm'], weight_decay=q['weight_decay'], betas=q['betas']) for q in g], lr=px.LR)
    return n, opt, KB.out
def step(n, o, x, y, k, K, px, torch, out=None):
    """R.step for today's net; the same lines with a rate per group and big1.py's limit on the added part's gradient for the bigger one"""
    if out is None: return R.step(n, o, x, y, k, K, px)
    F = torch.nn.functional
    for g in o.param_groups: g['lr'] = g['lr0'] * (min(1, (k + 1) / g['warm']) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
    u = out(n, x); ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(u, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1); o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(n.addon.parameters(), 1.); o.step(); return loss
def leaving(arms, live, need, left, w):
    """which arms go when need minutes are left to train and only left are there: from the end of the list, but never the first two, which carry the word. Second answer: even those two can't finish (1.5 minutes of grace)"""
    go, live = [], list(live)
    while need > left and set(live) - set(arms[:2]): a = next(a for a in reversed(arms) if a in live and a not in arms[:2]); need *= 1 - w(a) / sum(map(w, live)); live.remove(a); go.append(a)
    return go, need > left + 1.5
def train(p4, new, out, K, starts, *arms, base=None):
    K = int(K); starts = [int(s) for s in str(starts).split(',')]; set(starts) <= set(R.STARTS) or stop('start'); A_ = {a: arm(a) for a in arms}; len(A_) == len(arms) > 0 or stop('arms'); t0 = time.time(); DEV = os.environ.get('DEV', 'cuda'); H = int(os.environ.get('HELP', '8')); lim = float(os.environ.get('REAL_MINUTES', 1e9)); [md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in PINS.items()]; [md5f(f) == m or stop(os.path.basename(f)) for f, m in R.PINS.items()]; Q.pins(); R2, px, a2, torch = Q.frozen(); C = R2.C; U = px.us(); os.makedirs(out, exist_ok=True); say = lambda *x: print(f'{time.time() - t0:5.0f}s', *x, flush=True)
    any(os.path.exists(f'{out}/T3__{a}__0B__s{s}.pt') for a in arms for s in starts) and stop('there already'); D, tr, src = R.pack0(a2, px, R2) if base is None else base; side = [R.Pool(D, px, U, tr, src, H)]; seen = {(D.q[n]['seg'], D.q[n]['y0'], D.q[n]['x0']) for n in D.names}
    if new != '-': N = R2.A.Data(new, 0); seen & {(N.q[n]['seg'], N.q[n]['y0'], N.q[n]['x0']) for n in N.names} and stop('a window of the pack is in the new set too'); side.append(R.Pool(N, px, U, N.names, None, H))
    Z = P4(p4); full = R.Pool(Z, px, U, Z.names, None, H); PL = {}
    for d in sorted({v[0] for v in A_.values()} - {0}): PL[d, False] = full.part(dose(Z, d)); PL[d, True] = looked(PL[d, False], Z)
    Z.reached >= .98 * Z.listed or stop(f'only {Z.reached} of {Z.listed} listed windows were fetched: a dose would shrink without a word'); say('DOSES', {d: f'{len(dose(Z, d))} of {round(Z.listed * d / 16)} listed windows' for d in sorted({v[0] for v in A_.values()} - {0})}); info = {str(k): dict(windows=len({i for L in p.ink for i, _ in L}), letters=[len(L) for L in p.ink], bare_spots=len(p.spots)) for k, p in [('now', side[0])] + [('new', q) for q in side[1:]] + [(f'P{d}', p) for (d, l), p in PL.items() if not l]}; say('POOLS', json.dumps(info)); jobs = [(a, s) for s in starts for a in arms]; ts = {s: R2.M.ts('0B', s) for s in starts}
    z = R.Ahead([Half(side + ([PL[A_[a][0], A_[a][1]]] if A_[a][0] else []), ts[s], px, C, SHARE if A_[a][0] else None) for a, s in jobs], H, K); n_, o_, f_, tail, curve, gone = {}, {}, {}, {}, {}, {}
    for j in jobs: n, o, f = reader(px, a2, ts[j[1]], A_[j[0]][2], torch); n = n.to(DEV).train(); o = o(n) if f else torch.optim.AdamW(n.parameters(), lr=px.LR, weight_decay=px.WD); n_[j], o_[j], f_[j], tail[j], curve[j] = n, o, f, [], []
    say('TRAINING', {f'{a} {s}': sum(p.numel() for p in n_[a, s].parameters()) for a, s in jobs}); t1 = mark = time.time(); last = 0; sums = {j: hashlib.md5() for j in jobs}
    for k in range(K):
        V, L, A = z.batch(); LAST = {j: tuple(q[i].copy() for q in (V, L, A)) for i, j in enumerate(jobs)} if k == K - 1 else {}; [sums[j].update(V[i, :, 8].tobytes()) for i, j in enumerate(jobs) if k < 200]; live = [i for i, j in enumerate(jobs) if j not in gone]; X = [torch.from_numpy(q[live]) for q in (V, L, A)]; X = [q.pin_memory().to(DEV, non_blocking=True) if DEV == 'cuda' else q.to(DEV) for q in X]
        for i, w in enumerate(live):
            j = jobs[w]; x, y = ready(X[0][i], X[1][i], X[2][i], torch); loss = step(n_[j], o_[j], x, y, k, K, px, torch, f_[j])
            if k >= int(.9 * K): tail[j].append(loss.detach())
            if k % 200 == 199 or k == K - 1: curve[j].append([k + 1, float(loss.detach())]); math.isfinite(curve[j][-1][1]) or stop(f'loss of {j} is not finite')
        if k in (39, 79, 159, 319) or k % 1000 == 999 or k == K - 1:
            DEV == 'cuda' and torch.cuda.synchronize(); now = time.time(); sec = (now - mark) / (k + 1 - last); mark, last = now, k + 1; need, left = sec * (K - k - 1) / 60, lim - (now - t0) / 60; say(f'step {k + 1}: {sec:.3f} s a step, {need:.0f} min to go, {left:.0f} left', {f'{a} {s}': round(curve[a, s][-1][1], 3) for a, s in jobs if curve[a, s] and (a, s) not in gone}, f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if DEV == 'cuda' else '')
            if k >= 999 and k < K - 1:
                out_, slow = leaving(arms, [a for a in arms if any(j[0] == a and j not in gone for j in jobs)], need, left, lambda a: dict(D=1.8, H=3.2).get(A_[a][2], 1))          # weights: lab scale128's timings of tonight, scaled to 16 crops
                for a in out_: [gone.setdefault(j, f'time at step {k + 1}') for j in jobs if j[0] == a]; say('ARM LEAVES:', a, '(time)')
                [(n_.pop(j, None), o_.pop(j, None)) for j in gone]
                if slow: say(f'SLOW MACHINE: only {arms[:2]} are left and cannot finish in {left:.0f} min; stopped before more money is spent'); sys.exit(19)
    for a, s in jobs:
        if (a, s) in gone: continue
        f = f'{out}/T3__{a}__0B__s{s}'; torch.save({q: v.cpu() for q, v in n_[a, s].state_dict().items()}, f + '.pt'); hole = None
        if A_[a][2]: import study64; hole = study64.gap(n_[a, s], f_[a, s], study64.blanked(*LAST[a, s], ready), DEV); say('BLANKS', a, s, f'card against processor {hole:.1e} (bar 1e-3)', 'OK' if hole <= 1e-3 else 'TOO LARGE')
        json.dump(dict(arm=a, blank_gap=hole, sum64=bool(A_[a][2]), cell='0B', seed=s, net='HS' + dict(D=' + 10 M', H=' + 107 M').get(A_[a][2], ''), steps=K, share=SHARE if A_[a][0] else 0, look=A_[a][1], pools=info, new=new != '-', labels=dict(moved_px={k: list(v) for k, v in RS.MOVE.items()}, code=md5f(RS.__file__)), train_loss=float(torch.stack(tail[a, s]).mean()), curve=curve[a, s], first_200=sums[a, s].hexdigest(), weights=md5f(f + '.pt'), code=md5f(os.path.abspath(__file__)), p4=md5f(f'{p4}/MANIFEST_V5.json'), device=DEV, torch=torch.__version__, left_out={f'{q[0]}_{q[1]}': v for q, v in gone.items()}, sec=time.time() - t1), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    say('TRAIN DONE', f'{(time.time() - t1) / 60:.1f} min', {f'{a} {s}': round(float(torch.stack(tail[a, s]).mean()), 4) for a, s in jobs if (a, s) not in gone}, 'left out', sorted({a for a, _ in gone}))
def test(part='all'):
    import tempfile, shutil, types, p4pack as PK; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); t0 = time.time(); R2, px, a2, torch = Q.frozen(); torch.set_num_threads(2); C = R2.C; U = px.us(); g = np.random.default_rng(1)
    K = f'{Q.P4D}/kits/kit_P4B'; M = json.load(open(f'{K}/MANIFEST_V5.json'))['windows'][:2]; ST = json.load(open(f'{K}/STORES.json'))['stores']; sv, t, pap = (np.load(f'{K}/{k}_0.npy', mmap_mode='r') for k in ('sv', 't', 'pap')); r = [ST[w['win']][1] for w in M]; tmp = tempfile.mkdtemp(dir=os.environ.get('TMPD')); p4 = f'{tmp}/p4'; os.makedirs(p4)          # four of today's own Paris 4 training windows, written as p4pack.py writes them
    np.save(f'{p4}/svt_0.npy', np.stack([sv[i].transpose(1, 2, 0) for i in r])); np.save(f'{p4}/t_0.npy', np.stack([t[i] for i in r])); np.save(f'{p4}/pap_0.npy', np.stack([pap[i] for i in r])); W = []
    for k, (w, i) in enumerate(zip(M, r)): l = PK.look(np.asarray(sv[i][:, 320:704, 320:704]))[:, ::8, ::8][:, np.unpackbits(pap[i], axis=-1).astype(bool)[320:704:8, 320:704:8]]; a, m, b = np.percentile(l, [25, 50, 75]); W.append(dict(win=w['win'], seg=w['seg'], y0=w['y0'], x0=w['x0'], sample='PHercParis4', rank=k, look_st=[float(m), float(max(b - a, 1))]))
    json.dump(dict(windows=W), open(f'{p4}/MANIFEST_V5.json', 'w')); json.dump(dict(stores={w['win']: ['0', k] for k, w in enumerate(W)}), open(f'{p4}/STORES.json', 'w')); json.dump(dict(listed=64), open(f'{p4}/FETCHED.json', 'w'))
    Z = P4(p4); full = R.Pool(Z, px, U, Z.names, None); DK = R2.A.Data(K, 0, {w['win'] for w in M}); ref = R.Pool(DK, px, U, Z.names, None); say("my way of storing gives the same pool as the painter lab's kit: labels, scale, letters, bare spots", np.array_equal(full.lab, ref.lab) and np.array_equal(full.st, ref.st) and [len(q) for q in full.ink] == [len(q) for q in ref.ink] and np.array_equal(full.spots, ref.spots)); print('   letters', [len(q) for q in full.ink])
    c = np.asarray(Z.V(Z.names[0]))[:, 300:428, 500:628]; w = PK.look(np.asarray(Z.V(Z.names[0])[:, 260:468, 460:668]))[:, 40:168, 40:168]; v = look(torch.from_numpy(c.copy())[None], torch)[0].numpy(); q = np.abs(v.astype(int) - w.astype(int)); say(f'the filter on a crop = the filter on the whole window, 10 px off the border (largest gap {q[:, 10:-10, 10:-10].max()} grey, there differing {(q[:, 10:-10, 10:-10] > 0).mean():.4f}; border {q.max()})', q[:, 10:-10, 10:-10].max() <= 1)
    D, tr, src = R.pack0(a2, px, R2); n = [w for w in tr if w in set(src)][:3]; E = R2.A.Data(f'{Q.F}/data/cgen5/pack', 0, set(n)); now = R.Pool(E, px, U, E.names, None); P = [now, looked(full, Z)]; s = Half(P, 1, px, C); V, L, A = np.zeros((16, 17, 128, 128), np.uint8), np.zeros((16, 128, 128), np.uint8), np.zeros((16, 7), np.float32); cnt = np.zeros(2)
    for k in range(60): s.at(k, V, L, A); cnt += [(A[:8, 1] < 0).sum(), (A[8:, 1] < 0).sum()]
    say(f'37 % of the letters and half of the bare crops are Paris 4: {(cnt / 480).round(2).tolist()}', (abs(cnt / 480 - [.367, .5]) < .08).all()); x, y = ready(*(torch.from_numpy(q) for q in (V, L, A)), torch); m = A[:, 1] < 0; say(f'crops have the same scale with and without the filter (spread {float(x[m].std()):.2f} / {float(x[~m].std()):.2f})', .5 < float(x[m].std()) / float(x[~m].std()) < 2); x2, _ = R.finish(*(torch.from_numpy(q)[~m] for q in (V, L, A)), torch); say('crops without the filter are untouched', torch.equal(x[~m], x2))
    say('doses lie inside each other', [len(dose(types.SimpleNamespace(names=list(range(64)), q={i: dict(rank=i) for i in range(64)}, listed=64), d)) for d in (1, 4, 16)] == [4, 16, 64]); n, o, f = reader(px, a2, 7, 'D', torch); m0, _, _ = reader(px, a2, 7, '', torch); u = x[:1, :, 32:96, 32:96]; o = o(n); say('the bigger reader starts exactly as today\'s net and has 10 M more weights; every weight is in one group', torch.equal(f(n, u), m0(u)) and 9e6 < sum(p.numel() for p in n.parameters()) - sum(p.numel() for p in m0.parameters()) < 12e6 and sum(len(q['params']) for q in o.param_groups) == len(list(n.parameters())))
    import big1 as B1; md5f(B1.__file__) == '5b00b19cee6e0f33ff8b5194cbc0e092' or stop('big1.py'); q1, q2 = reader(px, a2, 7, 'D', torch), B1.reader(px, a2, 7, 'D', torch); n1, o1 = q1[0], q1[1](q1[0]); o2 = B1.optim(q2, px, torch); X1, Y1 = torch.cat([u, x[8:9, :, 32:96, 32:96]]), torch.cat([y[:1, 32:96, 32:96], y[8:9, 32:96, 32:96]]); l1 = [float(step(n1, o1, X1, Y1, k, 6, px, torch, q1[2]).detach()) for k in range(2)]; l2 = [float(B1.step(q2, o2, X1, Y1, k, 6, px, torch).detach()) for k in range(2)]; say("the bigger reader's steps are big1.py's, weight for weight", l1 == l2 and all(torch.equal(a, b) for a, b in zip(n1.state_dict().values(), q2.state_dict().values()))); del q1, q2, n1, o1, o2
    a9 = next(w for w in tr if D.q[w]['sample'] == 'PHerc0139'); a8 = next(w for w in tr if D.q[w]['sample'] == 'PHerc0814'); say('the labels of 0139 and 0814 are moved 9 px up and left, Paris 4 stays', all(np.array_equal(D.T(w), RS.moved(np.asarray(D.plain(w)), D.P(w), 9, 9)) and not np.array_equal(D.T(w), D.plain(w)) for w in (a9, a8)) and np.array_equal(Z.T(Z.names[0]), np.asarray(t[r[0]])))
    O5, w5 = ['P0', 'P16', 'P1', 'P16D', 'P16H'], lambda a: dict(D=1.8, H=3.2).get(a[-1], 1); say('arms leave from the end, P0 and P16 never; if those two cannot finish, the machine stops', leaving(O5, O5, 79, 80, w5) == ([], False) and leaving(O5, O5, 100, 80, w5) == (['P16H'], False) and leaving(O5, O5, 100, 45, w5) == (['P16H', 'P16D'], False) and leaving(O5, O5, 100, 26, w5) == (['P16H', 'P16D', 'P1'], False) and leaving(O5, O5, 100, 10, w5) == (['P16H', 'P16D', 'P1'], True) and leaving(O5, O5[:2], 50, 40, w5) == ([], True))
    b0 = [p.clone() for p in n.parameters()]; [step(n, o, torch.cat([u, x[8:9, :, 32:96, 32:96]]), torch.cat([y[:1, 32:96, 32:96], y[8:9, 32:96, 32:96]]), k, 6, px, torch, f) for k in range(2)]; say('two steps move both parts', any(not torch.equal(a, b) for (nm, a), b in zip(n.named_parameters(), b0) if nm.startswith('addon')) and any(not torch.equal(a, b) for (nm, a), b in zip(n.named_parameters(), b0) if not nm.startswith('addon'))); shutil.rmtree(tmp); mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; print(f'{sum(ok)} of {len(ok)} PASS, {time.time() - t0:.0f} s, peak {mb:.0f} MB'); sys.exit(not all(ok))
if __name__ == '__main__': dict(train=train, test=test)[sys.argv[1]](*sys.argv[2:])
