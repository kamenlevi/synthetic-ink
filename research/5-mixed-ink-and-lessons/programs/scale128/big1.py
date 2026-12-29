"""big1.py (lab scale128): the test page. Does a much BIGGER READER get more out of the very same REAL letters? REAL1's reader RALLP once more, crop for crop, with lab scale128's 10 M or 107 M part added to today's net, everything from scratch.
  fetch LIST LIST_MD5 OUT           real1.py's own, unchanged
  train NEW OUT K START D [H]       one or both sizes on one card -> OUT/T3__RALLP_<size>__0B__s<START>.pt / .json, and the weights at half the steps as OUT/HALF__RALLP_<size>__0B__s<START>.pt. REAL_MINUTES = time allowed; if two sizes run and time is short, H leaves
  test                              self-checks on today's own windows: same crops as real1.py, the big part adds nothing at the start, both learn; no download, no scored letter, no score
Windows, pools, crops, order, turns, jitter, loss, steps and today's part's learning rate: real1.py's (md5 pinned, imported). The added part and its learning rates: kill2.py's (md5 pinned, imported), with one difference: there it grew on a finished reader whose first layer stood still; here nothing is finished, so today's part learns as a whole.
TRAINING ONLY. Nothing here opens a scored letter, a closed list or 0211."""
import sys, os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS', str(2 ** 33)); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real1 as R, kill2 as KB; import json, math, time, hashlib, numpy as np
Q, stop, md5f = R.Q, R.stop, R.md5f; PINS = {R.__file__: '2e47740436e6102031794438a4e55095', KB.__file__: '266d6216587142d81d82596892035447', KB.W.__file__: '8dd8ee53d0cd163c0413d6831227500a', KB.DA.__file__: '965ef2d59625037767eef631569f12b9'}; SIZES = dict(D='10 M', H='107 M'); FEED = R.ARMS['RALLP']
if os.environ.get('POD_DRY'): KB.NET['H'] = lambda: KB.Reader(48, 2)          # only on the Mac's own dry run of the machine script (POD_DRY names its folder): a small stand-in, because the real size needs 6 GB; no rented machine sets it
def reader(px, a2, seed, kind, torch):
    """today's net from the very seed REAL1 uses (kind None = REAL1's reader), then the added part, which gives exactly zero before its first step"""
    torch.manual_seed(seed); n = px.build_net(a2.NETS['HS']); return KB.grow(n, kind, seed)
def optim(n, px, torch):
    if not hasattr(n, 'addon'): return torch.optim.AdamW(n.parameters(), lr=px.LR, weight_decay=px.WD)          # REAL1's own line
    g = KB.optim(n, px).param_groups[1:]; big = {id(p) for q in g for p in q['params']}; big == {id(p) for p in n.addon.parameters()} or stop('a weight of the big part has no learning rate'); return torch.optim.AdamW([dict(params=[p for p in n.parameters() if id(p) not in big], lr0=px.LR, warm=px.WARM, weight_decay=px.WD)] + [dict(params=q['params'], lr0=q['lr0'], warm=q['warm'], weight_decay=q['weight_decay'], betas=q['betas']) for q in g], lr=px.LR)
def step(n, o, x, y, k, K, px, torch):
    """real1.step's lines, with a learning rate for each group and kill2.py's limit on the added part's gradient"""
    if not hasattr(n, 'addon'): return R.step(n, o, x, y, k, K, px)
    F = torch.nn.functional
    for g in o.param_groups: g['lr'] = g['lr0'] * (min(1, (k + 1) / g['warm']) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
    u = KB.out(n, x); ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(u, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1); o.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(n.addon.parameters(), 1.); o.step(); return loss
def cmd_train(new, out, K, start, *kinds, base=None):
    """real1.cmd_train for one start; changed only where a line says so"""
    K, s = int(K), int(start); s in R.STARTS and kinds and set(kinds) <= set(SIZES) or stop('start or size'); t0 = time.time(); DEV = os.environ.get('DEV', 'cuda'); H = int(os.environ.get('HELP', '8')); lim = float(os.environ.get('REAL_MINUTES', 1e9)); say = lambda *x: print(f'{time.time() - t0:5.0f}s', *x, flush=True)
    [md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in {**PINS, **R.PINS}.items()]; Q.pins(); R2, px, a2, torch = Q.frozen(); C = R2.C; U = px.us(); os.makedirs(out, exist_ok=True); name = lambda a: f'{out}/T3__RALLP_{a}__0B__s{s}'; half = lambda a: f'{out}/HALF__RALLP_{a}__0B__s{s}.pt'; any(os.path.exists(name(a) + '.pt') for a in kinds) and stop('there already')
    if base is None:
        D, tr, src = R.pack0(a2, px, R2); N = R2.A.Data(new, 0); KP = f'{Q.P4D}/kits/kit_P4B'; {(D.q[n]['seg'], D.q[n]['y0'], D.q[n]['x0']) for n in tr} & {(N.q[n]['seg'], N.q[n]['y0'], N.q[n]['x0']) for n in N.names} and stop("one of today's training windows is in the new set too"); DP = R2.A.Data(KP, 0); json.load(open(f'{KP}/KIT_P4.json'))['test_windows_in_kit'] == 0 or stop('kit_P4B')
        pools = dict(now=R.Pool(D, px, U, tr, src, H), new=R.Pool(N, px, U, N.names, None, H), p4=R.Pool(DP, px, U, DP.names, None, H)); fetched = md5f(f'{new}/FETCHED.json')
    else: pools, fetched = base, 'test'
    info = {k: dict(windows_with_letters=len({i for L in p.ink for i, _ in L}), letters=[len(L) for L in p.ink], bare_spots=len(p.spots)) for k, p in pools.items()}; say('POOLS', json.dumps(info)); ts = R2.M.ts('0B', s); z = R.Ahead([R.Stream([pools[q] for q in FEED if q in pools], ts, px, C)], H, K)          # one stream for all sizes: they see the same crops at the same step
    n_ = {a: reader(px, a2, ts, a, torch).to(DEV).train() for a in kinds}; o_ = {a: optim(n_[a], px, torch) for a in kinds}; tail, curve, gone = {a: [] for a in kinds}, {a: [] for a in kinds}, {}; say('TRAINING', {a: KB.size(n_[a]) for a in kinds}); t1 = mark = time.time(); last = 0; first = hashlib.md5(); torch.use_deterministic_algorithms(False); left = lambda: lim - (time.time() - t0) / 60; cost = dict(D=1., H=1.75)          # the two sizes' share of the time (.085 and .150 s a step)
    for k in range(K):
        V, L, A = z.batch(); k < 200 and first.update(V[0, :, 8].tobytes()); X = [torch.from_numpy(q[0]) for q in (V, L, A)]; X = [q.pin_memory().to(DEV, non_blocking=True) if DEV == 'cuda' else q.to(DEV) for q in X]; x, y = R.finish(*X, torch)
        for a in [a for a in kinds if a not in gone]:
            loss = step(n_[a], o_[a], x, y, k, K, px, torch)
            if k >= int(.9 * K): tail[a].append(loss.detach())
            if k % 200 == 199 or k == K - 1: curve[a].append([k + 1, float(loss.detach())]); math.isfinite(curve[a][-1][1]) or stop(f'loss of {a} is not finite')
        if k + 1 == K // 2: [torch.save({q: v.cpu() for q, v in n_[a].state_dict().items()}, half(a)) for a in n_]          # the judge 04:23:35: a miss must be told from too little training
        if k in (39, 79, 159, 319) or k % 1000 == 999 or k == K - 1:
            DEV == 'cuda' and torch.cuda.synchronize(); now = time.time(); sec = (now - mark) / (k + 1 - last); mark, last = now, k + 1; need = sec * (K - k - 1) / 60; say(f'step {k + 1}: {sec:.3f} s a step, {need:.0f} min to go, {left():.0f} left', {a: round(curve[a][-1][1], 3) for a in kinds if curve[a] and a not in gone}, f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if DEV == 'cuda' else '')
            if k == 319 and need > left() and len(n_) == 1 and lim < 1e9: say(f'SLOW MACHINE: {need:.0f} min needed, {left():.0f} left; stopped before the money is spent'); sys.exit(19)          # the machine script reports SLOW_HOST
            if k >= 319 and need > left() and 'H' in n_ and len(n_) > 1: gone['H'] = f'time at step {k + 1}'; n_.pop('H'); o_.pop('H'); say('SIZE LEAVES: 107 M (time)')          # REAL1's rule, but judged from step 320 on, not from 80
    for a in n_: f = name(a); torch.save({q: v.cpu() for q, v in n_[a].state_dict().items()}, f + '.pt'); json.dump(dict(arm=f'RALLP_{a}', cell='0B', seed=s, net=f'HS + {SIZES[a]}', steps=K, pools={q: info[q] for q in FEED if q in info}, train_loss=float(torch.stack(tail[a]).mean()), curve=curve[a], first_200=first.hexdigest(), weights=md5f(f + '.pt'), half=dict(step=K // 2, file=os.path.basename(half(a)), weights=md5f(half(a))), size=KB.size(n_[a]), code=md5f(os.path.abspath(__file__)), fetched=fetched, device=DEV, torch=torch.__version__, precision=R2.stem3.precision(), left_out=gone, sec=time.time() - t1), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    say('TRAIN DONE', f'{(time.time() - t1) / 60:.0f} min', {a: round(float(torch.stack(tail[a]).mean()), 4) for a in n_}, 'left out', sorted(gone)); return n_, first.hexdigest()
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); os.environ.update(DEV='cpu', HELP='2'); [md5f(f) == m or stop(os.path.basename(f)) for f, m in {**PINS, **R.PINS}.items()]; Q.pins(); R2, px, a2, torch = Q.frozen(); U = px.us(); D, tr, src = R.pack0(a2, px, R2); some = [w for w in tr if w in set(src)][:4]; E = R2.A.Data(f'{Q.F}/data/cgen5/pack', 0, set(some)); P = R.Pool(E, px, U, E.names, some); ts = R2.M.ts('0B', 511); x = torch.randn(2, 17, 128, 128)
    a0, d0, h0 = (reader(px, a2, ts, k, torch).eval() for k in (None, 'D', 'H'))
    with torch.no_grad(): u = a0(x); say('before its first step each size answers exactly as REAL1\'s reader of the same start', torch.equal(u, KB.out(d0, x)) and torch.equal(u, KB.out(h0, x)))
    say(f'sizes {KB.size(a0):,}, {KB.size(d0):,}, {KB.size(h0):,}', KB.size(d0) > 1e7 and KB.size(h0) > 1e8); say('every weight has one learning rate', all(sum(p.numel() for g in optim(n, px, torch).param_groups for p in g['params']) == KB.size(n) for n in (a0, d0, h0))); del h0, d0; KB.NET['D'] = lambda: KB.Reader(48, 2); d0 = reader(px, a2, ts, 'D', torch)          # from here a small stand-in with the same parts: the real sizes need 6 GB and more on this Mac; on a rented 4090 they trained tonight (kill test)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        n, f = cmd_train(None, d, 6, 511, 'D', base=dict(now=P)); z = R.Ahead([R.Stream([P], ts, px, R2.C)], 1, 6); m = hashlib.md5(); [m.update(z.batch()[0][0, :, 8].tobytes()) for _ in range(6)]; say('the crops are real1.py\'s, in its order', m.hexdigest() == f); w = torch.load(f'{d}/T3__RALLP_D__0B__s511.pt', weights_only=True); q = reader(px, a2, 1, 'D', torch); q.load_state_dict(w); q.eval(); g = n['D'].eval()
        with torch.no_grad(): say('the saved file gives the trained reader back', torch.equal(KB.out(q, x), KB.out(g, x)))
        with torch.no_grad(): v = torch.load(f'{d}/HALF__RALLP_D__0B__s511.pt', weights_only=True); q.load_state_dict(v); say('the weights at half the steps are saved, load, and are not those of the end', not torch.equal(KB.out(q, x), KB.out(g, x)) and set(v) == set(w))
        say('today\'s part and the big part both moved', not torch.equal(w['stem.weight'] if 'stem.weight' in w else next(v for k, v in w.items() if k.startswith('stem')), next(v for k, v in d0.state_dict().items() if k.startswith('stem'))) and float(w['addon.o.weight'].abs().sum()) > 0)
        J = json.load(open(f'{d}/T3__RALLP_D__0B__s511.json')); say('its record names size, pools and code', J['net'] == 'HS + 10 M' and J['half']['step'] == 3 and J['half']['weights'] == md5f(f'{d}/HALF__RALLP_D__0B__s511.pt') and J['pools']['now']['letters'] == [len(L) for L in P.ink] and J['code'] == md5f(os.path.abspath(__file__)))
    z = R.Ahead([R.Stream([P], ts, px, R2.C)], 1, 1); V, L, A = z.batch(); X, Y = R.finish(*(torch.from_numpy(q[0]) for q in (V, L, A)), torch); r = {}
    for kind in (None, 'D'):
        n = reader(px, a2, ts, kind, torch).train(); o = optim(n, px, torch); l = [float(step(n, o, X, Y, min(k + 400, 9999), 10000, px, torch)) for k in range(12)]; r[kind] = l
    say(f'one batch, 12 steps: today\'s net {r[None][0]:.3f} -> {r[None][-1]:.3f}, with the stand-in {r["D"][0]:.3f} -> {r["D"][-1]:.3f}', r['D'][-1] < r['D'][0] - .02); print(f'{sum(ok)} of {len(ok)} PASS; {R.foot():.0f} MB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(fetch=R.cmd_fetch, train=cmd_train, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
