"""big2.py (lab scale128), the test page: does the big reader that many real letters have already made good once (nets2.py, V: the public readers' plan, 34.55 M weights) learn more from 64 times the letters than our small one?
Food, crops, loss and the small reader are REAL64's own (lab realp4's real2.py, unchanged and pinned): readers of one food and one start see the very same crops, whatever their net, so the net (or its rate, or the looks) is the only difference.
  train P4PACK - OUT K STARTS ARM ..   ARMs at every start -> OUT/T3__<ARM>__0B__s<START>.pt / .json. An ARM may leave its learning rate open (@pick): then short trainings come first, WITHOUT the left-out pieces, side by side on the same crops, and whole windows of those pieces choose the rate, and whether that net is read in tiles of 576 px or in crops of 128 px as it is taught: a net that takes every mean from its tile may need that (OUT/RATES.json; training letters only, no weights kept). A small reader whose rate stays 1e-3 isn't trained again: REAL64's own three are that reader, if the first 200 batches drawn here are the ones they saw (asked before anything is trained; if a window couldn't be fetched they differ, and the small one is trained here too). REAL_MINUTES = time allowed; if it runs short, trainings leave from the END of the list, never those of the first arm; if the first 1,000 steps show that even those can't finish, it stops at once (exit 19)
  rates P4PACK OUT START ARM ..        the choice of the rate alone (ARMs with @pick)
  test                                 self-checks on a few of today's training windows; no scored letter, no score
ARM = FOOD_NET[K][H]@RATE, e.g. P16_V@pick, P16_S@3e-3, P16_VK@1e-3. FOOD P0 = today's 238 letters, P16 = with the whole Paris 4 list (its fixed share of every batch, as in REAL64). NET S = today's small reader, V = the public readers' plan, B and A = V with every width times .375 and .125 (nets2.py). K = every crop's look is changed (looks.py). H = holes are filled and left out of every mean and spread (nets2.py).

TRAINING ONLY. Nothing here opens a scored letter, a closed list or 0211."""
import sys, os, re; os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); LB = 'LABS/'; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f'{LB}/realp4/code']
import real2 as RB, nets2 as N2, looks as LK; import json, math, time, types, hashlib, numpy as np
R, Q = RB.R, RB.Q; stop, md5f = R.stop, R.md5f; MY = os.path.abspath(__file__); PINS = {RB.__file__: 'd87c3a4130b5896ee949c25ae7843fc5', LK.__file__: 'abf5f69d3d60e683ea20f9c37d758b46'}; WARM, CLIP = 500, 1.
LEAVE = dict(P4=('PLACE-w104-106', 'PLACE-w110-112'))          # step 1: these two pieces of the 64x list teach nobody, nor does one 0139 piece (drawn below). Most turns of the scroll are in the list twice, as two versions of one sheet; these two are drawn by seed 870903 from the five of 40 to 110 windows whose turns come only once. 63 + 88 of 2,600 windows
SAW = {('P0', 511): 'ad530402405e48a046fa9a0aae9a0bd4', ('P0', 512): '89717ba3d3801e9fe7a7fcd61eec7bc3', ('P0', 513): '329770d2d0a3beb53a5a98c672ce2a1f', ('P16', 511): '5e6c8048daba4a4ef398e31ff043aa94', ('P16', 512): '322e3d370a53d879f0ed177a31ffad84', ('P16', 513): '9238e42747ce6cd9e027ca2e01bf246e'}          # layer 8 of the first 200 batches as REAL64's readers saw them: (food, start) -> md5, from their records (realp4/pod_out/c1222-real64)
FIRST = dict(S=(1e-3, 3e-3, 1e-2), A=(1e-3, 3e-3, 1e-2), B=(1e-3, 3e-3, 1e-2), V=(3e-4, 1e-3, 3e-3)); LADDER = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1); SHORT = 3600          # step 1: the rates tried first, the steps up and down from them, how long one short training is
def arm(a): m = re.fullmatch(r'(P0|P16)_([ABSV])(K?)(H?)@(pick|[0-9.]+(?:e-?\d+)?)', a) or stop(f'arm {a}'); r = None if m[5] == 'pick' else float(m[5]); r is None or 1e-5 <= r <= .1 or stop(f'rate {a}'); return m[1], m[2], bool(m[3]), bool(m[4]), r
name = lambda a, s: f"T3__{a.replace('@', '_r')}__0B__s{s}"
def piece_out(D, tr, P):
    """the 0139 piece left out in step 1: among those with at least 12 letters and at most a third of 0139's, drawn by a filed seed"""
    n = {}; [n.__setitem__(D.q[P.w[i]]['seg'], n.get(D.q[P.w[i]]['seg'], 0) + 1) for L in P.ink for i, _ in L if D.q[P.w[i]]['sample'] == 'PHerc0139']; t = sum(n.values()); c = sorted(s for s, v in n.items() if v >= 12 and v <= t / 3); c or stop('no 0139 piece can be left out'); return c[int(np.random.default_rng(870901).integers(len(c)))], n
def stock(p4, H, base=None):
    """every pool once"""
    R2, px, a2, torch = Q.frozen(); U = px.us(); D, tr, src = R.pack0(a2, px, R2) if base is None else base; now = R.Pool(D, px, U, tr, src, H); Z = RB.P4(p4); at = lambda Y, w: {(Y.q[n]['seg'], Y.q[n]['y0'], Y.q[n]['x0']) for n in w}; at(D, D.names) & at(Z, Z.names) and stop("one of today's windows is in the Paris 4 pack too"); Z.reached >= .98 * Z.listed or stop(f'only {Z.reached} of {Z.listed} listed windows were fetched'); return dict(p4=p4, H=H, D=D, tr=tr, Z=Z, now=now, full=R.Pool(Z, px, U, Z.names, None, H), real=base is None, R2=R2, px=px, a2=a2, torch=torch)
def food(s, leave):
    """-> {food: pools of its stream}, left-out pools, info"""
    D, Z, now, full, left = s['D'], s['Z'], s['now'], s['full'], {}
    if leave: s9, _ = piece_out(D, s['tr'], now); w9 = {n for n in now.w if D.q[n]['seg'] == s9}; w4 = {n for n in full.w if Z.q[n]['seg'] in LEAVE['P4']}; w4 or stop('no window of the left-out Paris 4 pieces'); left = {'0139': now.part([n for n in now.w if n in w9]), 'Paris4': full.part([n for n in full.w if n in w4])}; now, full = now.part([n for n in now.w if n not in w9]), full.part([n for n in full.w if n not in w4])
    few = lambda p: dict(windows=len({i for L in p.ink for i, _ in L}), letters=[len(L) for L in p.ink], bare_spots=len(p.spots)); return dict(P0=[now], P16=[now, full]), left, dict(now=few(now), P16=few(full), **{f'left out {k}': few(p) for k, p in left.items()}, pieces={'0139': s9, 'Paris4': list(LEAVE['P4'])} if leave else None)
def make(net, rate, seed, px, a2, R2, torch, dev): n = N2.reader(net, seed, px, a2, R2.stem3).to(dev).train(); return n, torch.optim.AdamW(n.parameters(), lr=rate, weight_decay=px.WD)
BODIES = dict(bf16=('bfloat16', False), f16=('float16', True), test=('bfloat16', True))
def sixteen(torch, dev):
    """how the bodies of the bigger nets are taught -> None (32 bit: every processor) or (device, number type, with a gradient scaler?). On a card: bfloat16 where it has that (a 4090), float16 with a scaler where it hasn't (a T4). BODY=32, bf16 or f16 overrules"""
    w = os.environ.get('BODY') or ('32' if dev != 'cuda' else 'bf16' if torch.cuda.get_device_capability(0)[0] >= 8 else 'f16'); w == '32' or w in BODIES or stop(f'BODY={w}'); return None if w == '32' else (dev, getattr(torch, BODIES[w][0]), BODIES[w][1])
def run(n, net, x, keep, half, torch):
    """one number a px; the body of a bigger net in 16 bit if half"""
    if net == 'S' or not half: return N2.answer(n, x, keep)
    def go(x):
        h = n.stem(x[:, None])
        with torch.autocast(half[0], dtype=half[1]): return n.body(h).float()
    if keep is None: return go(x)
    with N2.Seen(keep): return go(N2.filled(x, keep))
def first_200(st, S, foods, n=200):
    """the first 200 batches of these foods and starts, drawn once before anything is trained -> {(food, start): md5 of their layer 8}"""
    P, _, _ = food(st, False); W = sorted({(f, s) for f in foods for s in S}); z = R.Ahead([RB.Half(P[f], st['R2'].M.ts('0B', s), st['px'], st['R2'].C, RB.SHARE if f == 'P16' else None) for f, s in W], st['H'], n); h = {w: hashlib.md5() for w in W}
    for _ in range(n): V = z.batch()[0]; [h[w].update(V[i, :, 8].tobytes()) for i, w in enumerate(W)]
    return {w: q.hexdigest() for w, q in h.items()}
def final(arms, C_, same):
    """the arms of step 2: the chosen rates filled in; the plain small reader at 1e-3 isn't trained again where REAL64's own readers saw the same crops -> arms, left out"""
    a = [x.replace('@pick', f'@{C_[x]:g}') if x in C_ else x for x in arms]; drop = [x for x in a if same and re.fullmatch(r'P(0|16)_S@0?\.001', x)]; return [x for x in a if x not in drop], drop
def loss_of(u, y, px, torch): F = torch.nn.functional; ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(u, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); return .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
def step(n, o, net, rate, x, y, keep, k, K, px, torch, half, sc=None):
    """real1.step's own lines with the arm's rate; a bigger net gets a longer warm-up and a limit on its gradient"""
    w = px.WARM if net == 'S' else min(WARM, max(1, K // 10))
    for g in o.param_groups: g['lr'] = rate * (min(1, (k + 1) / w) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
    loss = loss_of(run(n, net, x, keep, half, torch), y, px, torch); o.zero_grad(set_to_none=True); (loss if sc is None else sc.scale(loss)).backward(); sc is None or sc.unscale_(o); net != 'S' and torch.nn.utils.clip_grad_norm_(n.parameters(), CLIP); o.step() if sc is None else (sc.step(o), sc.update()); return loss
def above(a, b, torch):
    """share of the pairs (ink px, bare px) in which the ink px has the higher answer; ties count half"""
    b = b.sort()[0]; f = lambda right: torch.searchsorted(b, a.contiguous(), right=right).double().mean(); return float((f(False) + f(True)) / 2 / len(b))
CUTS = {128: [(o, o + 32, o + 96) for o in range(0, 897, 64)], 576: [(0, 32, 512), (448, 512, 992)]}          # tile size -> along one side: where a tile begins, the px kept from it
def whole(n, v, st, T, torch, dev):
    """one whole window, read as a finished reader is read. T = 576: the judge's four tiles; T = 128: crops as they are taught, the middle 64 px kept. Holes are filled and left out of every mean and spread, for every reader -> answers on px 32 to 991"""
    v = np.ascontiguousarray(v); hole = (v == 0).all(0); o = torch.full((1024, 1024), float('nan'), device=dev); at = [(y, x) for y in CUTS[T] for x in CUTS[T]]; B = 64 if T == 128 else 1
    with torch.no_grad():
        for i in range(0, len(at), B):
            b = at[i:i + B]; cut = lambda q: torch.from_numpy(np.stack([q[..., y[0]:y[0] + T, x[0]:x[0] + T] for y, x in b])).to(dev); k = cut(~hole); u = N2.answer(n, (cut(v).float() - float(st[0])) / float(st[1]), None if bool(k.all()) else k)
            for j, (y, x) in enumerate(b): o[y[1]:y[2], x[1]:x[2]] = u[j, y[1] - y[0]:y[2] - y[0], x[1] - x[0]:x[2] - x[0]]
    return o
def left_out(n, pool, torch, dev, most):
    """a finished reader on whole left-out windows (at most so many, the same for every reader): in how many of the pairs (ink px, bare px) of one window the ink px scores higher -> mean over the windows, for both tile sizes"""
    n.eval(); w = sorted({i for L in pool.ink for i, _ in L}); w = sorted(int(i) for i in np.random.default_rng(870902).permutation(w)[:most]); o = {T: {} for T in CUTS}
    for i in w:
        l = torch.from_numpy(np.array(pool.lab[i])).to(dev)
        for T in CUTS:
            u = whole(n, pool.v[i], pool.st[i], T, torch, dev); f = torch.isfinite(u); a, b = u[f & (l == 1)], u[f & (l == 0)]
            if len(a) > 300 and len(b) > 5000: o[T][pool.w[i]] = round(above(a, b, torch), 5)
    n.train(); len(o[128]) == len(o[576]) > 0 or stop('no left-out window could be read'); return {str(T): float(np.mean(list(v.values()))) for T, v in o.items()} | dict(each=o[576], each128=o[128])
def choose(T):
    """the filed way to a net's rate: the highest mean of ink over bare on the left-out 0139 piece and the left-out Paris 4 pieces, at its better tile size; if the next lower rate is within .003 of it, that one. T: {rate: value}"""
    r = sorted(T); b = max(r, key=lambda q: T[q]); i = r.index(b); return r[i - 1] if i and T[b] - T[r[i - 1]] <= .003 else b
def tile(q): return 128 if q['128'] - q['576'] > .003 else 576          # the tile size a net is read at from then on: the judge's 576 px, unless crops of 128 px, as they are taught, are better by more than .003
def hope(arms, best):
    """after step 1: another net than the small one goes on only if, at its own best rate and tile size, it is at least level with the small one at its best on the left-out windows. best: {arm with @pick: value}. No small one among them: all go on -> arms that go on (none: the run ends here), arms that leave"""
    s = [best[a] for a in arms if a in best and arm(a)[1] == 'S']; out = [a for a in arms if s and a in best and arm(a)[1] != 'S' and best[a] < max(s)]; keep = [a for a in arms if a not in out]; return (keep if not out or any(arm(a)[1] != 'S' for a in keep) else []), out
def go(st, out, K, starts, arms, leave=False, most=32, t0=None):
    """all ARMs at all starts side by side. leave: the short trainings of step 1; returns {arm|start: numbers on the left-out pieces} and keeps no weights"""
    K = int(K); S = [int(s) for s in str(starts).split(',')]; A_ = {a: arm(a) for a in arms}; len(A_) == len(arms) > 0 and set(S) <= set(range(511, 519)) and all(v[4] for v in A_.values()) or stop('arms or starts'); t0 = t0 or time.time(); DEV = os.environ.get('DEV', 'cuda'); lim = float(os.environ.get('REAL_MINUTES', 1e9)); J = [(a, s) for a in arms for s in S]; leave or os.makedirs(out, exist_ok=True); not leave and any(os.path.exists(f'{out}/{name(*j)}.pt') for j in J) and stop('there already'); say = lambda *x: print(f'{time.time() - t0:5.0f}s', *x, flush=True)
    P, left, info = food(st, leave); R2, px, a2, torch = (st[k] for k in ('R2', 'px', 'a2', 'torch')); say('POOLS', json.dumps(info)); ts = {s: R2.M.ts('0B', s) for s in S}; W = sorted({(A_[a][0], s) for a, s in J}); z = R.Ahead([RB.Half(P[f], ts[s], px, R2.C, RB.SHARE if f == 'P16' else None) for f, s in W], st['H'], K); half = sixteen(torch, DEV); sc_ = {j: torch.amp.GradScaler(DEV) if half and half[2] and A_[j[0]][1] != 'S' else None for j in J}; n_, o_, tail, curve, gone = {}, {}, {j: [] for j in J}, {j: [] for j in J}, {}
    for a, s in J: n_[a, s], o_[a, s] = make(A_[a][1], A_[a][4], ts[s], px, a2, R2, torch, DEV)
    say('TRAINING', {f'{a} {s}': N2.size(n_[a, s]) for a, s in J}, f'bodies of the bigger nets in {half[1]}' + (' with a gradient scaler' if half[2] else '') if half else 'all in 32 bit'); t1 = mark = time.time(); last = 0; sums = {w: hashlib.md5() for w in W}
    for k in range(K):
        V, L, A = z.batch(); [sums[w].update(V[i, :, 8].tobytes()) for i, w in enumerate(W) if k < 200]; X = [torch.from_numpy(q) for q in (V, L, A)]; X = [q.pin_memory().to(DEV, non_blocking=True) if DEV == 'cuda' else q.to(DEV) for q in X]
        for i, w in enumerate(W):
            D_ = {}
            for a, s in [j for j in J if j not in gone and (A_[j[0]][0], j[1]) == w]:
                _, net, looks, holes, rate = A_[a]
                if (looks, holes) not in D_: D_[looks, holes] = N2.dress(X[0][i], X[1][i], X[2][i], R.finish, LK if looks else None, holes)
                loss = step(n_[a, s], o_[a, s], net, rate, *D_[looks, holes], k, K, px, torch, half, sc_[a, s])
                if k >= int(.9 * K): tail[a, s].append(loss.detach())
                if k % 200 == 199 or k == K - 1: curve[a, s].append([k + 1, float(loss.detach())]); math.isfinite(curve[a, s][-1][1]) or gone.setdefault((a, s), f'loss not finite at step {k + 1}')
        if k in (39, 79, 159, 319) or k % 1000 == 999 or k == K - 1:
            DEV == 'cuda' and torch.cuda.synchronize(); now = time.time(); sec = (now - mark) / (k + 1 - last); mark, last = now, k + 1; need, room = sec * (K - k - 1) / 60, lim - (now - t0) / 60; say(f'step {k + 1}: {sec:.3f} s a step, {need:.0f} min to go, {room:.0f} left', {f'{a} {s}': round(curve[a, s][-1][1], 3) for a, s in J if curve[a, s] and (a, s) not in gone}, f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if DEV == 'cuda' else '')
            cost = lambda j: dict(S=1., A=.6, B=.8, V=2.3)[A_[j[0]][1]]; live = [j for j in J if j not in gone]
            while not leave and k >= 159 and k < K - 1 and need > room and [j for j in live if j[0] != arms[0]]: j = [j for j in live if j[0] != arms[0]][-1]; need *= 1 - cost(j) / sum(map(cost, live)); live.remove(j); gone[j] = f'time at step {k + 1}'; say('A TRAINING LEAVES:', *j, '(time)')
            if 159 <= k < min(K - 1, 1000) and need > room + 1.5: say(f'SLOW MACHINE: {arms[0]} cannot finish in {room:.0f} min; stopped before more money is spent'); sys.exit(19)
        for j in [j for j in gone if j in n_]: n_.pop(j), o_.pop(j)
    ev = {}
    for a, s in [j for j in J if j not in gone]:
        f = f'{out}/{name(a, s)}'; _, net, looks, holes, rate = A_[a]
        if leave: ev[f'{a}|{s}'] = {k: left_out(n_[a, s], p, torch, DEV, most) for k, p in left.items()}; say('LEFT OUT', a, s, {k: (round(v['128'], 4), round(v['576'], 4), len(v['each'])) for k, v in ev[f'{a}|{s}'].items()}); ev[f'{a}|{s}'].update(train_loss=float(torch.stack(tail[a, s]).mean()), curve=curve[a, s]); continue
        torch.save({q: v.cpu() for q, v in n_[a, s].state_dict().items()}, f + '.pt'); json.dump(dict(arm=a, food=A_[a][0], net=net, looks=looks, holes=holes, rate=rate, cell='0B', seed=s, steps=K, share=RB.SHARE if A_[a][0] == 'P16' else 0, pools=info, train_loss=float(torch.stack(tail[a, s]).mean()), curve=curve[a, s], first_200=sums[A_[a][0], s].hexdigest(), weights=md5f(f + '.pt'), size=N2.size(n_[a, s]), half=str(half[1]) if half and net != 'S' else False, code=md5f(MY), nets=md5f(N2.__file__), p4=md5f(f"{st['p4']}/MANIFEST_V5.json"), device=DEV, torch=torch.__version__, left={f'{q[0]}_{q[1]}': v for q, v in gone.items()}, sec=time.time() - t1), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    say('SHORT TRAININGS DONE' if leave else 'TRAIN DONE', f'{(time.time() - t1) / 60:.1f} min', {f'{a} {s}': round(float(torch.stack(tail[a, s]).mean()), 4) for a, s in J if (a, s) not in gone}, 'left', gone); return ev, info, gone
def rates(st, out, start, arms, K, t0, most=32, same=None):
    """step 1 -> {arm with @pick: its rate}. If the best of the first three is the highest or the lowest, one more beyond it, once"""
    O = [a for a in arms if arm(a)[4] is None]; at = lambda a, r: a.replace('@pick', f'@{r:g}'); T, E, G, first = {a: {} for a in O}, {}, {}, None
    def round_(todo):
        nonlocal first
        ev, info, gone = go(st, None, K, start, [at(a, r) for a, r in todo], True, most, t0); first = first or info; E.update(ev); G.update({f'{a} {s}': v for (a, s), v in gone.items()})
        for a, r in todo: v = ev.get(f'{at(a, r)}|{start}'); v and T[a].__setitem__(r, {t: float(np.mean([v['0139'][t], v['Paris4'][t]])) for t in ('128', '576')})
    round_([(a, r) for a in O for r in FIRST[arm(a)[1]]]); all(T.values()) or stop('no short training came through'); more = []; top = lambda a: choose({r: max(q.values()) for r, q in T[a].items()})
    for a in O:
        r, b = sorted(T[a]), top(a); i = LADDER.index(b)
        if b in (r[0], r[-1]) and LADDER[i + (1 if b == r[-1] else -1)] not in FIRST[arm(a)[1]]: more.append((a, LADDER[i + (1 if b == r[-1] else -1)]))
    more and round_(more); C_ = {a: top(a) for a in O}; tiles = {a: tile(T[a][C_[a]]) for a in O}; best = {a: T[a][C_[a]][str(tiles[a])] for a in O}; on, off = hope(arms, best); json.dump(dict(steps=K, start=start, same_crops_as_REAL64=same, pieces=first['pieces'], chosen=C_, tiles=tiles, best=best, go_on=on, no_sign_of_a_gain=off, means={a: {f'{r:g}': v for r, v in sorted(t.items())} for a, t in T.items()}, second_round=[at(*m) for m in more], lost=G, readers=E, rule=choose.__doc__, code=md5f(MY)), open(f'{out}/RATES.json', 'w'), indent=1); print(f'{time.time() - t0:5.0f}s RATES', C_, 'read in tiles of', tiles, {a: {f'{r:g}': {k: round(x, 4) for k, x in v.items()} for r, v in sorted(t.items())} for a, t in T.items()}, '| go on', on, '| no sign of a gain', off, flush=True); return C_, on
def check(): [md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in {**R.PINS, **RB.PINS, **PINS}.items()]; Q.pins()
def cmd_train(p4, new, out, K, starts, *arms, base=None):
    """called as real2.py is, so that REAL64's machine script stays as it is"""
    t0 = time.time(); new == '-' or stop('no second pack here'); [arm(a) for a in arms]; check(); os.makedirs(out, exist_ok=True); st = stock(p4, int(os.environ.get('HELP', '8')), base); arms = list(arms)
    own = first_200(st, [int(s) for s in str(starts).split(',')], {arm(a)[0] for a in arms}); same = all(SAW.get(w) == h for w, h in own.items()); print(f'{time.time() - t0:5.0f}s CROPS', "the same as REAL64's, every start" if same else "NOT REAL64's: a small reader is trained here in any case", flush=True)
    if any(arm(a)[4] is None for a in arms):
        C_, arms = rates(st, out, str(starts).split(',')[0], arms, min(SHORT, int(K)), t0, int(os.environ.get('LEFT_WINDOWS', 32)), same)
        if not arms: print(f'{time.time() - t0:5.0f}s TRAIN DONE after step 1: in the short trainings no bigger net is level with the small one, so the long ones are not started', flush=True); return          #
        arms, drop = final(arms, C_, same); print('ARMS', arms, "| not trained again, REAL64's own readers are this arm:", drop, flush=True)
    arms or stop('nothing left to train'); go(st, out, K, starts, arms, t0=t0)
def cmd_rates(p4, out, start, *arms): t0 = time.time(); check(); os.makedirs(out, exist_ok=True); rates(stock(p4, int(os.environ.get('HELP', '8'))), out, start, arms, int(os.environ.get('RATE_STEPS', SHORT)), t0)
# ---------------------------------------------------------------- self-checks
def cmd_test():
    import tempfile, shutil; os.environ.update(DEV='cpu', HELP='1'); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); R2, px, a2, torch = Q.frozen(); torch.set_num_threads(1); t0 = time.time(); g_ = globals()
    def halt(f):
        try: f(); return ''
        except SystemExit as e: return str(e.code)
    say('arms are read as named, wrong ones stop', arm('P16_VKH@3e-3') == ('P16', 'V', True, True, .003) and arm('P0_S@1e-3') == ('P0', 'S', False, False, .001) and arm('P16_V@pick')[4] is None and all(halt(lambda a=a: arm(a)) for a in ('P16_V', 'P8_V@1e-3', 'P16_W@1e-3', 'P16_V@1', 'P16_VHK@1e-3'))); say('the rate: best wins, a near-tie goes to the lower rate', choose({1e-3: .70, 3e-3: .72, 1e-2: .71}) == 3e-3 and choose({1e-3: .718, 3e-3: .72, 1e-2: .71}) == 1e-3 and choose({1e-3: .70, 3e-3: .719, 1e-2: .72}) == 3e-3 and choose({3e-4: .7}) == 3e-4)
    A3 = ['P16_V@pick', 'P16_S@pick', 'P16_B@pick']; C3 = {'P16_V@pick': 3e-4, 'P16_S@pick': 1e-3, 'P16_B@pick': 3e-3}; say("the small reader at 1e-3 is left to REAL64 only if the crops are REAL64's; at another rate it is trained here", final(A3, C3, True) == (['P16_V@0.0003', 'P16_B@0.003'], ['P16_S@0.001']) and final(A3, C3, False) == (['P16_V@0.0003', 'P16_S@0.001', 'P16_B@0.003'], []) and final(A3, {**C3, 'P16_S@pick': 3e-3}, True)[1] == [] and final(['P16_SK@pick'], {'P16_SK@pick': 1e-3}, True)[1] == [])
    a, b = torch.tensor([3., 1., 2.]), torch.tensor([0., 2., 5., 1.]); say('ink over bare counts pairs, ties half', abs(above(a, b, torch) - np.mean([(x > y) + .5 * (x == y) for x in a.tolist() for y in b.tolist()])) < 1e-12)
    K = f'{Q.P4D}/kits/kit_P4B'; M = json.load(open(f'{K}/MANIFEST_V5.json'))['windows'][:2]; ST = json.load(open(f'{K}/STORES.json'))['stores']; sv, t, pap = (np.load(f'{K}/{k}_0.npy', mmap_mode='r') for k in ('sv', 't', 'pap')); r = [ST[w['win']][1] for w in M]; tmp = tempfile.mkdtemp(dir=os.environ.get('TMPD')); p4 = f'{tmp}/p4'; os.makedirs(p4); np.save(f'{p4}/svt_0.npy', np.stack([sv[i].transpose(1, 2, 0) for i in r])); np.save(f'{p4}/t_0.npy', np.stack([t[i] for i in r])); np.save(f'{p4}/pap_0.npy', np.stack([pap[i] for i in r])); seg = [f"{w['seg']}{'' if M[0]['seg'] != M[1]['seg'] else f'_{k}'}" for k, w in enumerate(M)]          # two of today's Paris 4 training windows, stored as p4pack.py stores them, as if from two pieces
    json.dump(dict(windows=[dict(win=w['win'], seg=seg[k], y0=w['y0'], x0=w['x0'], sample='PHercParis4', rank=k, look_st=[100., 30.]) for k, w in enumerate(M)]), open(f'{p4}/MANIFEST_V5.json', 'w')); json.dump(dict(stores={w['win']: ['0', k] for k, w in enumerate(M)}), open(f'{p4}/STORES.json', 'w')); json.dump(dict(listed=2), open(f'{p4}/FETCHED.json', 'w'))
    D, tr, src = R.pack0(a2, px, R2); n9 = [n for n in tr if n in set(src) and D.q[n]['sample'] == 'PHerc0139']; n8 = [n for n in tr if D.q[n]['sample'] == 'PHerc0814'][:1]; s9 = D.q[n9[0]]['seg']; g = lambda f: torch.load(f, map_location='cpu', weights_only=True); eq = lambda a, b: list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a); rec = lambda d, a, s: json.load(open(f'{tmp}/{d}/{name(a, s)}.json'))
    for k9 in range(4, 25):          # as many of 0139's windows as it takes until letters of every strength are left when the first window's piece is left out
        w = n9[:k9] + n8; base = D, w, src; st = stock(p4, 1, base)
        if all(any(D.q[st['now'].w[i]]['seg'] != s9 for i, _ in L) for L in st['now'].ink): break
    print(f'   made-up world: {k9} windows of the first scroll')
    RB.train(p4, '-', f'{tmp}/b', 2, '511', 'P16', base=base); go(st, f'{tmp}/a', 2, '511', ['P16_S@1e-3', 'P16_S@3e-3', 'P16_SK@1e-3']); T = lambda a: g(f'{tmp}/a/{name(a, 511)}.pt'); say("the small reader at 1e-3 is REAL64's own training, weight for weight, on the same crops", eq(T('P16_S@1e-3'), g(f'{tmp}/b/T3__P16__0B__s511.pt')) and rec('a', 'P16_S@1e-3', 511)['first_200'] == json.load(open(f'{tmp}/b/T3__P16__0B__s511.json'))['first_200']); say('another rate or changing looks make another reader', not eq(T('P16_S@1e-3'), T('P16_S@3e-3')) and not eq(T('P16_S@1e-3'), T('P16_SK@1e-3')))
    keep4, keepf = LEAVE['P4'], piece_out; LEAVE['P4'] = (seg[0],); g_['piece_out'] = lambda D, tr, P: (s9, {}); P, left, info = food(st, True); inside = lambda p, Y: {Y.q[p.w[i]]['seg'] for L in p.ink for i, _ in L} | {Y.q[p.w[int(i)]]['seg'] for i in p.spots[:, 0]}; say(f"step 1: the left-out pieces teach nobody, and nothing else is left out", s9 not in inside(P['P16'][0], D) and inside(left['0139'], D) == {s9} and inside(P['P16'][1], st['Z']) == {seg[1]} and inside(left['Paris4'], st['Z']) == {seg[0]} and P['P0'][0] is P['P16'][0] and inside(P['P0'][0], D) | {s9} == inside(st['now'], D))
    more = {D.q[n]['seg'] for n in w[1:k9]} - {s9}
    if more: h2 = first_200(st, [511], {'P16'}, 2); same2 = h2['P16', 511] == rec('a', 'P16_S@1e-3', 511)['first_200']; f2, saw, w2 = first_200, dict(SAW), whole; g_['whole'] = lambda n, v, st, T, torch, dev: torch.rand(1024, 1024, generator=torch.Generator().manual_seed(T)); g_['first_200'] = lambda st, S, foods: f2(st, S, foods, 2); SAW.update(h2); cmd_train(p4, '-', f'{tmp}/p', 1, '511', 'P16_S@pick', 'P16_SK@pick', base=base); g_['first_200'], g_['whole'] = f2, w2; SAW.clear(); SAW.update(saw); J = json.load(open(f'{tmp}/p/RATES.json')); got = sorted(os.listdir(f'{tmp}/p')); want = sorted(['RATES.json'] + [f"{name(a.replace('@pick', f'@{r:g}'), 511)}.{e}" for a, r in J['chosen'].items() if not (a == 'P16_S@pick' and r == 1e-3) for e in ('pt', 'json')]); say('the crops drawn beforehand are the ones a training sees', same2); say(f"the whole road: short trainings, a rate for each arm, then the real trainings; nothing but readers, records and RATES.json is left, no folder ({J['chosen']})", got == want and all(os.path.isfile(f'{tmp}/p/{f}') for f in got) and len(J['readers']) >= 6 and J['same_crops_as_REAL64'] is True)
    LEAVE['P4'] = keep4; g_['piece_out'] = keepf; seen = []; go0 = go; score = {('S', 3e-4): .78, ('S', 1e-3): .80, ('S', 3e-3): .79, ('S', 1e-2): .70, ('V', 3e-4): .80, ('V', 1e-3): .83, ('V', 3e-3): .86, ('V', 1e-2): .84}
    def fake(st, out, K, start, arms, leave, most, t0): seen.append(list(arms)); return {f'{a}|{start}': {k: {'128': score[arm(a)[1], arm(a)[4]] + d, '576': score[arm(a)[1], arm(a)[4]] + d - (.02 if arm(a)[1] == 'V' else .002)} for k, d in (('0139', -.05), ('Paris4', .05))} for a in arms}, dict(pieces='x'), {}
    g_['go'] = fake; C_, on = rates(None, tmp, '511', ['P16_S@pick', 'P16_V@pick'], 2, time.time()); g_['go'] = go0; ti = json.load(open(f'{tmp}/RATES.json'))['tiles']; say('a net that reads better in crops as taught is read so, one that hardly gains keeps the big tiles', ti == {'P16_S@pick': 576, 'P16_V@pick': 128}); say('six short trainings, then one more beyond the edge for each net whose best was the first or the last one tried, and the best of all', C_ == {'P16_S@pick': 1e-3, 'P16_V@pick': 3e-3} and seen == [['P16_S@0.001', 'P16_S@0.003', 'P16_S@0.01', 'P16_V@0.0003', 'P16_V@0.001', 'P16_V@0.003'], ['P16_S@0.0003', 'P16_V@0.01']])
    A3 = ['P16_V@pick', 'P16_S@pick', 'P16_B@pick']; h = lambda v, s_, b: hope(A3, dict(zip(A3, (v, s_, b)))); say('after step 1: nets level with the small one go on, one that is behind leaves, none left ends the run; without a small one nobody is judged', on == ['P16_S@pick', 'P16_V@pick'] and h(.8, .8, .81) == (A3, []) and h(.79, .8, .81) == (A3[1:], A3[:1]) and h(.82, .8, .7) == (A3[:2], A3[2:]) and h(.79, .8, .7) == ([], [A3[0], A3[2]]) and hope(['P16_A@pick', 'P16_S@3e-3'], {'P16_A@pick': .1}) == (['P16_A@pick', 'P16_S@3e-3'], []))
    score.update({('V', r): .7 for r in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)}); g_['go'], keepst, keepf2, keepck = fake, stock, first_200, check; g_['stock'], g_['first_200'], g_['check'] = (lambda *a: None), (lambda *a: {}), (lambda: None); import io, contextlib; b_ = io.StringIO()
    try:
        with contextlib.redirect_stdout(b_): e = halt(lambda: cmd_train('x', '-', f'{tmp}/none', 2, '511', 'P16_V@pick', 'P16_S@pick'))
    finally: g_['go'], g_['stock'], g_['first_200'], g_['check'] = go0, keepst, keepf2, keepck
    say("no sign of a gain: the run ends well after step 1, says 'TRAIN DONE' for the machine script and leaves RATES.json alone", e == '' and 'TRAIN DONE after step 1' in b_.getvalue() and os.listdir(f'{tmp}/none') == ['RATES.json'] and json.load(open(f'{tmp}/none/RATES.json'))['go_on'] == [])
    n, o = make('V', 1e-3, 7, px, a2, R2, torch, 'cpu'); x = torch.randn(2, 17, 64, 64); y = torch.zeros(2, 64, 64, dtype=torch.uint8); y[0, 20:40, 20:40] = 1; l = [float(step(n, o, 'V', 1e-3, x, y, None, k, 40, px, torch, False).detach()) for k in range(6)]; say(f'the big reader learns a made-up pair by heart ({l[0]:.2f} -> {l[-1]:.2f})', l[-1] < l[0] and all(map(math.isfinite, l)))
    o32 = float(step(*make('A', 1e-3, 7, px, a2, R2, torch, 'cpu'), 'A', 1e-3, x, y, None, 0, 40, px, torch, None).detach()); u32 = run(make('A', 1e-3, 7, px, a2, R2, torch, 'cpu')[0], 'A', x, None, None, torch).detach(); res = {}
    for w in ('bf16', 'test'):
        os.environ['BODY'] = w; h = sixteen(torch, 'cpu'); m, q = make('A', 1e-3, 7, px, a2, R2, torch, 'cpu'); p0 = [v.detach().clone() for v in m.parameters()]; u = run(m, 'A', x, None, h, torch); sc = torch.amp.GradScaler('cpu') if h[2] else None; l = [float(step(m, q, 'A', 1e-3, x, y, None, k, 40, px, torch, h, sc).detach()) for k in range(3)]; res[w] = u.dtype == torch.float32 and float((u - u32).detach().abs().mean()) <= .03 * float(u32.std()) and float((u - u32).detach().abs().max()) <= .25 * float(u32.std()) and abs(l[0] - o32) < .02 and all(map(math.isfinite, l)) and sum(not torch.equal(a, b) for a, b in zip(p0, m.parameters())) >= .95 * len(p0)
    os.environ.pop('BODY'); say(f'the body in 16 bit, with and without a gradient scaler: answers as in 32 bit (mean gap 3 % of their spread at most, 25 % at the worst px), the same first loss, the weights move ({res}); a processor stays at 32 bit by itself', all(res.values()) and len(res) == 2 and sixteen(torch, 'cpu') is None)
    clock = types.SimpleNamespace(t=0.); old = step, R.Ahead, N2.dress, time; g_['time'] = types.SimpleNamespace(time=lambda: clock.t); N2.dress = lambda *a: (None, None, None)          # the time rule on a made-up clock: a step of a small reader takes one second, no training, empty crops
    def one(*a): clock.t += 1.; return torch.zeros(())
    class Empty:
        def __init__(s, S, H, K): s.b = np.zeros((len(S), 16, 17, 128, 128), np.uint8), np.zeros((len(S), 16, 128, 128), np.uint8), np.zeros((len(S), 16, 7), np.float32)
        def batch(s): return s.b
    def late(x, minutes):
        clock.t = 0.; os.environ['REAL_MINUTES'] = str(minutes); e = halt(lambda: go(st, f'{tmp}/{x}', 201, '511,512', ['P16_S@1e-3', 'P16_S@3e-3'])); return e, sorted(f[:-3] for f in os.listdir(f'{tmp}/{x}') if f.endswith('.pt'))
    g_['step'], R.Ahead = one, Empty
    try: q = [late(f't{i}', m) for i, m in enumerate((13.7, 13.0, 10.3))]
    finally: g_['step'], R.Ahead, N2.dress, g_['time'] = old; os.environ.pop('REAL_MINUTES')
    f = lambda *j: sorted(name(*i) for i in j); say('time enough: all stay; a little short: the last one leaves; far too short even for the first arm: it stops with 19 and saves nothing', q == [('', f(('P16_S@1e-3', 511), ('P16_S@1e-3', 512), ('P16_S@3e-3', 511), ('P16_S@3e-3', 512))), ('', f(('P16_S@1e-3', 511), ('P16_S@1e-3', 512), ('P16_S@3e-3', 511))), ('19', [])])
    shutil.rmtree(tmp); import resource; print(f'{sum(ok)} of {len(ok)} PASS, {time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(rates=cmd_rates, train=cmd_train, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
