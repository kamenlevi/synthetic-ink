"""mix1.py (lab realp4): real2.py's training with ONE change: any number of pools, and what each pool gives to a batch comes from a TABLE (faint / middle / strong letters, bare crops), filed before the training.
  train SPEC.json OUT K START[,START] ARM ..   arms side by side on one card -> OUT/T3__<ARM>__0B__s<START>.pt / .json; REAL_MINUTES as in real2.py (the first two arms never leave)
  table SPEC.json                              the shares and what they are worth, from the pools' numbers in SPEC alone, nothing opened
  test                                         self-checks, no scored letter, no score
SPEC: pools = [[name, kind, folder, md5 of its MANIFEST_V5.json], ..], kind 'today' (the painter lab's pack, cell 0B's training half; folder and md5 '-'), 'pack' (the painter lab's format, one label move per scroll as in real1s.py) or 'p4' (p4pack.py's format).
      arms = {name: {net: '' | 'D' | 'H', pools: [names], share: 'number' | 'root' | {pool: [faint, middle, strong, bare]}}}
  number = every letter equally often, bare crops by number of spots (REAL1's way). root = each pool by the square root of its letters of that strength, bare crops as its part of all letter crops, so that no pool is mostly ink or mostly bare.
WORTH = 1 / sum(p^2) over all letters, p = the chance that a letter crop is this letter (lab scale128's neff.py): how many equal letters the lessons are worth. Printed before the first step and kept in every record.
TRAINING ONLY. Nothing here opens a scored letter, a closed list or 0211."""
import sys, os; os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real2 as T; import json, math, time, hashlib, resource, numpy as np
R, RS, Q, stop, md5f = T.R, T.RS, T.Q, T.stop, T.md5f; PINS = {**T.PINS, T.__file__: 'd87c3a41'}; MIXW = np.array([.45, .35, .20])
def pinned(): [md5f(f).startswith(m) or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in PINS.items()]; [md5f(f) == m or stop(os.path.basename(f)) for f, m in R.PINS.items()]; Q.pins()
def shares(rule, names, n, spots, wins):
    """n: letters, pools x 3; spots, wins: bare spots and windows with bare spots by pool -> pools x 4, every column adds to 1"""
    n = np.asarray(n, float); spots, wins = np.asarray(spots, float), np.asarray(wins, float)
    if rule == 'number': S = np.column_stack([n / n.sum(0), spots / spots.sum()])
    elif rule == 'root': S = np.sqrt(n) / np.sqrt(n).sum(0); S = np.column_stack([S, S @ MIXW])
    else: set(rule) == set(names) or stop('the table names other pools'); S = np.array([rule[k] for k in names], float)
    S.shape == (len(names), 4) and (S >= 0).all() and np.allclose(S.sum(0), 1, atol=1e-6) or stop(f'shares do not add to 1: {S.tolist()}'); ((S[:, :3] == 0) | (n > 0)).all() and ((S[:, 3] == 0) | (spots > 0)).all() or stop('a pool without such letters or bare spots gets a share'); return S
def worth(S, n): n = np.asarray(n, float); return float(1 / sum(MIXW[c] ** 2 * S[k, c] ** 2 / n[k, c] for k in range(len(n)) for c in range(3) if n[k, c] and S[k, c]))
def often(S, n, K): n = np.asarray(n, float); return max((MIXW[c] * S[k, c] / n[k, c] * K * 8, k, c) for k in range(len(n)) for c in range(3) if n[k, c])
class Table(R.Stream):
    """REAL1's stream; only the two cumulated shares are replaced"""
    def __init__(s, pools, seed, px, C, S): super().__init__(pools, seed, px, C); s.cb, s.cs = np.cumsum(S[:, :3], 0), np.cumsum(S[:, 3])
def nums(p): return [len(L) for L in p.ink], len(p.spots), len(np.unique(np.asarray(p.spots)[:, 0])) if len(p.spots) else 0
def show(say, a, names, S, n, K): f, k, c = often(S, n, K); say(f'ARM {a}: shares faint / middle / strong / bare', {q: [round(float(x), 3) for x in S[i]] for i, q in enumerate(names)}, f'| {int(np.sum(n)):,} letters, worth {worth(S, n):,.0f} equal ones; most used: {("faint", "middle", "strong")[c]} of {names[k]}, {f:.0f} times')
def load(J, px, R2, a2, H):
    """name -> pool; no window may stand in two pools"""
    P, seen = {}, set()
    for name, kind, d, m in J['pools']:
        if kind == 'today': D, tr, src = R.pack0(a2, px, R2); w, p = tr, R.Pool(D, px, px.us(), tr, src, H)
        else:
            md5f(f'{d}/MANIFEST_V5.json') == m or stop(f'pool {name}: other manifest'); D = T.P4(d) if kind == 'p4' else R2.A.Data(d, 0) if kind == 'pack' else stop(kind); w = D.names; p = R.Pool(D, px, px.us(), w, None, H)
            kind != 'p4' or D.reached >= .98 * D.listed or stop(f'only {D.reached} of {D.listed} listed windows were fetched')
            if os.path.exists(f'{d}/KIT_P4.json'): json.load(open(f'{d}/KIT_P4.json'))['test_windows_in_kit'] == 0 or stop(f'pool {name} holds test windows')
        b = {(D.q[x]['seg'], int(D.q[x]['y0']), int(D.q[x]['x0'])) for x in w}; seen & b and stop(f'pool {name} repeats a window of another pool'); seen |= b; P[name] = p
    return P
def train(spec, out, K, starts, *arms):
    K = int(K); starts = [int(s) for s in str(starts).split(',')]; set(starts) <= set(R.STARTS) or stop('start'); J = json.load(open(spec)); A_ = {a: J['arms'][a] for a in arms}; len(A_) == len(arms) > 0 or stop('arms'); t0 = time.time(); DEV = os.environ.get('DEV', 'cuda'); H = int(os.environ.get('HELP', '8')); lim = float(os.environ.get('REAL_MINUTES', 1e9)); pinned(); R2, px, a2, torch = Q.frozen(); os.makedirs(out, exist_ok=True); say = lambda *x: print(f'{time.time() - t0:5.0f}s', *x, flush=True); any(os.path.exists(f'{out}/T3__{a}__0B__s{s}.pt') for a in arms for s in starts) and stop('there already')
    P = load(J, px, R2, a2, H); N = {k: nums(p) for k, p in P.items()}; say('POOLS', json.dumps({k: dict(letters=v[0], bare_spots=v[1], bare_windows=v[2]) for k, v in N.items()})); SH = {a: shares(A['share'], A['pools'], *zip(*[N[k] for k in A['pools']])) for a, A in A_.items()}; [show(say, a, A_[a]['pools'], SH[a], [N[k][0] for k in A_[a]['pools']], K) for a in arms]
    if J.get('expect'): [N[k][0] == v[0] and abs(N[k][1] - v[1]) <= .02 * v[1] or J.get('loose', {}).get(k) and all(abs(x - y) <= .02 * y + 2 for x, y in zip(N[k][0], v[0])) or stop(f'pool {k} has {N[k]}, filed {v}') for k, v in J['expect'].items() if k in N]
    jobs = [(a, s) for s in starts for a in arms]; ts = {s: R2.M.ts('0B', s) for s in starts}; z = R.Ahead([Table([P[k] for k in A_[a]['pools']], ts[s], px, R2.C, SH[a]) for a, s in jobs], H, K); n_, o_, f_, tail, curve, gone = {}, {}, {}, {}, {}, {}
    for j in jobs: n, o, f = T.reader(px, a2, ts[j[1]], A_[j[0]]['net'], torch); n = n.to(DEV).train(); o = o(n) if f else torch.optim.AdamW(n.parameters(), lr=px.LR, weight_decay=px.WD); n_[j], o_[j], f_[j], tail[j], curve[j] = n, o, f, [], []
    say('TRAINING', {f'{a} {s}': sum(p.numel() for p in n_[a, s].parameters()) for a, s in jobs}); t1 = mark = time.time(); last = 0; sums = {j: hashlib.md5() for j in jobs}
    for k in range(K):
        V, L, A = z.batch(); [sums[j].update(V[i, :, 8].tobytes()) for i, j in enumerate(jobs) if k < 200]; live = [i for i, j in enumerate(jobs) if j not in gone]; X = [torch.from_numpy(q[live]) for q in (V, L, A)]; X = [q.pin_memory().to(DEV, non_blocking=True) if DEV == 'cuda' else q.to(DEV) for q in X]
        for i, w in enumerate(live):
            j = jobs[w]; x, y = T.ready(X[0][i], X[1][i], X[2][i], torch); loss = T.step(n_[j], o_[j], x, y, k, K, px, torch, f_[j])
            if k >= int(.9 * K): tail[j].append(loss.detach())
            if k % 200 == 199 or k == K - 1: curve[j].append([k + 1, float(loss.detach())]); math.isfinite(curve[j][-1][1]) or stop(f'loss of {j} is not finite')
        if k in (39, 79, 159, 319) or k % 1000 == 999 or k == K - 1:
            DEV == 'cuda' and torch.cuda.synchronize(); now = time.time(); sec = (now - mark) / (k + 1 - last); mark, last = now, k + 1; need, left = sec * (K - k - 1) / 60, lim - (now - t0) / 60; say(f'step {k + 1}: {sec:.3f} s a step, {need:.0f} min to go, {left:.0f} left', {f'{a} {s}': round(curve[a, s][-1][1], 3) for a, s in jobs if curve[a, s] and (a, s) not in gone}, f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if DEV == 'cuda' else '')
            if k >= 999 and k < K - 1:
                out_, slow = T.leaving(arms, [a for a in arms if any(j[0] == a and j not in gone for j in jobs)], need, left, lambda a: dict(D=1.8, H=3.2).get(A_[a]['net'], 1))
                for a in out_: [gone.setdefault(j, f'time at step {k + 1}') for j in jobs if j[0] == a]; say('ARM LEAVES:', a, '(time)')
                [(n_.pop(j, None), o_.pop(j, None)) for j in gone]
                if slow: say(f'SLOW MACHINE: only {arms[:2]} are left and cannot finish in {left:.0f} min; stopped before more money is spent'); sys.exit(19)
    for a, s in jobs:
        if (a, s) in gone: continue
        f = f'{out}/T3__{a}__0B__s{s}'; ns = A_[a]['pools']; torch.save({q: v.cpu() for q, v in n_[a, s].state_dict().items()}, f + '.pt'); json.dump(dict(arm=a, cell='0B', seed=s, net='HS' + dict(D=' + 10 M', H=' + 107 M').get(A_[a]['net'], ''), steps=K, share={k: SH[a][i].tolist() for i, k in enumerate(ns)}, worth=worth(SH[a], [N[k][0] for k in ns]), pools={k: N[k] for k in ns}, labels=dict(moved_px={k: list(v) for k, v in RS.MOVE.items()}, code=md5f(RS.__file__)), train_loss=float(torch.stack(tail[a, s]).mean()), curve=curve[a, s], first_200=sums[a, s].hexdigest(), weights=md5f(f + '.pt'), code=md5f(os.path.abspath(__file__)), spec=md5f(spec), device=DEV, torch=torch.__version__, left_out={f'{q[0]}_{q[1]}': v for q, v in gone.items()}, sec=time.time() - t1), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    say('TRAIN DONE', f'{(time.time() - t1) / 60:.1f} min', {f'{a} {s}': round(float(torch.stack(tail[a, s]).mean()), 4) for a, s in jobs if (a, s) not in gone}, 'left out', sorted({a for a, _ in gone}))
def table(spec):
    J = json.load(open(spec)); E = J['expect']
    for a, A in J['arms'].items(): ns = A['pools']; show(print, a, ns, shares(A['share'], ns, *zip(*[E[k] for k in ns])), [E[k][0] for k in ns], 19200)
def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); t0 = time.time(); pinned(); R2, px, a2, torch = Q.frozen(); torch.set_num_threads(2); C = R2.C; U = px.us(); D, tr, src = R.pack0(a2, px, R2); n = [w for w in tr if w in set(src)]; mk = lambda w: R.Pool(R2.A.Data(f'{Q.F}/data/cgen5/pack', 0, set(w)), px, U, w, None); K = f'{Q.P4D}/kits/kit_P4B'; kn = R2.A.Data(K, 0).names[:3]; P = [mk(n[:3]), mk(n[3:6]), R.Pool(R2.A.Data(K, 0, set(kn)), px, U, kn, None)]; N = [nums(p) for p in P]; print('   pools', N); z = list(zip(*N))
    def same(a, b, m=25):
        for k in range(m):
            X = [[np.zeros((16, 17, 128, 128), np.uint8), np.zeros((16, 128, 128), np.uint8), np.zeros((16, 7), np.float32)] for _ in 'ab']; a.at(k, *X[0]); b.at(k, *X[1])
            if not all(np.array_equal(u, v) for u, v in zip(*X)): return False
        return True
    by = Table(P, 7, px, C, shares('number', 'abc', *z)); say("'number' gives REAL1's own batches (RALLP_S's way), byte for byte, 25 batches", same(by, R.Stream(P, 7, px, C))); q = {'a': [1, 1 / 3, 1 / 3, .5], 'c': [0, 2 / 3, 2 / 3, .5]}; z2 = list(zip(N[0], N[2])); f = Table([P[0], P[2]], 7, px, C, shares(q, 'ac', *z2)); say("the table (0, 2/3, 2/3, 1/2) gives REAL64's own batches, byte for byte, 25 batches", same(f, T.Half([P[0], P[2]], 7, px, C))); say('and another table gives others', not same(f, by, 2))
    b = {'a': [1, 1, 1, .5], 'c': [0, 0, 0, .5]}; g = Table([P[0], P[2]], 7, px, C, shares(b, 'ac', *z2)); p0 = R.Stream([P[0]], 7, px, C); E = lambda: [np.zeros((16, 17, 128, 128), np.uint8), np.zeros((16, 128, 128), np.uint8), np.zeros((16, 7), np.float32)]; r = []
    for k in range(12): x, y, w = E(), E(), E(); g.at(k, *x); p0.at(k, *y); f.at(k, *w); r.append(all(np.array_equal(u[:8], v[:8]) for u, v in zip(x, y)) and all(np.array_equal(u[8:], v[8:]) for u, v in zip(x, w)))
    say("the bare-only arm has P0's letter crops and R64's bare crops, one by one", all(r))
    n0, big = [67, 79, 93], [2421, 5976, 8662]; S = shares({'a': q['a'], 'c': q['c']}, 'ac', [n0, big], [354624, 12.3e6], [70, 2585]); r3 = [n0, [166, 184, 185], [251, 243, 933]]; S3 = shares('number', 'abc', r3, [354624, 777469, 652767], [1, 1, 1]); say(f"worth: R64 {worth(S, [n0, big]):.0f}, RALLP_S {worth(S3, r3):.0f}, as in lab scale128's count (307 and 1,442)", round(worth(S, [n0, big])) == 307 and round(worth(S3, r3)) == 1442); g = np.random.default_rng(3); p = np.concatenate([np.full(int(m), MIXW[c] * S3[k, c] / m) for k in range(3) for c, m in enumerate(r3[k])]); h = g.multinomial(200000, p / p.sum()); say(f'the same from 200,000 drawn letters: {1 / ((h / h.sum()) ** 2).sum():.0f}', abs(1 / ((h / h.sum()) ** 2).sum() / 1442 - 1) < .03)
    def no(f):
        try: f(); return False
        except SystemExit: return True
    say('tables that do not add to 1, name other pools or feed from an empty pool are refused', no(lambda: shares({'a': [1, 1, 1, 1], 'c': [0, .1, 0, 0]}, 'ac', *z2)) and no(lambda: shares({'a': [1, 1, 1, 1]}, 'ac', *z2)) and no(lambda: shares({'a': [0, 1, 1, 1], 'c': [1, 0, 0, 0]}, 'ac', [n0, [0, 5, 5]], [9, 9], [1, 1])))
    sh = shares('root', 'abc', *z); w = Table(P, 11, px, C, sh); cn = np.zeros(3); m = [set(map(lambda s: s.tobytes(), np.asarray(p.st))) for p in P]; t = 0
    for k in range(80):
        x = E(); w.at(k, *x)
        for j in range(8, 16): i = [x[2][j, :2].astype(p.st.dtype).tobytes() in m[c] for c, p in enumerate(P)]; cn += np.array(i) / max(sum(i), 1)
    say(f"bare crops come from the pools as the table says: {(cn / 640).round(2).tolist()} against {sh[:, 3].round(2).tolist()}", (abs(cn / 640 - sh[:, 3]) < .07).all())
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; print(f'{sum(ok)} of {len(ok)} PASS, {time.time() - t0:.0f} s, peak {mb:.0f} MB'); sys.exit(not all(ok))
if __name__ == '__main__': dict(train=train, table=table, test=test)[sys.argv[1]](*sys.argv[2:])
