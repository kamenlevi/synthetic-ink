"""look1.py (lab scale128), the test page: does a reader that never sees a letter look the same twice read another scroll better? The trainer of our best small reader (real1.py with real1s.py's straight labels, both unchanged and pinned) with ONE change for the arm RALLP_K: after the recipe's own scaling, turn and mirror every crop's look is changed at random (looks.py, pinned). RALLP_S, without the change, is trained beside it by this same program: its twin on the same card.
  fetch LIST LIST_MD5 OUT             as real1.py
  train NEW OUT K STARTS JOB [JOB ..]   JOB = arm:start (RALLP_K:511 RALLP_S:514 ..), all side by side; STARTS = the starts among them, 511,512,..; readers of one start share their crops, the very ones RALLP_S saw. REAL_MINUTES = time allowed; if it runs short, jobs leave from the END of the list, never the first three; if the first 1,000 steps show that even those can't finish, it stops at once (exit 19)
  time NEW                            the rule for a slow machine alone, on a made-up clock
  test NEW                            looks.py's own self-checks, then this program's, on a made-up new pack NEW and today's training windows: no scored letter, no score
Beside every reader the mean of its weights over the last half and the last quarter of the steps is stored (lab calm's idea, beside.py e02708df): MEAN__*.pt, read by nobody here."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real1s as RS, looks as LK; import json, math, time, hashlib, numpy as np
R, Q = RS.R, RS.Q; stop, md5f = R.stop, R.md5f; MY = os.path.abspath(__file__); PINS = {RS.__file__: 'a425b63e11812adc3da5fd8b13ad2a63', LK.__file__: 'abf5f69d3d60e683ea20f9c37d758b46'}
ARMS = ('RALLP_K', 'RALLP_S'); FROM = R.ARMS['RALLP_S']; STARTS = tuple(range(511, 519)); R.MY = MY          # both arms learn from the same three pools: today's windows, the new ones of 0139, half P4A
SAW = {511: 'e250856b619771f2a63c23833c6a4dfa', 512: 'bd3680eacf3de245c09e4f0563f9dc73', 513: 'a124241b174e13c982c1387332871da1'}          # layer 8 of the first 200 batches as RALLP_S saw them (REAL1S's records)
def plan(starts, jobs):
    J = [(a, int(s)) for a, s in (j.split(':') for j in jobs)]; len(set(J)) == len(J) > 0 and all(a in ARMS and s in STARTS for a, s in J) or stop(f'jobs {jobs}'); S = sorted({s for _, s in J}); [int(s) for s in str(starts).split(',')] == S or stop(f'starts {starts}'); return J, S
def crop(arm, V, L, A, torch): return LK.dress(V, L, A, R.finish, torch) if arm == 'RALLP_K' else R.finish(V, L, A, torch)
class Mean:
    """running means of the weights beside the training; an error here drops them and lets the training go on"""
    def __init__(s, n, K, torch): s.p, s.K, s.t, s.m, s.bad = list(n.parameters()), K, torch, {}, ''
    def add(s, k):
        if s.bad: return
        try:
            with s.t.no_grad():
                for c in (.5, .75):
                    i = k + 1 - int(c * s.K)
                    if i == 1: s.m[c] = [p.detach().clone() for p in s.p]
                    elif i > 1: s.t._foreach_lerp_(s.m[c], [p.detach() for p in s.p], 1. / i)
        except Exception as e: s.m, s.bad = {}, repr(e)[:200]
def pools(new, H, base=None):
    R2, px, a2, torch = Q.frozen(); U = px.us(); D, tr, src = R.pack0(a2, px, R2) if base is None else base; P = dict(now=R.Pool(D, px, U, tr, src, H)); N = R2.A.Data(new, 0); at = lambda Z, w: {(Z.q[n]['seg'], Z.q[n]['y0'], Z.q[n]['x0']) for n in w}; at(D, tr) & at(N, N.names) and stop("one of today's training windows is in the new set too"); P['new'] = R.Pool(N, px, U, N.names, None, H); KP = f'{Q.P4D}/kits/kit_P4B'; DP = R2.A.Data(KP, 0); json.load(open(f'{KP}/KIT_P4.json'))['test_windows_in_kit'] == 0 or stop('kit_P4B'); P['p4'] = R.Pool(DP, px, U, DP.names, None, H); return P, R2, px, a2, torch
def train(new, out, K, starts, *jobs, base=None):
    K = int(K); J, S = plan(starts, jobs); t0 = time.time(); DEV = os.environ.get('DEV', 'cuda'); H = int(os.environ.get('HELP', '8')); lim = float(os.environ.get('REAL_MINUTES', 1e9)); [md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in {**R.PINS, **PINS}.items()]; Q.pins(); os.makedirs(out, exist_ok=True); any(os.path.exists(f'{out}/T3__{a}__0B__s{s}.pt') for a, s in J) and stop('there already'); say = lambda *x: print(f'{time.time() - t0:5.0f}s', *x, flush=True)
    P, R2, px, a2, torch = pools(new, H, base); info = {k: dict(windows_with_letters=len({i for L in p.ink for i, _ in L}), letters=[len(L) for L in p.ink], bare_spots=len(p.spots)) for k, p in P.items()}; say('POOLS', json.dumps(info)); ts = {s: R2.M.ts('0B', s) for s in S}; z = R.Ahead([R.Stream([P[q] for q in FROM], ts[s], px, R2.C) for s in S], H, K); n_, o_, m_, tail, curve, gone = {}, {}, {}, {}, {}, {}
    for j in J: torch.manual_seed(ts[j[1]]); n_[j] = px.build_net(a2.NETS['HS']).to(DEV).train(); o_[j] = torch.optim.AdamW(n_[j].parameters(), lr=px.LR, weight_decay=px.WD); m_[j] = Mean(n_[j], K, torch); tail[j] = []; curve[j] = []
    say('TRAINING', J, 'readers of', sum(p.numel() for p in n_[J[0]].parameters()), 'weights'); t1 = mark = time.time(); last = odd = 0; sums = {s: hashlib.md5() for s in S}; torch.use_deterministic_algorithms(False)
    for k in range(K):
        V, L, A = z.batch()
        if k < 200: [sums[s].update(V[i, :, 8].tobytes()) for i, s in enumerate(S)]; odd += int(((L != 255) & ~V.any(2)).sum())
        X = [torch.from_numpy(q) for q in (V, L, A)]; X = [q.pin_memory().to(DEV, non_blocking=True) if DEV == 'cuda' else q.to(DEV) for q in X]
        if k == 199 and base is None: say('CROPS', {s: 'as RALLP_S saw them' if sums[s].hexdigest() == SAW.get(s) else 'a new start' if s not in SAW else stop(f'start {s}: not the crops RALLP_S saw') for s in S}, 'labels on blanked px so far', odd)
        for j in [j for j in J if j not in gone]:
            i = S.index(j[1]); loss = R.step(n_[j], o_[j], *crop(j[0], X[0][i], X[1][i], X[2][i], torch), k, K, px); m_[j].add(k)
            if k >= int(.9 * K): tail[j].append(loss.detach())
            if k % 200 == 199 or k == K - 1: curve[j].append([k + 1, float(loss.detach())]); math.isfinite(curve[j][-1][1]) or stop(f'loss of {j} is not finite')
        if k in (39, 79, 159, 319) or k % 1000 == 999 or k == K - 1:
            DEV == 'cuda' and torch.cuda.synchronize(); now = time.time(); sec = (now - mark) / (k + 1 - last); mark, last = now, k + 1; need, left = sec * (K - k - 1) / 60, lim - (now - t0) / 60; say(f'step {k + 1}: {sec:.3f} s a step, {need:.0f} min to go, {left:.0f} left', {f'{a} {s}': round(curve[a, s][-1][1], 3) for a, s in J if curve[a, s] and (a, s) not in gone}, f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if DEV == 'cuda' else '')
            while k >= 159 and need > left and [j for j in J[3:] if j not in gone]: j = [j for j in J if j not in gone][-1]; need *= 1 - 1 / (len(J) - len(gone)); gone[j] = f'time at step {k + 1}'; say('A JOB LEAVES:', j, '(time)'); [d.pop(j) for d in (n_, o_, m_)]
            if 159 <= k < min(K - 1, 1000) and need > left + 1.5: say(f'SLOW MACHINE: the first three cannot finish in {left:.0f} min; stopped before more money is spent'); sys.exit(19)
    for a, s in J:
        if (a, s) in gone: continue
        f = f'{out}/T3__{a}__0B__s{s}'; torch.save({q: v.cpu() for q, v in n_[a, s].state_dict().items()}, f + '.pt'); m = m_[a, s]; g = f'{out}/MEAN__{a}__0B__s{s}.pt'; m.m and torch.save({str(c): [t.cpu() for t in v] for c, v in m.m.items()}, g)
        json.dump(dict(arm=a, cell='0B', seed=s, net='HS', steps=K, pools=info, train_loss=float(torch.stack(tail[a, s]).mean()), curve=curve[a, s], first_200=sums[s].hexdigest(), weights=md5f(f + '.pt'), means=md5f(g) if m.m else m.bad or 'none', code=md5f(MY), looks=md5f(LK.__file__) if a == 'RALLP_K' else '', fetched=md5f(f'{new}/FETCHED.json'), device=DEV, torch=torch.__version__, precision=R2.stem3.precision(), left_out={f'{q[0]}_{q[1]}': v for q, v in gone.items()}, sec=time.time() - t1), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    say('TRAIN DONE', f'{(time.time() - t1) / 60:.0f} min', {f'{a} {s}': round(float(torch.stack(tail[a, s]).mean()), 4) for a, s in J if (a, s) not in gone}, 'left out', list(gone))
# ---------------------------------------------------------------- self-checks
def small(a2, px, R2):
    """today's pack cut down for the self-checks: four windows of 0139, one of 0814, three of half P4A, for both trainers alike"""
    class Few(R.Pool):
        def __init__(s, D, px, U, names, *a): super().__init__(D, px, U, names[:60:20] if len(names) > 60 else names, *a)
    R.Pool = Few; D, tr, src = R.pack0(a2, px, R2); return D, [n for n in tr if n in set(src) and D.q[n]['sample'] == 'PHerc0139'][:4] + [n for n in tr if D.q[n]['sample'] == 'PHerc0814'][:1], src
def time_rule(new, base, d, say):
    """five readers, 201 steps, no training, empty crops, a made-up clock on which one step of one reader takes one second: 13.3 minutes are gone after step 160 and the five need 3.4 more"""
    import torch, types; g = globals(); keep = R.step, R.Ahead, crop, time; clock = types.SimpleNamespace(t=0.); g['time'] = types.SimpleNamespace(time=lambda: clock.t); g['crop'] = lambda *a: (None, None); J = ['RALLP_K:511', 'RALLP_K:512', 'RALLP_K:513', 'RALLP_S:514', 'RALLP_K:514']
    def one(*a): clock.t += 1.; return torch.zeros(())
    class Empty:
        def __init__(s, S, H, K): s.b = np.zeros((len(S), 16, 17, 128, 128), np.uint8), np.zeros((len(S), 16, 128, 128), np.uint8), np.zeros((len(S), 16, 7), np.float32)
        def batch(s): return s.b
    def go(x, minutes):
        clock.t = 0.; os.environ['REAL_MINUTES'] = str(minutes)
        try: train(new, f'{d}/{x}', 201, '511,512,513,514', *J, base=base); e = 0
        except SystemExit as q: e = q.code
        return e, sorted(f[4:-3] for f in os.listdir(f'{d}/{x}') if f.startswith('T3') and f.endswith('.pt'))
    R.step, R.Ahead = one, Empty; T = lambda n: sorted('{}__0B__s{}'.format(*j.split(':')) for j in J[:n])
    try: a, b, c, e = (go(f't{i}', m) for i, m in enumerate((17., 16.2, 15.5, 13.6)))
    finally: R.step, R.Ahead, g['crop'], g['time'] = keep; os.environ.pop('REAL_MINUTES')
    say('time enough: all five stay', a == (0, T(5))); say('.6 minutes short: the last one leaves; 1.3 short: the last two; the record says who', b == (0, T(4)) and c == (0, T(3)) and list(json.load(open(f'{d}/t2/T3__RALLP_K__0B__s511.json'))['left_out']) == ['RALLP_K_514', 'RALLP_S_514']); say("a machine on which even the first three can't finish: stops at step 160 with exit 19, nothing saved", e == (19, []))
def cmd_time(new):
    import tempfile; os.environ.update(DEV='cpu', HELP='1'); ok = []; R2, px, a2, torch = Q.frozen(); torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d: time_rule(new, small(a2, px, R2), d, lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)))
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
def cmd_test(new):
    import tempfile; print('looks.py, its own checks:'); LK.test(); print('look1.py:'); os.environ.update(DEV='cpu', HELP='2'); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); R2, px, a2, torch = Q.frozen(); torch.set_num_threads(2)
    def halt(f):
        try: f(); return ''
        except SystemExit as e: return str(e.code)
    say('jobs: the filed list is read, an unknown arm, a double or a wrong list of starts stops', plan('511,512,514', ['RALLP_K:511', 'RALLP_K:512', 'RALLP_S:514']) == ([('RALLP_K', 511), ('RALLP_K', 512), ('RALLP_S', 514)], [511, 512, 514]) and all(halt(lambda a=a: plan(*a)) for a in (('511', ['X:511']), ('511', ['RALLP_K:511'] * 2), ('511,512', ['RALLP_K:511']), ('519', ['RALLP_K:519']))))
    base = small(a2, px, R2); old = R.pack0
    P, *_ = pools(new, 2, base); bad = n = 0
    for p in P.values():
        for i in range(len(p.w)): h = (np.asarray(p.v[i]) == 0).all(0); bad += int((p.lab[i][h] != 255).sum()); n += int(h.sum())
    say(f'a print: {n:,} blanked px in {sum(len(p.w) for p in P.values())} windows, {bad} with a label (looks.py keeps those as they are)', n > 0)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        J = ['RALLP_K:511', 'RALLP_K:512', 'RALLP_S:512', 'RALLP_S:511']; train(new, f'{d}/a', 4, '511,512', *J, base=base); g = lambda f: torch.load(f, map_location='cpu', weights_only=True); eq = lambda a, b: all(torch.equal(a[k], b[k]) for k in a); T = lambda x, a, s: g(f'{d}/{x}/T3__{a}__0B__s{s}.pt'); R.pack0 = lambda *a: base; R.cmd_train(new, f'{d}/b', 4, '511,512', 'RALLP_S'); R.pack0 = old
        say("the plain arm is real1s.py's own training, weight for weight, on both starts", all(eq(T('a', 'RALLP_S', s), T('b', 'RALLP_S', s)) for s in (511, 512))); say('the arm with changing looks learns something else', not eq(T('a', 'RALLP_K', 511), T('a', 'RALLP_S', 511))); r = lambda x, a, s: json.load(open(f'{d}/{x}/T3__{a}__0B__s{s}.json')); say('both arms of a start saw the same crops, the ones real1s.py cuts', r('a', 'RALLP_K', 511)['first_200'] == r('a', 'RALLP_S', 511)['first_200'] == r('b', 'RALLP_S', 511)['first_200'] != r('a', 'RALLP_S', 512)['first_200'])
        m = g(f'{d}/a/MEAN__RALLP_K__0B__s511.pt'); n1 = [v for k, v in T('a', 'RALLP_K', 511).items() if 'running' not in k and 'num_batches' not in k]; say('the mean over the last quarter of 4 steps is the last step itself; the one over the last half is not', all(torch.equal(a, b) for a, b in zip(m['0.75'], n1)) and not all(torch.equal(a, b) for a, b in zip(m['0.5'], n1)))
        keep = LK.draw; LK.draw = lambda K, p=.5: LK.only(keep(K, p), 'none'); train(new, f'{d}/c', 4, '511', 'RALLP_K:511', base=base); LK.draw = keep; say('with every change switched off the looks arm is the plain arm, weight for weight', eq(T('c', 'RALLP_K', 511), T('a', 'RALLP_S', 511)))
        time_rule(new, base, d, say)
    [md5f(f) == m or stop(f) for f, m in PINS.items()]; print(f'{sum(ok)} of {len(ok)} PASS, {R.foot():.0f} MB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(fetch=R.cmd_fetch, train=train, test=cmd_test, time=cmd_time)[sys.argv[1]](*sys.argv[2:])
