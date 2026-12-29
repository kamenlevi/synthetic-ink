"""bn.py (lab fitin), the test page with the test page and the test page: the stored averages of the small readers' 14 batch norm layers taken anew from unlabelled papyrus; no weight changes. Processor only.
  stats READER START SRC   SRC = h0 / h1 (0814's windows of that half of the places) or c (12 windows of 0139, teaching papyrus) -> out/stats/<READER>__s<START>__<SRC>.npz
  proof READER START       stored averages kept: two windows must give the stored map again
  map READER START ARM     ARM = NEW (0814, averages from the OTHER half of the places) or OLD139 (averages from 0139) -> maps/<..>/<window>.npy, every 2nd px; stops after MAXSEC, goes on where it stopped (exit 9)
  read GO                  opens the labels, once. GO = a file with one line of the judge's holding 'FITIN BN MAY BE READ' and this file's md5
  test                     made-up papyrus and made-up scores
Reading way, windows, labels, places and the interval are lab scale128's, imported unchanged (seen576.py 704dcf0b, score_real1s.py 36fb25fc, read_big1.py 4dd51096)."""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['DEV'] = 'cpu'; sys.dont_write_bytecode = True
LB = 'LABS/'; H = f'{LB}/fitin'; FAST = f'{LB}/speed/check1'; sys.path[:0] = [f'{LB}/scrolls/code/copied', f'{LB}/scale128/code']
import re, json, time, numpy as np, dir0500_small as Z, seen576 as F
E, N, S, RB, stop, md5 = F.E, F.N, F.S, F.RB, F.stop, F.md5; STARTS = (511, 512, 513); READERS = ('RALLP_S',); ARMS = ('NEW', 'OLD139'); T0 = time.time()
SEEN, R64 = 'DISK/Prizes/scale128_maps/seen576', 'DISK/prizes_renders/REALP4/real64_home'; NETS = '7795728eaf58fe17e4baff66190d3e4d'
def ready(fast=True):
    halves(); Z.pins(); q = F.ready()          # halves() first: F.ready() puts the painter lab's folder, which holds another run.py, in front
    if fast: sys.path.append(FAST); import fastcpu; fastcpu.on()
    return q
def weights(r, s):
    if r == 'RALLP_S': return f'{E.PO}/T3__RALLP_S__0B__s{s}.pt', json.load(open(f'{E.HOME}/CHECK__RALLP_S__s{s}.json'))['weights']
    f = f'{LB}/scrolls/out/NEVER_NETS.txt'; md5(f) == NETS or stop('NEVER_NETS.txt changed'); return next((p, m) for a, k, p, m in (l.split() for l in open(f)) if (a, k) == (r, str(s)))
def net_of(q, r, s):
    r in READERS and s in STARTS or stop('reader'); _, px, a2, torch = q; f, m = weights(r, s); md5(f) == m or stop('other weights'); n = px.build_net(a2.NETS['HS']); n.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); return n.eval()
def base(r, s):
    """the stored map with the reader's own averages, read the same way -> function of the window's number"""
    f, j = (f'{SEEN}/SEEN576__RALLP_S__s{s}.npy', f'{SEEN}/SEEN576__RALLP_S__s{s}.json') if r == 'RALLP_S' else (f'{R64}/SEEN__P16__s{s}__0814.npy', f'{R64}/MAP__P16__s{s}__0814.json'); J = json.load(open(j)); J['weights'] == weights(r, s)[1] and md5(f) == J['SEEN576' if r == 'RALLP_S' else 'SEEN'] or stop(f'{f}: not the stored map of this reader'); A = np.load(f, mmap_mode='r'); at = {i: k for k, i in enumerate(J['windows'])}; return lambda i: np.asarray(A[at[i]])
HALF = {}
def halves():
    """window number -> half of the places (0 / 1), from the filed list; no label is opened"""
    if not HALF: import run as R; R.__file__ == f'{LB}/reader0211/run.py' or stop(f'another run.py: {R.__file__}'); L, _ = R.listed(); HALF.update({i: int(L[n]['half']) for i, n in E.windows()})
    return HALF
def papyrus(src):
    """-> (17 x 576 x 576 scan with holes grey, visible px, scale): of each window the one of its four tiles that shows most papyrus"""
    if src == 'c': W = [((lambda w=w: np.array(np.load(f"{Z.PK}/sv_{w['at'][0]}.npy", mmap_mode='r')[w['at'][1]])), None, p) for w, _, p in Z.control()]
    else: h = halves(); I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; W = [((lambda i=i: np.load(f'{E.LK}/w{i:03d}.npy')), I[i], None) for i, _ in E.windows() if h[i] == int(src[1])]
    for get, st, p in W:
        v = get(); st = st or Z.scale(v, p); hole = (v == 0).all(0); y, x = max(((y, x) for y in (0, 448) for x in (0, 448)), key=lambda a: int((~hole[a[0]:a[0] + 576, a[1]:a[1] + 576]).sum())); c = slice(y, y + 576), slice(x, x + 576)
        if (~hole[c]).mean() >= .25: yield F.grey(v, hole)[(slice(None),) + c], ~hole[c], st
def layers(net, torch): return [m for m in net.body.modules() if isinstance(m, torch.nn.BatchNorm2d)]
class Halt(Exception): pass
def refit(net, torch, SN, tiles):
    """layer by layer in the order the reader uses them: each layer's mean and spread over all visible px of all tiles, while the layers before it already work with their new ones"""
    K = []
    with torch.no_grad():
        for v, k, st in tiles:
            SN.seen(None if k.all() else k); a = net.stem(((torch.from_numpy(v.astype(np.float32)) - st[0]) / st[1])[None, None]); SN.seen(None); K.append((a.half(), torch.from_numpy(k.astype(np.float32))[None, None]))
        for m in layers(net, torch):
            q = [0., 0., 0.]
            def hook(_, x):
                x = x[0]; w = (torch.nn.functional.adaptive_avg_pool2d(k, x.shape[-2:]) >= .5)[0, 0]; y = x[0][:, w].double(); q[0] += y.shape[1]; q[1] = q[1] + y.sum(1); q[2] = q[2] + (y ** 2).sum(1); raise Halt
            h = m.register_forward_pre_hook(hook)
            for a, k in K:
                try: net.body(a.float())
                except Halt: pass
            h.remove(); mu = q[1] / q[0]; m.running_mean.copy_(mu.float()); m.running_var.copy_((q[2] / q[0] - mu ** 2).float())
    return len(K)
def pack(net, torch): return {f'{k}{i}': getattr(m, n).numpy().copy() for i, m in enumerate(layers(net, torch)) for k, n in (('m', 'running_mean'), ('v', 'running_var'))}
def put(net, torch, z): [getattr(m, n).copy_(torch.from_numpy(z[f'{k}{i}'])) for i, m in enumerate(layers(net, torch)) for k, n in (('m', 'running_mean'), ('v', 'running_var'))]
def cmd_stats(r, s, src):
    f = f'{H}/out/stats/{r}__s{s}__{src}.npz'
    if os.path.exists(f): return
    q = ready(); net = net_of(q, r, int(s)); old = pack(net, q[3]); n = refit(net, q[3], q[0], papyrus(src)); new = pack(net, q[3]); os.makedirs(f'{H}/out/stats', exist_ok=True); np.savez(f + '.tmp.npz', **new); os.replace(f + '.tmp.npz', f); d = [round(float(np.mean(np.abs(new[f'm{i}'] - old[f'm{i}']) / np.sqrt(old[f'v{i}'] + 1e-5))), 2) for i in range(14)]; g = [round(float(np.median(new[f'v{i}'] / np.maximum(old[f'v{i}'], 1e-9))), 2) for i in range(14)]
    print(f'{time.time() - T0:.0f}s STATS {r} {s} {src}: {n} tiles; by layer, means moved by (old spreads) {d}; variance new / old {g}', flush=True); import resource; print(f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
def seen(q, net, v, st, fin):
    """seen576.tiles, only the answers through the repair"""
    SN, _, _, torch = q; hole = (v == 0).all(0); g = F.grey(v, hole); o = np.full(hole.shape, np.nan, np.float32)
    for y0, ya, yb in F.CUT:
        for x0, xa, xb in F.CUT:
            k = ~hole[y0:y0 + 576, x0:x0 + 576]; SN.seen(None if k.all() else k)
            try:
                with torch.no_grad(): u = net(((torch.from_numpy(g[:, y0:y0 + 576, x0:x0 + 576].astype(np.float32)) - st[0]) / st[1])[None])[0].numpy()
            finally: SN.seen(None)
            o[ya:yb, xa:xb] = u[ya - y0:yb - y0, xa - x0:xb - x0]
    o[~fin] = np.nan; return o
def cmd_proof(r, s):
    q = ready(); net = net_of(q, r, int(s)); B = base(r, int(s)); I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; W = [i for i, _ in E.windows()]; D = {}
    for i in np.random.default_rng(870001).choice(W, 2, replace=False): b = B(int(i)); a = seen(q, net, np.load(f'{E.LK}/w{i:03d}.npy'), I[i], np.isfinite(b)); f = np.isfinite(b); D[int(i)] = float(np.abs(F.sig(a[f].astype(np.float16)) - F.sig(b[f])).max())
    print('PROOF', r, s, 'largest gap of the chance of ink to the stored map', D, 'PASS' if max(D.values()) <= 1e-3 else 'FAIL', f'{time.time() - T0:.0f}s'); import resource; print(f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True); sys.exit(max(D.values()) > 1e-3)
def cmd_map(r, s, arm):
    arm in ARMS or stop('arm'); s = int(s); d = f'{H}/maps/{r}__s{s}__{arm}'; os.makedirs(d, exist_ok=True); h = halves(); src = lambda i: 'c' if arm == 'OLD139' else f'h{1 - h[i]}'; todo = [i for i, _ in sorted(E.windows(), key=lambda w: src(w[0])) if not os.path.exists(f'{d}/{i:03d}.npy')]
    if not todo: print('MAPPED', r, s, arm); return
    q = ready(); net = net_of(q, r, s); B = base(r, s); I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; now = None
    for i in todo:
        if time.time() - T0 > float(os.environ.get('MAXSEC', 1e9)): print(f'PART OVER {r} {s} {arm}, {len(os.listdir(d))} of {len(h)}', flush=True); sys.exit(9)
        if src(i) != now: now = src(i); put(net, q[3], np.load(f'{H}/out/stats/{r}__s{s}__{now}.npz'))
        o = seen(q, net, np.load(f'{E.LK}/w{i:03d}.npy'), I[i], np.isfinite(B(i)))[::2, ::2]; np.save(f'{d}/{i:03d}.tmp.npy', o.astype(np.float16)); os.replace(f'{d}/{i:03d}.tmp.npy', f'{d}/{i:03d}.npy')
    print('MAPPED', r, s, arm, f'{time.time() - T0:.0f}s', flush=True); import resource; print(f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
def word(auc, bare, seg, say=print, name='', level=None):
    """auc, bare: arm -> starts x places (ranking; share of bare px above the arm's own cut, at which every arm marks as many of the scored px as the untouched reader; level: the same above the untouched reader's cut, a print) -> the word of the test page; 97.5 % each, two readers"""
    g = lambda T, a, b: RB.gap(T[a], T[b], seg, [T[b], T[a]], 2); q, c, m = g(auc, 'NEW', 'BASE'), g(auc, 'NEW', 'OLD139'), g(bare, 'NEW', 'BASE'); k = g(auc, 'OLD139', 'BASE'); D = (auc['NEW'] - auc['BASE']).mean(0); left = {x: round(float(D[seg != x].mean()), 4) for x in sorted(set(seg))}; iv = lambda x: f'{x[0]:+.4f} [{x[0] - x[1]:+.4f}, {x[0] + x[1]:+.4f}]'
    if q[0] + q[1] < 0: w = 'HURTS'
    elif q[0] - q[1] <= 0 or min(left.values()) <= 0: w = 'NOT SETTLED' if q[0] + q[1] >= .01 else 'NO GAIN, up to +.01'
    elif m[0] - m[1] > 0: w = 'NO GAIN: IT ALSO MARKS MORE BARE PAPYRUS'
    else: w = "HELPS, BY THE NEW SCROLL'S OWN AVERAGES" if c[0] - c[1] > 0 else "HELPS, NOT TOLD APART FROM 0139's AVERAGES"
    say(f"{name}: ranking {auc['BASE'].mean():.4f} -> {auc['NEW'].mean():.4f} (0139's averages {auc['OLD139'].mean():.4f}); new minus own {iv(q)} by start {(auc['NEW'] - auc['BASE']).mean(1).round(4).tolist()}, places up {int((D > 0).sum())} of {len(D)}, one piece left out {left}; new minus 0139's {iv(c)}; 0139's minus own {iv(k)}; bare px marked {bare['BASE'].mean():.4f} -> {bare['NEW'].mean():.4f}, {iv(m)}" + (f"; level shift, a print: above the untouched reader's cut {level['NEW'].mean():.4f} (0139's averages {level['OLD139'].mean():.4f})" if level else '') + f"\nWORD {name}: {w}"); return w
def table(V, ink, bare, place, seg):
    """V: arm -> starts -> function of the window -> ranking, share of bare px marked at the arm's own cut, the same at the untouched reader's cut. Untouched cut, start by start: 5 % of all bare px lie above it. An arm's own cut: as many of all scored px, ink and bare together, lie above it as above the untouched one (the checker, 13:20:31), so a plain shift of all answers changes nothing"""
    W = sorted(ink); A, B, L = ({a: np.full((3, len(W)), np.nan) for a in V} for _ in range(3)); e = lambda m, i: m[i][::2, ::2]; Q = []
    for k in range(3):
        P = {a: ([], []) for a in V}
        for j, i in enumerate(W):
            M = {a: V[a][k](i).astype(np.float32) for a in V}; f = np.isfinite(M['BASE']); all(np.array_equal(f, np.isfinite(m)) for m in M.values()) or stop(f'window {i}: other px'); a_, b_ = e(ink, i) & f, e(bare, i) & f
            for a, m in M.items(): P[a][0].append(m[a_]); P[a][1].append(m[b_])
            if a_.sum() >= 13 and b_.sum() >= 250:
                for a, m in M.items(): A[a][k, j] = S.X.auc(m, a_, b_)
        c0 = float(np.quantile(np.concatenate(P['BASE'][1]), .95)); al = {a: np.concatenate(P[a][0] + P[a][1]) for a in V}; n = int((al['BASE'] > c0).sum()); cut = {a: c0 if a == 'BASE' else float(np.partition(x, len(x) - n - 1)[len(x) - n - 1]) for a, x in al.items()}; Q.append({a: int((al[a] > cut[a]).sum()) for a in V})
        for a in V:
            for j in range(len(W)):
                if np.isfinite(A[a][k, j]): x = P[a][1][j]; B[a][k, j], L[a][k, j] = (x > cut[a]).mean(), (x > c0).mean()
    ok = np.isfinite(A['BASE']).all(0); p = np.array([place[i] for i in W])[ok]; g = np.array([seg[i] for i in W])[ok]; U = sorted(set(p)); mean = lambda T: {a: np.array([[r[ok][p == x].mean() for x in U] for r in t]) for a, t in T.items()}; return mean(A), mean(B), mean(L), np.array([g[p == x][0] for x in U]), Q
def cmd_read(go):
    me = md5(os.path.abspath(__file__)); l = [q for q in open(go) if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q) and 'FITIN BN MAY BE READ' in q and me in q]; len(l) == 1 or stop("not one line of the judge's with FITIN BN MAY BE READ and this file's md5"); o = f'{H}/out/BN.json'; os.path.exists(o) and stop('read already'); W = E.windows(); D = lambda r, s, a: f'{H}/maps/{r}__s{s}__{a}'; miss = [(r, s, a, i) for r in READERS for s in STARTS for a in ARMS for i, _ in W if not os.path.exists(f'{D(r, s, a)}/{i:03d}.npy')]; miss and stop(f'{len(miss)} maps missing, first {miss[0]}'); V = {r: {**{'BASE': [(lambda i, b=base(r, s): b(i)[::2, ::2]) for s in STARTS]}, **{a: [(lambda i, d=D(r, s, a): np.load(f'{d}/{i:03d}.npy')) for s in STARTS] for a in ARMS}} for r in READERS}
    T = N.truths({f'{i:03d}': n for i, n in W}); J = dict(code=me); print("0814, 57 windows used before, labels moved 8 px onto the ink; every 2nd px; 97.5 %")
    for q in ('SCROLL_MOVED', 'STRONG_MOVED', 'FAINT_MOVED'):
        print(f"\n{q}{'' if q == 'SCROLL_MOVED' else ' (print, no word counts)'}")
        for r in READERS: a, b, l, g, n = table(V[r], *T[q]); print('scored px marked, by start', n); J[f'{q}|{r}'] = dict(word=word(a, b, g, name=r, level=l), level={k: v.tolist() for k, v in l.items()}, auc={k: v.tolist() for k, v in a.items()}, bare={k: v.tolist() for k, v in b.items()}, seg=g.tolist())
    json.dump(J, open(o, 'x'))
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); q = ready(); SN, px, a2, torch = q; g = np.random.default_rng(870002); torch.manual_seed(5); net = px.build_net(a2.NETS['HS']).eval(); mk = lambda: g.integers(90, 160, (17, 192, 192)).astype(np.uint8); hole = np.zeros((192, 192), bool); hole[40:100, 40:120] = True; X = [mk() for _ in range(3)]; st = (125., 35.); own = {k: v.clone() for k, v in net.state_dict().items()}
    full = [(x, np.ones((192, 192), bool), st) for x in X]; refit(net, torch, SN, full); a = pack(net, torch); out = {}
    hs = [m.register_forward_pre_hook(lambda _, x, i=i: out.setdefault(i, []).append(x[0][0].flatten(1))) for i, m in enumerate(layers(net, torch))]
    with torch.no_grad(): [net(((torch.from_numpy(v.astype(np.float32)) - st[0]) / st[1])[None]) for v, _, _ in full]
    [h.remove() for h in hs]; d = max(float((torch.cat(out[i], 1).mean(1) - torch.from_numpy(a[f'm{i}'])).abs().max() / torch.cat(out[i], 1).std()) for i in out); v = max(float((torch.cat(out[i], 1).var(1) / torch.from_numpy(a[f'v{i}']) - 1).abs().max()) for i in out); say(f'all 14 layers hold the mean and spread they then really see (gaps {d:.1e}, {v:.1e})', len(out) == 14 and d < 5e-3 and v < 5e-3)
    say('nothing but the averages changed', all(torch.equal(w, own[k]) for k, w in net.state_dict().items() if 'running' not in k)); r = {}
    for nm, fill, k in (('whole', None, ~hole), ('masked', 125, ~hole), ('unmasked', 125, ~hole | True)):   # whole: real papyrus lies under the hole and only the px around it are counted = what the averages should be
        Y = [x.copy() for x in X]; fill is None or [y.__setitem__((slice(None), hole), fill) for y in Y]; net.load_state_dict(own); refit(net, torch, SN, [(y, k, st) for y in Y]); r[nm] = pack(net, torch)
    e = lambda x: float(np.mean([np.abs(r[x][f'm{i}'] - r['whole'][f'm{i}']).mean() / np.sqrt(r['whole'][f'v{i}'].mean()) + np.abs(np.log(r[x][f'v{i}'] / r['whole'][f'v{i}'])).mean() for i in range(14)])); say(f"with the mask the averages lie at least twice as near to those without a hole ({e('masked'):.3f} against {e('unmasked'):.3f}, means and spreads together)", 2 * e('masked') < e('unmasked'))
    net.load_state_dict(own); put(net, torch, a); say('averages stored and put back are the same', all(np.array_equal(a[k], w) for k, w in pack(net, torch).items()))
    def made(gain, more, ctl, seed): r = np.random.default_rng(seed); sg = np.array([f'p{i % 7}' for i in range(39)]); b = .7 + r.normal(0, .08, 39) + r.normal(0, .004, (3, 39)); e = lambda: r.normal(0, .025, 39) + r.normal(0, .006, (3, 1)) + r.normal(0, .01, (3, 39)); m = .05 + r.normal(0, .01, 39) + r.normal(0, .002, (3, 39)); return word(dict(BASE=b, NEW=b + gain + e(), OLD139=b + ctl + e()), dict(BASE=m, NEW=m + more + r.normal(0, .003, (3, 39)), OLD139=m), sg, lambda *a: None)
    say('planted: a gain is named, a loss, more marks on bare papyrus, and a gain 0139 gives too', made(.06, 0, 0, 1).startswith('HELPS, BY') and made(-.06, 0, 0, 1) == 'HURTS' and made(.06, .03, 0, 1).startswith('NO GAIN: IT') and made(.06, 0, .06, 1).startswith('HELPS, NOT')); p = {t: np.mean([made(t, 0, 0, k).startswith('HELPS') for k in range(200)]) for t in (0., .02, .03, .04)}; say('how often HELPS comes at a true gain of 0 / .02 / .03 / .04 (made-up noise): ' + ' / '.join(f'{x:.0%}' for x in p.values()), p[0.] <= .03)
    H_ = 128; W = list(range(20)); r = np.random.default_rng(870003); ink, bare = {}, {}; B0, N0, O0 = ([[r.normal(0, 1, (H_, H_)).astype(np.float32) for _ in W] for _ in range(3)] for _ in range(3))
    for i in W: t = np.zeros((2 * H_, 2 * H_), bool); t[60:120, 60:160] = True; ink[i], bare[i] = t, ~t
    for X_, up in ((B0, .5), (N0, .9), (O0, .5)): [x.__setitem__(ink[i][::2, ::2], x[ink[i][::2, ::2]] + up) for y in X_ for i, x in enumerate(y)]
    fn = lambda X_, c=0.: [(lambda i, y=y: y[i] + np.float32(c)) for y in X_]; run_ = lambda c, New=N0: (lambda a, b, l, g, n: (word(a, b, g, lambda *a: None), a['NEW'].mean(), b['NEW'].mean() - b['BASE'].mean(), l['NEW'].mean() - l['BASE'].mean()))(*table(dict(BASE=fn(B0), NEW=fn(New, c), OLD139=fn(O0)), ink, bare, {i: f'q{i}' for i in W}, {i: f'p{i % 7}' for i in W})); R_ = [run_(c) for c in (0., .5, -.5)]
    say(f'a constant added to all answers changes no word and no number that counts ({R_[0][0]}); only the level shift moves ({R_[0][3]:+.3f}, {R_[1][3]:+.3f}, {R_[2][3]:+.3f})', len({x[0] for x in R_}) == 1 and R_[0][0].startswith('HELPS, BY') and all(abs(x[1] - R_[0][1]) < 1e-4 and abs(x[2] - R_[0][2]) < 1e-4 for x in R_) and R_[1][3] > .05)
    import resource; print(f'{time.time() - T0:.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB; {sum(ok)} of {len(ok)} PASS'); sys.exit(not all(ok))
if __name__ == '__main__': dict(stats=cmd_stats, proof=cmd_proof, map=cmd_map, read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
