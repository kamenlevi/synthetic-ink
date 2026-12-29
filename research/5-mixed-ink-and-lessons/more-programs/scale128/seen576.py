"""seen576.py (lab scale128): the test page. The comparison of seen1.py (2d43f0f0, imported unchanged) once more, but the reader is shown the final judge's own tiles: four of 576 px a window, cut as px.infer cuts them. RALLP_S read as on 0211 (blanked px filled with each layer's middle grey of the window's papyrus, as strip0211.py does, then lab firstink's seenorm.py) against RALLP_S as built (blanked px = 0), 0814's 57 used windows, same px as in REAL1S and SEEN1. Processor only.
  map START OUT          label-free: OUT/BUILT576__RALLP_S__s<START>.npy, OUT/SEEN576__.. (0814's windows in their order) and .json. Proof first: on two windows drawn by seed 893999 the as-built answers must equal px.infer's own
  read OUT GO [SEEN1OUT]   opens the labels, once. GO = a file with one unchanged line of the judge's holding 'SEEN576 MAY BE READ' and this file's md5 -> OUT/<SET>_576.npz, the word, the prints; SEEN1OUT = the folder with seen1.py's maps, for one more print
  test                   self-checks on made-up papyrus and made-up scores"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import seen1 as E
import re, json, time, numpy as np; N, S, RB, stop, md5 = E.N, E.S, E.RB, E.stop, E.md5; PIN = '2d43f0f051d4795f8399e220b62b0cbc'; CUT = ((0, 0, 512), (448, 512, 1024))
def ready():
    md5(E.__file__) == PIN or stop('seen1.py changed'); E.pins(); sys.path.append(E.FI); import seenorm as SN, big1 as B, bigmap as M, lean3d; md5(lean3d.__file__) == '36b05867ad54726ea1ccb730df5aa625' or stop('lean3d.py changed'); R2, px, a2, torch = B.Q.frozen(); torch.set_num_threads(1); M.exact(torch); lean3d.on(); return SN, px, a2, torch
def grey(v, hole):
    """strip0211.py's fill: a blanked px gets each layer's median over the window's papyrus px (every 7th)"""
    if not hole.any() or hole.all(): return v
    x = v.copy(); x[:, hole] = np.rint(np.array([np.median(l[~hole][::7]) for l in v]))[:, None].astype(np.uint8); return x
def tiles(net, torch, SN, v, st, fin):
    """one window -> answers as built, answers through the repair (blanked px grey, mean and spread from the tile's papyrus px only), number of tiles with a blanked px. A tile without one is read once: both answers are the same bits. Px without an answer in the 128 px maps (fin) stay empty"""
    hole = (v == 0).all(0); g = grey(v, hole); a = np.full(hole.shape, np.nan, np.float32); b = a.copy(); n = 0; cut = lambda q, y, x: ((torch.from_numpy(q[:, y:y + 576, x:x + 576].astype(np.float32)) - st[0]) / st[1])[None]
    def go(x, k):
        SN.seen(k)
        try:
            with torch.no_grad(): return net(x)[0].numpy()
        finally: SN.seen(None)
    for y0, ya, yb in CUT:
        for x0, xa, xb in CUT:
            k = ~hole[y0:y0 + 576, x0:x0 + 576]; u = go(cut(v, y0, x0), None); w = u if k.all() else go(cut(g, y0, x0), k); n += not k.all(); i = slice(ya - y0, yb - y0), slice(xa - x0, xb - x0); a[ya:yb, xa:xb] = u[i]; b[ya:yb, xa:xb] = w[i]
    a[~fin] = b[~fin] = np.nan; return a, b, n
sig = lambda z: 1 / (1 + np.exp(-z.astype(np.float64)))
def same(px, net, v, st, a): p = px.infer(net, v, st, 'cpu'); f = np.isfinite(a); return float(np.abs(sig(a[f]) - p[f]).max())
def cmd_map(start, out):
    s = int(start); SN, px, a2, torch = ready(); t0 = time.time(); J = json.load(open(f'{E.HOME}/CHECK__RALLP_S__s{s}.json')); J['ok'] or stop("the card's map is not a checked one"); f, w = f'{E.PO}/LOOK__RALLP_S__s{s}.npy', f'{E.PO}/T3__RALLP_S__0B__s{s}.pt'; md5(f) == J['map'] and md5(w) == J['weights'] or stop('another map or other weights than the checked ones'); net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(w, map_location='cpu', weights_only=True)); net.eval(); C = np.load(f, mmap_mode='r'); W = E.windows(); I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; two = {W[int(q)][0] for q in np.random.default_rng(893999).choice(len(W), 2, replace=False)}; O = np.full((2, len(W), 1024, 1024), np.nan, np.float16); g = {}; n = 0; os.makedirs(out, exist_ok=True); os.path.exists(f'{out}/SEEN576__RALLP_S__s{s}.json') and stop('there already')
    for j, (i, _) in sorted(enumerate(W), key=lambda q: q[1][0] not in two):
        v = np.load(f'{E.LK}/w{i:03d}.npy'); a, b, m = tiles(net, torch, SN, v, I[i], np.isfinite(np.asarray(C[i]))); n += m; O[:, j] = a, b; print(f'{time.time() - t0:.0f}s window {i:03d}: {m} of 4 tiles hold a blanked px', flush=True)
        if i in two: g[f'{i:03d}'] = same(px, net, v, I[i], a); g[f'{i:03d}'] <= 1e-6 or stop(f'window {i}: not the answers of px.infer')
    r = dict(start=s, windows=[i for i, _ in W], tiles=n, as_judge=g, weights=J['weights'], card=J['map'], code=md5(os.path.abspath(__file__)), sec=round(time.time() - t0))
    for k, o in zip(('BUILT576', 'SEEN576'), O): np.save(f'{out}/{k}__RALLP_S__s{s}.npy', o); r[k] = md5(f'{out}/{k}__RALLP_S__s{s}.npy')
    json.dump(r, open(f'{out}/SEEN576__RALLP_S__s{s}.json', 'w')); print('MAPPED', s, n, 'of', 4 * len(W), "tiles read twice; against px.infer", g)
def pair(Z, a, b, key, what, carries=False, say=print):
    """a minus b, as seen1.one: 95 %, the filed four words if it carries them"""
    R = Z['reader'].astype(str).tolist(); A, seg, pl = Z['auc'], Z['seg'].astype(str), Z['place'].astype(str); np.isfinite(A).all() and len(set(pl)) == len(pl) or stop('a value is missing, or a place comes twice'); X, Y = (np.array([A[R.index(f'{r}|{s}')] for s in N.STARTS]) for r in (a, b)); q = RB.gap(X, Y, seg, [Y, X], 1); left = {str(k): round(float((X - Y).mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}; w = ('TOO FEW PLACES FOR A WORD' if len(pl) < 30 or len(set(seg)) < 6 else E.word(q, left)) if carries else None
    say(f'{key}, {what}: {Y.mean():.4f} -> {X.mean():.4f}, {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}] (95 %{"" if carries else ", a print"}); starts {np.round((X - Y).mean(1), 4).tolist()}; better at {int(((X - Y).mean(0) > 0).sum())} of {len(pl)} places on {len(set(seg))} pieces; with one piece left out {left}'); carries and say(f'WORD (576 px): {w}'); return q, left, w
def allowed(go, me): l = [q for q in open(go) if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q) and 'SEEN576 MAY BE READ' in q and me in q]; len(l) == 1 or stop("not exactly one line of the judge's with SEEN576 MAY BE READ and this file's md5")
def cmd_read(out, go, old=None):
    me = md5(os.path.abspath(__file__)); allowed(go, me); md5(E.__file__) == PIN or stop('seen1.py changed'); E.pins(); os.path.exists(f'{out}/SCROLL_MOVED_576.npz') and stop('read already'); W = E.windows(); at = {i: j for j, (i, _) in enumerate(W)}; V = {}; L = lambda f, row: (lambda a: (lambda i: np.asarray(a[row(i)])))(np.load(f, mmap_mode='r'))
    for s in N.STARTS:
        J = json.load(open(f'{out}/SEEN576__RALLP_S__s{s}.json')); c = f'{E.PO}/LOOK__RALLP_S__s{s}.npy'; J['windows'] == [i for i, _ in W] and J['code'] == me and all(md5(f'{out}/{k}__RALLP_S__s{s}.npy') == J[k] for k in ('BUILT576', 'SEEN576')) and md5(c) == J['card'] == json.load(open(f'{E.HOME}/CHECK__RALLP_S__s{s}.json'))['map'] and len(J['as_judge']) == 2 and max(J['as_judge'].values()) <= 1e-6 or stop(f'start {s}: not the maps of this rule'); V[f'SEEN__s{s}'] = L(f'{out}/SEEN576__RALLP_S__s{s}.npy', at.get); V[f'ASBUILT__s{s}'] = L(f'{out}/BUILT576__RALLP_S__s{s}.npy', at.get); V[f'ASBUILT128__s{s}'] = L(c, int)
        if old: K = json.load(open(f'{old}/SEEN__RALLP_S__s{s}.json')); K['code'] == PIN and md5(f'{old}/SEEN__RALLP_S__s{s}.npy') == K['map'] or stop("not seen1.py's maps"); V[f'SEEN128__s{s}'] = L(f'{old}/SEEN__RALLP_S__s{s}.npy', at.get)
    T = N.truths({f'{i:03d}': n for i, n in W}); print("SEEN1, amendment 1: tiles of 576 px. 0814's labels moved 8 px onto the ink for all (LIE: as they lie). A LOOK AT LETTERS USED BEFORE")
    for q in ('SCROLL_MOVED', 'FAINT_MOVED', 'STRONG_MOVED', 'SCROLL_LIE'):
        r = S.table(V, *T[q]); np.savez(f'{out}/{q}_576.npz', **r); print(); pair(r, 'SEEN', 'ASBUILT', q, '576 px, as built -> papyrus only (holes grey)', q == 'SCROLL_MOVED'); pair(r, 'ASBUILT', 'ASBUILT128', q, 'as built, 128 px crops -> 576 px tiles'); old and pair(r, 'SEEN', 'SEEN128', q, 'papyrus only, 128 px crops with holes at 0 -> 576 px tiles with holes grey')
def cmd_test():
    import tempfile, resource; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); SN, px, a2, torch = ready(); g = np.random.default_rng(7); torch.manual_seed(4); net = px.build_net(a2.NETS['HS']).eval(); v2 = g.integers(90, 160, (17, 1024, 1024)).astype(np.uint8); v = v2.copy(); v[:, 300:420, 300:420] = 0; st = (125., 35.); fin = np.zeros((1024, 1024), bool); fin[32:992, 32:992] = True; t = time.time(); a, b, n = tiles(net, torch, SN, v, st, fin); print(f'   {(time.time() - t) / 5:.1f} s a tile'); say(f'as built = the judge\'s own px.infer (largest gap {same(px, net, v, st, a):.1e})', same(px, net, v, st, a) <= 1e-6)
    q = (v == 0).all(0); f = grey(v, q); say('the fill: papyrus px untouched, blanked px = the layer\'s middle grey', np.array_equal(f[:, ~q], v[:, ~q]) and all((f[l][q] == round(float(np.median(v[l][~q][::7])))).all() for l in range(17)) and grey(v2, (v2 == 0).all(0)) is v2)
    a2_, b2, m = tiles(net, torch, SN, v2, st, fin); say('a window without a blanked px: one reading, the repair changes no bit', m == 0 and np.array_equal(a2_, b2, equal_nan=True)); say('only the one tile with the hole is read twice, the others keep their bits', n == 1 and np.array_equal(a[512:, 512:], b[512:, 512:], equal_nan=True) and not np.array_equal(a[:512, :512], b[:512, :512], equal_nan=True)); far = np.zeros((1024, 1024), bool); far[32:512, 32:512] = True; far[284:436, 284:436] = False; e = lambda z: float(np.abs(z - a2_)[far].mean()); say(f'16 px or more from the hole the repaired answers lie closer to those of the papyrus without a hole ({e(b):.5f} against {e(a):.5f})', e(b) < .6 * e(a)); say('px outside the 128 px maps stay empty', np.array_equal(np.isfinite(a), fin) and np.array_equal(np.isfinite(b), fin)); say('nothing stays switched on', np.array_equal(tiles(net, torch, SN, v2, st, fin)[0], a2_, equal_nan=True))
    def carries(gain, seed=3): seg, A = RB.fake(np.random.default_rng(seed), gain, 39, 7, .03, .008, .003, .7); return pair(dict(reader=np.array([f'{r}|{s}' for r in ('ASBUILT', 'SEEN') for s in N.STARTS]), auc=np.concatenate(A), place=np.array([f'p{i}' for i in range(39)]), seg=seg), 'SEEN', 'ASBUILT', 'made up', '', True, lambda *a: None)[2]
    say('a planted gain of .06 is named, a loss of .06 too', carries(.06) == E.NAME and carries(-.06) == 'READING PAPYRUS ONLY HURTS')
    def halt(f):
        try: f(); return ''
        except SystemExit as x: return str(x)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d: me = md5(os.path.abspath(__file__)); L = f'2026-12-22 09:00:00 [the judge] -> lab scale128: SEEN576 MAY BE READ {me}\n'; p = lambda t: (open(f'{d}/GO', 'w').write(t), halt(lambda: allowed(f'{d}/GO', me)))[1]; say("only one unchanged line of the judge's opens it; SEEN1's own line doesn't", p(L) == '' and all(p(t) for t in (L.replace(me, '0' * 32), L.replace('[the judge]', '[the lead]'), '', L + L, L.replace('SEEN576', 'SEEN1'))))
    print(f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB; {sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(map=cmd_map, read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
