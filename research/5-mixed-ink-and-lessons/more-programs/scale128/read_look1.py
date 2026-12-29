"""read_look1.py (lab scale128): the test page, from the weights to the word. Every reader is read in one way: seen576.py's (four tiles of 576 px a window, blanked px filled with the papyrus's grey, mean and spread from papyrus px only), 0814's 57 used windows, this Mac's processor. seen576.py is imported unchanged; repaired() below leaves out only its second pass 'as built', which no word needs, and gives the same bits; it runs through lab speed's fastcpu.py (the checker 09:45:57: the same maps to 2e-6, twice as fast).
  map ARM START HOME OUT [both]   label-free: OUT/SEEN576__<ARM>__s<START>.npy and .json, from HOME/T3__<ARM>__0B__s<START>.pt (look1.py's record and md5 checked); with 'both' also OUT/BUILT576__.. (holes in view), for a print. Proof first: on two windows drawn by seed 893999 seen576.py's own tiles() is run in full: its as-built answers must equal px.infer's, its repaired ones the fast way's within 1e-5 of a chance of ink
  read OUT OLD HOME GO       opens the labels, once. OLD = seen576.py's folder with RALLP_S 511 to 513; HOME = the folder the readers came home to: one with weights there and no map in OUT stops everything; GO = a file with one unchanged line of the judge's holding 'LOOK1 MAY BE READ' and this file's md5 -> OUT/<SET>_LOOK1.npz, the word, the prints
  test                       self-checks on made-up scores"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import seen576 as X5; from scipy.stats import t as T_; E = X5.E
import re, json, time, numpy as np; N, S, RB, stop, md5 = E.N, E.S, E.RB, E.stop, E.md5; MY = os.path.abspath(__file__); PIN = '704dcf0b2416009669212e0281e17093'; SP = 'LABS/speed/check1'; FAST = {f'{SP}/fastcpu.py': '6213c65a', f'{SP}/fastcpu.dylib': 'c2bfad1f'}; TRAINER = md5(f'{H}/look1.py'); STEPS = 19200
NEW = [('RALLP_K', s) for s in (511, 512, 513, 514)] + [('RALLP_S', s) for s in (514, 515)]; OLD = [('RALLP_S', s) for s in (511, 512, 513)]; NAME = 'CHANGING LOOKS MAKE A BETTER READER OF ANOTHER SCROLL'
def record(home, a, s, steps=STEPS): J = json.load(open(f'{home}/T3__{a}__0B__s{s}.json')); w = f'{home}/T3__{a}__0B__s{s}.pt'; J['arm'] == a and J['seed'] == s and J['steps'] == steps and J['code'] == TRAINER and md5(w) == J['weights'] or stop(f'{a} {s}: not a reader of this rule'); return w, J['weights']
def repaired(net, torch, SN, v, st, fin):
    """the second answer of seen576.tiles() alone: every tile once, through the repair where it holds a blanked px"""
    hole = (v == 0).all(0); g = X5.grey(v, hole); b = np.full(hole.shape, np.nan, np.float32); n = 0
    for y0, ya, yb in X5.CUT:
        for x0, xa, xb in X5.CUT:
            k = ~hole[y0:y0 + 576, x0:x0 + 576]; n += not k.all(); SN.seen(None if k.all() else k)
            try:
                with torch.no_grad(): u = net(((torch.from_numpy(g[:, y0:y0 + 576, x0:x0 + 576].astype(np.float32)) - st[0]) / st[1])[None])[0].numpy()
            finally: SN.seen(None)
            b[ya:yb, xa:xb] = u[ya - y0:yb - y0, xa - x0:xb - x0]
    b[~fin] = np.nan; return b, n
def cmd_map(arm, start, home, out, both=''):
    both in ('', 'both') or stop(both); s = int(start); (arm, s) in NEW or stop('no reader of this rule'); md5(X5.__file__) == PIN or stop('seen576.py changed'); SN, px, a2, torch = X5.ready(); t0 = time.time(); w, h = record(home, arm, s); tag = f'{arm}__s{s}'; os.makedirs(out, exist_ok=True); os.path.exists(f'{out}/SEEN576__{tag}.json') and stop('there already'); net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(w, map_location='cpu', weights_only=True)); net.eval()
    c = f'{E.PO}/LOOK__RALLP_S__s511.npy'; md5(c) == json.load(open(f'{E.HOME}/CHECK__RALLP_S__s511.json'))['map'] or stop('another map than the checked one'); C = np.load(c, mmap_mode='r'); W = E.windows(); I = json.load(open(f'{E.LK}/INDEX.json'))['stats']; two = {W[int(q)][0] for q in np.random.default_rng(893999).choice(len(W), 2, replace=False)}; O = np.full((2 if both else 1, len(W), 1024, 1024), np.nan, np.float16); g, h_ = {}, {}; n = 0; all(md5(p).startswith(m) for p, m in FAST.items()) or stop('fastcpu changed'); sys.path.append(SP); import fastcpu as FC          # C only says which px every reader answers: those of the 128 px maps
    for j, (i, _) in sorted(enumerate(W), key=lambda q: q[1][0] not in two):
        v = np.load(f'{E.LK}/w{i:03d}.npy'); f = np.isfinite(np.asarray(C[i])); a = None
        if both or i in two: a, b, m = X5.tiles(net, torch, SN, v, I[i], f)
        if a is None or i in two:
            with FC.fast(): q, m = repaired(net, torch, SN, v, I[i], f)
        if i in two: h_[f'{i:03d}'] = float(np.nanmax(np.abs(X5.sig(q) - X5.sig(b)))); h_[f'{i:03d}'] <= 1e-5 and np.array_equal(np.isfinite(q), np.isfinite(b)) or stop(f'window {i}: the fast way differs from seen576.py by {h_[f"{i:03d}"]:.1e}')
        b = q if a is None or i in two else b
        n += m; O[0, j] = b
        if both: O[1, j] = a
        print(f'{time.time() - t0:.0f}s window {i:03d}: {m} of 4 tiles hold a blanked px', flush=True)
        if i in two: g[f'{i:03d}'] = X5.same(px, net, v, I[i], a); g[f'{i:03d}'] <= 1e-6 or stop(f'window {i}: not the answers of px.infer')
    FC.COUNT['conv apple'] > 0 and FC.COUNT.get('conv pytorch', 0) == 0 or stop(f'a convolution went another way: {dict(FC.COUNT)}')
    r = dict(arm=arm, start=s, windows=[i for i, _ in W], tiles=n, as_judge=g, fast=h_, count=dict(FC.COUNT), weights=h, code=md5(MY), way=PIN, sec=round(time.time() - t0))
    for k, o in zip(('SEEN576', 'BUILT576'), O): np.save(f'{out}/{k}__{tag}.npy', o); r[k] = md5(f'{out}/{k}__{tag}.npy')
    json.dump(r, open(f'{out}/SEEN576__{tag}.json', 'w')); print('MAPPED', arm, s, n, 'of', 4 * len(W), 'tiles read twice; against px.infer', g)
def gap(X, Y, seg):
    """X (n starts, places) minus Y (m starts, places), unpaired: the larger error of places and of whole pieces, plus the starts' own, pooled over both arms (n + m - 2 free numbers); degrees of freedom by Welch-Satterthwaite -> difference, half width of the 95 % interval"""
    d = X.mean(0) - Y.mean(0); P = len(d); e1 = d.var(ddof=1) / P; g = sorted(set(seg)); G = len(g); r = d - d.mean(); e2 = sum(r[seg == k].sum() ** 2 for k in g) / P ** 2 * G / (G - 1); Q, dQ = (e2, G - 1) if e2 > e1 else (e1, P - 1)
    n, m = len(X), len(Y); a, b = X.mean(1), Y.mean(1); k = n + m - 2; v = float(((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / k * (1 / n + 1 / m); df = (Q + v) ** 2 / (Q ** 2 / dQ + v ** 2 / k); return float(d.mean()), float(T_.ppf(.975, df) * np.sqrt(Q + v))
def word(q, left):
    lo, hi = q[0] - q[1], q[0] + q[1]
    if lo > 0: return NAME if min(left.values()) > 0 else f'NOT SEEN (one piece carries it), up to {hi:+.3f} not excluded'
    return 'CHANGING LOOKS MAKE IT WORSE' if hi < 0 else 'NO GAIN, up to +.02' if hi < .02 else f'NOT SEEN, up to {hi:+.3f} not excluded'
def look(Z, key, carries, say=print):
    """one table -> the word (if it carries it) and the prints. The filed switch: plain readers of today's card and REAL1S's three must agree, else only today's count"""
    R = Z['reader'].astype(str).tolist(); A, seg, pl = Z['auc'], Z['seg'].astype(str), Z['place'].astype(str); np.isfinite(A).all() and len(set(pl)) == len(pl) or stop('a value is missing, or a place comes twice'); have = lambda a: [int(r.split('|')[1]) for r in R if r.split('|')[0] == a]; get = lambda a, S_: np.array([A[R.index(f'{a}|{s}')] for s in S_]).reshape(len(S_), A.shape[1]); K, P0, P1 = get('LOOKS', have('LOOKS')), get('OLDPLAIN', have('OLDPLAIN')), get('NEWPLAIN', have('NEWPLAIN')); f = lambda q: f'{q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}]'
    say(f'\n{key}: {len(pl)} places on {len(set(seg))} pieces; how often ink beats bare papyrus (.5 = guessing). SECOND LOOK'); [len(v) and say(f'   {n} {v.mean():.4f}   starts {dict(zip(have(a), np.round(v.mean(1), 4).tolist()))}') for a, n, v in (('LOOKS', 'changing looks (new)     ', K), ('NEWPLAIN', 'plain, same card (new)   ', P1), ('OLDPLAIN', 'plain, REAL1S (finished) ', P0))]
    if len(K) < 3 or len(P0) < 3: w = 'NOT TESTED: readers are missing'; say(w); return None, None, w
    c = gap(P1, P0, seg) if len(P1) > 1 else None; apart = c is not None and abs(c[0]) > c[1]; Y = P1 if apart else np.concatenate([P0, P1]) if len(P1) else P0; q = gap(K, Y, seg); d = K.mean(0) - Y.mean(0); left = {str(k): round(float(d[seg != k].mean()), 4) for k in sorted(set(seg))}; w = ('TOO FEW PLACES FOR A WORD' if len(pl) < 30 or len(set(seg)) < 6 else word(q, left)) if carries else None
    say('   no two new plain readers beside them: this program and card are not compared with the old ones, and that is said with the word' if c is None else f'   plain, new minus old: {f(c)}' + (' THEY DIFFER CLEARLY: only the new ones count, as filed' if apart else ': no clear difference, all count')); say(f'   changing looks minus plain ({len(Y)}): {f(q)} (95 %{"" if carries else ", a print"}); better at {int((d > 0).sum())} of {len(pl)} places; with one piece left out {left}'); len(P1) and say(f'   beside: against the new plain ones alone {f(gap(K, P1, seg))}; against the old ones alone {f(gap(K, P0, seg))}'); carries and say(f'WORD: {w}'); return q, left, w
def allowed(go, me): l = [q for q in open(go) if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q) and 'LOOK1 MAY BE READ' in q and me in q]; len(l) == 1 or stop("not exactly one line of the judge's with LOOK1 MAY BE READ and this file's md5")
def missing(out, home):
    """new readers without a map; one that came home but has no map may not be left out quietly"""
    m = [(a, s) for a, s in NEW if not os.path.exists(f'{out}/SEEN576__{a}__s{s}.json')]; q = [f'{a} {s}' for a, s in m if any(os.path.exists(f'{home}/T3__{a}__0B__s{s}.{e}') for e in ('pt', 'json'))]; q and stop(f'came home but have no map: {q}'); os.path.isdir(home) or stop('no such folder'); return m
def cmd_read(out, old, home, go):
    me = md5(MY); allowed(go, me); md5(X5.__file__) == PIN or stop('seen576.py changed'); E.pins(); os.path.exists(f'{out}/SCROLL_MOVED_LOOK1.npz') and stop('read already'); W = E.windows(); at = {i: j for j, (i, _) in enumerate(W)}; V, B, gone = {}, {}, missing(out, home); miss = [f'{a} {s}' for a, s in gone]
    for a, s in OLD + NEW:
        d = old if (a, s) in OLD else out; tag = f'{a}__s{s}'; f = f'{d}/SEEN576__{tag}.json'
        if (a, s) in gone: continue
        J = json.load(open(f)); J['windows'] == [i for i, _ in W] and J['code'] == (PIN if d == old else me) and all(md5(f'{d}/{k}__{tag}.npy') == J[k] for k in ('BUILT576', 'SEEN576') if k in J) and 'SEEN576' in J and len(J['as_judge']) == 2 and max(J['as_judge'].values()) <= 1e-6 and (d == old or J['weights'] == record(home, a, s)[1]) or stop(f'{a} {s}: not a map of this rule'); n = f"{'LOOKS' if a == 'RALLP_K' else 'OLDPLAIN' if d == old else 'NEWPLAIN'}__s{s}"
        for D, k in ((V, 'SEEN576'), (B, 'BUILT576')):
            if k in J: D[n] = (lambda z: (lambda i: np.asarray(z[at[i]])))(np.load(f'{d}/{k}__{tag}.npy', mmap_mode='r'))
    T = N.truths({f'{i:03d}': n for i, n in W}); print("LOOK1: 0814's 57 used windows, labels moved 8 px onto the ink, tiles of 576 px through the hole repair. SECOND LOOK. Missing readers:", miss or 'none')
    for q in ('SCROLL_MOVED', 'FAINT_MOVED', 'STRONG_MOVED'): r = S.table(V, *T[q]); np.savez(f'{out}/{q}_LOOK1.npz', **r); look(r, q, q == 'SCROLL_MOVED')
    if set(B) != set(V): print("\nholes in view: not printed, not every reader has that map"); return
    r = S.table(B, *T['SCROLL_MOVED']); np.savez(f'{out}/SCROLL_MOVED_holes_in_view_LOOK1.npz', **r); look(r, 'SCROLL_MOVED, holes in view', False)
def fake(r, gain, sd=.013, sp=.045, n=(4, 3, 2), shift=0., P=39, G=7):
    """made-up scores: every place its own quirk between the two ways (sp), every start its luck (sd), .03 a place and start; shift = the new card's plain readers lie off by so much"""
    seg = r.integers(0, G, P); seg[:G] = np.arange(G); q = r.normal(0, sp, P); mk = lambda k, m, u: .7 + m + u + r.normal(0, sd, (k, 1)) + r.normal(0, .03, (k, P)); a = [mk(n[0], gain, q), mk(n[1], 0., 0.), mk(n[2], shift, 0.)]; return dict(reader=np.array([f'{t}|{s}' for t, k in zip(('LOOKS', 'OLDPLAIN', 'NEWPLAIN'), n) for s in range(511, 511 + k)]), auc=np.concatenate(a), place=np.array([f'p{i}' for i in range(P)]), seg=seg.astype(str))
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); quiet = lambda *a: None; R = np.random.default_rng; W = lambda g, k, **q: look(fake(R([7, k]), g, **q), 'made up', True, quiet)[2]
    def halt(f):
        try: f(); return ''
        except SystemExit as x: return str(x)
    x = R(1).normal(0, 1, (4, 39)); y = R(2).normal(0, 1, (5, 39)); s1 = np.array([str(i) for i in range(39)]); q = gap(x, y, s1); d = x.mean(0) - y.mean(0); a, b = x.mean(1), y.mean(1); v = (3 * a.var(ddof=1) + 4 * b.var(ddof=1)) / 7 * (1 / 4 + 1 / 5); e = d.var(ddof=1) / 39; say('the interval by hand: every place its own piece, starts pooled, 7 free numbers', abs(q[0] - d.mean()) < 1e-12 and abs(q[1] - T_.ppf(.975, (e + v) ** 2 / (e ** 2 / 38 + v ** 2 / 7)) * (e + v) ** .5) < 1e-9)
    say('a planted gain of .08 is named, a loss of .08 too', W(.08, 1) == NAME and W(-.08, 1) == 'CHANGING LOOKS MAKE IT WORSE'); n = 1500; o = {g: [W(g, k) for k in range(n)] for g in (0., .03, .05)}; f = {g: np.mean([w == NAME for w in o[g]]) for g in o}; say(f'how often the good word comes at a true gain of 0 / .03 / .05: {f[0.]:.1%} / {f[.03]:.0%} / {f[.05]:.0%} (made-up noise: starts .013, places .045, pieces alike)', f[0.] <= .035); say(f"no gain at all: 'worse' in {np.mean([w == 'CHANGING LOOKS MAKE IT WORSE' for w in o[0.]]):.1%}, 'no gain' in {np.mean([w.startswith('NO GAIN') for w in o[0.]]):.0%}, 'not seen' in {np.mean([w.startswith('NOT SEEN') for w in o[0.]]):.0%}", np.mean([w == 'CHANGING LOOKS MAKE IT WORSE' for w in o[0.]]) <= .035)
    L = []; look(fake(R(3), .0, shift=.12), 'made up', True, L.append); L2 = []; look(fake(R(3), .0), 'made up', True, L2.append); say('if the new card reads otherwise with the plain recipe, only its own plain readers count', any('THEY DIFFER CLEARLY' in l for l in L) and any('minus plain (2)' in l for l in L) and any('minus plain (5)' in l for l in L2)); say('too few readers: no word', W(.08, 1, n=(2, 3, 2)).startswith('NOT TESTED') and W(.08, 1, n=(4, 2, 2)).startswith('NOT TESTED')); f3 = {g: np.mean([W(g, k, n=(3, 3, 0)) == NAME for k in range(n)]) for g in (0., .03, .05)}; say(f'three against the three old ones, if the money allows no more: {f3[0.]:.1%} / {f3[.03]:.0%} / {f3[.05]:.0%}', f3[0.] <= .035)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        me = md5(MY); l = f'2026-12-22 15:00:00 [the judge] -> lab scale128: LOOK1 MAY BE READ {me}\n'; p = lambda t: (open(f'{d}/GO', 'w').write(t), halt(lambda: allowed(f'{d}/GO', me)))[1]; say("only one unchanged line of the judge's opens it", p(l) == '' and all(p(t) for t in (l.replace(me, '0' * 32), l.replace('[the judge]', '[the lead]'), '', l + l, l.replace('LOOK1', 'SEEN576'))))
        open(f'{d}/T3__RALLP_K__0B__s511.pt', 'wb').write(b'x'); J = dict(arm='RALLP_K', seed=511, steps=STEPS, code=TRAINER, weights=md5(f'{d}/T3__RALLP_K__0B__s511.pt')); r = lambda **q: (json.dump({**J, **q}, open(f'{d}/T3__RALLP_K__0B__s511.json', 'w')), halt(lambda: record(d, 'RALLP_K', 511)))[1]; say('the right record passes; another arm, start, length, trainer or other weights stop', r() == '' and all(r(**q) for q in (dict(arm='RALLP_S'), dict(seed=512), dict(steps=6), dict(code='0'), dict(weights='0'))))
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        os.makedirs(f'{d}/o'); os.makedirs(f'{d}/h'); put = lambda f: open(f'{d}/{f}', 'w').close(); [(put(f'h/T3__{a}__0B__s{s}.pt'), put(f'o/SEEN576__{a}__s{s}.json')) for a, s in NEW[:3]]; a = missing(f'{d}/o', f'{d}/h'); put('h/T3__RALLP_S__0B__s514.pt'); say('a reader that never came home is left out with its name; one that came home without a map stops the read', a == NEW[3:] and 'RALLP_S 514' in halt(lambda: missing(f'{d}/o', f'{d}/h')) and halt(lambda: missing(f'{d}/o', f'{d}/x')) != '')
    SN, px, a2, torch = X5.ready(); g = R(5); torch.manual_seed(4); net = px.build_net(a2.NETS['HS']).eval(); v = g.integers(90, 160, (17, 1024, 1024)).astype(np.uint8); v[:, 300:380, 300:700] = 0; f = np.zeros((1024, 1024), bool); f[64:960, 64:960] = True; a, b, m = X5.tiles(net, torch, SN, v, (125., 35.), f); q, k = repaired(net, torch, SN, v, (125., 35.), f); say(f'repaired() gives the bits of seen576.py on made-up papyrus, {k} of 4 tiles with a hole', np.array_equal(q, b, equal_nan=True) and k == m and 0 < m < 4 and not np.array_equal(a, b, equal_nan=True)); all(md5(p).startswith(c) for p, c in FAST.items()) or stop('fastcpu changed'); sys.path.append(SP); import fastcpu as FC
    with FC.fast(): z, _ = repaired(net, torch, SN, v, (125., 35.), f)
    e = float(np.nanmax(np.abs(X5.sig(z) - X5.sig(b)))); say(f"through lab speed's fast way the chance of ink differs by {e:.1e} at most; calls {FC.COUNT}", e <= 1e-5 and FC.COUNT['conv apple'] > 0 and np.array_equal(repaired(net, torch, SN, v, (125., 35.), f)[0], b, equal_nan=True))
    md5(X5.__file__) == PIN or stop('seen576.py changed'); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(map=cmd_map, read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
