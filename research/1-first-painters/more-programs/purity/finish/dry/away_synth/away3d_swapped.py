"""INK AWAY FROM PLACE and PLACE WITHOUT INK for the 3D HS reader (the test rules-2), on real letters of the 33 selection windows. Masks, fill and target rule are lab place's (place_faces.py 3518e6f8): m = 8 px, Km = K + m, donor and target = the first pair of bare spots in the letter's OWN window whose K + m areas are at least 8 px apart (away_pairs.py; the checker, 14:51: overlapping spots would credit the seam to the ink); letters without a pair are left out and counted.
  ownfill = own crop with Km from the donor | tgtfill = target with Km from the donor | tgtink = target with Km from the own crop | own, target = untouched
  INK AWAY FROM PLACE = tgtink - tgtfill    PLACE WITHOUT INK = ownfill - tgtfill    FILL ALONE = tgtfill - target (report-only)    AT ITS PLACE = own - tgtfill (report-only)
Score of a crop = its smoothed map on K ranked among the window's blank px (px.allow_of, untouched window), mean over K; the crop pasted into its window with at least 64 px of context (glass33.box).
  seal-free reading needs the seals of the weights: every weight's md5 is checked against its seal.
  score PACK PAIRS.npz SPLIT3.json WEIGHTS SEAL.json OUT --device D [--go F] [--limit N] [--dry]     one npz a reader; prints names and times only. REAL-INK READERS ONLY: a paint arm is refused by name (the test rules) until the judge lifts that in writing; then this file is changed, filed and gets a new md5. Refuses if a scored window is in a reader's training list
  yard OUT SEAL.json letters|places|mix                       real-ink readers: both lines per scroll, and the power of the 80 % line BEFORE any paint reader is read
Places = the surface pieces of LIST_ea1.json ('comp'); range ends 97.5 %, rule59's ADDC and ADD, both printed. FOUR WEIGHTINGS of the letters are printed, ONE decides, named on the command line, ruled by the judge before any score: 'letters' = every letter equal; 'places' = strengths pooled, a place counts by the square root of its letters (rule59's place weight); 'mix' = the filed .45 / .35 / .20; and each strength alone."""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, fam3d as F, away_spots as AS, away_pairs as AP, glass33 as G33, rule59 as R59; from scipy import stats
T3, A = F.T3, F.A; cg5, items3 = AS.cg5, AS.items3; REAL = ('RP',); VER = ("own", "target", "ownfill", "tgtink", "tgtfill"); SEL = f'{os.path.dirname(os.path.dirname(os.path.dirname(H)))}/data/proxy4/LIST_ea1.json'
LINES = {'INK AWAY FROM PLACE': ('tgtink', 'tgtfill'), 'PLACE WITHOUT INK': ('ownfill', 'tgtfill'), 'FILL ALONE (report-only)': ('tgtfill', 'target'), 'AT ITS PLACE (report-only)': ('own', 'tgtfill')}
def stop(x): sys.exit('REFUSED: ' + x)
def versions(V, K, own, don, tgt):
    """five float-free crops (17, 160, 160) of one letter"""
    Km = AS.sdist(K) <= AS.MPX; cut = lambda q: np.array(V[:, q[0]:q[0] + 160, q[1]:q[1] + 160]); o, d, t = cut(own), cut(don), cut(tgt); put = lambda base, src: (lambda z: (z.__setitem__((slice(None), Km), src[:, Km]), z)[1])(base.copy()); return dict(own=o, target=t, ownfill=put(o, d), tgtfill=put(t, d), tgtink=put(t, o)), dict(own=own, target=tgt, ownfill=own, tgtfill=tgt, tgtink=tgt)
def score(a):
    Z = json.load(open(a.seal)); bad = [x for x in Z['arms'] if x not in REAL]; bad and stop(f'{bad}: no paint reader sees a real letter (filed (71)) until the judge lifts it in writing'); Z['dry'] and not a.dry and stop('a dry seal'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); a.limit and not a.dry and stop('--limit only with --dry')
    import torch; torch.set_num_threads(2); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); S = np.load(a.spots); str(S['code']) == A.md5f(f'{H}/away_pairs.py') or stop('pairs of another code'); R, Q = S['rows'], S['pair']; keep = np.flatnonzero(Q[:, 0, 0] >= 0); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] or stop('other split'); [set(SP['cells'][n.split('__')[2]]['train']) & set(S['win'][keep].tolist()) and stop('a scored window is in training') for n in Z['weights']]; keep = np.random.default_rng(1).permutation(keep)[:a.limit] if a.limit else keep; J = json.load(open(SEL))['windows']; PK = {f: cg5.Pack(a.pack, f, 'inner') for f in (0, 1)}; os.makedirs(a.out, exist_ok=True); L = []
    for i in keep:
        f, b, j, w, y, x, n = map(int, R[i][:7]); d = PK[f].pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or stop('letter differs from the list'); AP.apart(AS.sdist(K), Q[i][0], Q[i][1]) or stop('donor and target touch'); L.append((f, w, K, versions(PK[f].sv[w], K, (y, x), tuple(map(int, Q[i][0])), tuple(map(int, Q[i][1])))))
    need = sorted({(f, w) for f, w, *_ in L}); st, blank = {}, {}
    for f, w in need: P = PK[f]; D = type('D', (), dict(V=staticmethod(lambda n, P=P: P.sv[P.names.index(n)]), P=staticmethod(lambda n, P=P: P.pap[P.names.index(n)]))); st[f, w] = px.norm_stats(D, [P.names[w]], {})[0]; blank[f, w] = px.allow_of(P.t[w], P.pap[w])
    com = np.array([J[PK[f].names[w]]['comp'] for f, w, *_ in L]); sc = np.array([PK[f].w[w]['sample'] for f, w, *_ in L])
    for n, h in Z['weights'].items():
        fp = f'{a.out}/AWAY__{n}.npz'
        if os.path.exists(fp): print('done already', n); continue
        A.md5f(f'{a.weights}/{n}.pt') == h or stop(f'{n} is not the sealed weight'); t = time.time(); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); X = np.full((len(VER), len(L)), np.nan)
        for k in need:
            f, w = k; V = np.asarray(PK[f].sv[w]); sb = np.sort(px.smooth(px.infer(m, V, st[k], a.device))[blank[k]])
            for i, (f_, w_, K, (C, at)) in enumerate(L):
                if (f_, w_) != k: continue
                for v, name in enumerate(VER):
                    y, x = at[name]; y0, y1, x0, x1 = G33.box(y, x); c = np.array(V[:, y0:y1, x0:x1]); s = (slice(y - y0, y - y0 + 160), slice(x - x0, x - x0 + 160)); c[(slice(None),) + s] = C[name]; X[v, i] = float(px.rank_in(sb, px.smooth(px.infer(m, c, st[k], a.device))[s][K]).mean())
        np.isfinite(X).all() or stop('a score is missing'); np.savez(fp[:-4] + '.tmp.npz', X=X, letter=keep, b=R[keep, 1], comp=com, sample=sc, meta=json.dumps(dict(run=n, weights=h, spots=A.md5f(a.spots), scorer=A.md5f(os.path.abspath(__file__)), dry=a.dry))); os.replace(fp[:-4] + '.tmp.npz', fp); print(f'scored {n} in {time.time() - t:.0f} s', flush=True)
def tables(out, Z, arm, line, keep, pool=False):
    """rule59 table (cells, seeds, places, 3) of one line for one arm"""
    o, cells, seeds, ref = [], [], [], None; names = sorted(n for n in Z['weights'] if n.split('__')[1] == arm); cells = sorted({n.split('__')[2] for n in names}); k = len(names) // len(cells)
    for n in names:
        z = np.load(f'{out}/AWAY__{n}.npz'); e = json.loads(str(z['meta'])); e['weights'] == Z['weights'][n] and e['dry'] == Z['dry'] and e['scorer'] == A.md5f(os.path.abspath(__file__)) or stop(f'{n}: score of another weight, mode or code'); q = z['letter'].tolist(); ref = ref or q; q == ref or stop('other letters'); ok = np.ones(len(q), bool) if keep is None else z['sample'] == keep; P = sorted(set(z['comp'].tolist())); a, b = (z['X'][VER.index(v)] for v in LINES[line]); v, N = R59.table((a - b)[ok], np.array([P.index(x) for x in z['comp'][ok]]), (z['b'] * (not pool))[ok], len(P)); o.append(v)
    g = N.sum(1) > 0; return np.array(o).reshape(len(cells), k, len(N), 3)[:, :, g], N[g]
def fmt(r): return f"{r['v']:+.3f} [{r['v'] - r['addc']:+.3f}, {r['v'] + r['addc']:+.3f}] (ADD {r['v'] - r['add']:+.3f}, {r['v'] + r['add']:+.3f})"
def rule(X, N, how): u = R59.Rule(dict(RP=X), N); u.W = N.astype(float) if how == 'letters' else u.W; return u
def lines(out, Z, l, s):
    """{weighting: (rule, bins, N)}"""
    X, N = tables(out, Z, 'RP', l, s); Y, M = tables(out, Z, 'RP', l, s, True); B = tuple(np.flatnonzero(N.sum(0) > 0).tolist()); O = dict(letters=(rule(Y, M, 'letters'), (0,), M), places=(rule(Y, M, 'places'), (0,), M), mix=(rule(X, N, 'mix'), B, N)); return O | {n: (rule(X[:, :, N[:, b] > 0], N[N[:, b] > 0], 'letters'), (b,), N[N[:, b] > 0]) for b, n in enumerate(('faint', 'middle', 'strong')) if (N[:, b] > 0).sum() >= 4}
def power(u, B, v):
    y, z, me, vp, s1, s2, dc = u.parts(u.X['RP'], B); q = [np.sqrt(x) for x in (vp * .04 + s2 * 1.64, vp * 1.64 + s2 * 1.64)]; tc = [np.sqrt(stats.t.ppf(.975, me - 1) ** 2 * k * vp + stats.t.ppf(.975, dc) ** 2 * 1.64 * s2) for k in (.04, 1.64)]; return [float(stats.norm.cdf((.2 * v - c) / s)) for c, s in zip(tc, q)]
def yard(out, sl, DECIDE):
    DECIDE in ('letters', 'places', 'mix') or stop('unknown weighting'); Z = json.load(open(sl)); print(f"{'DRY, NOT A RESULT. ' if Z['dry'] else ''}YARDSTICK, real-ink readers {sorted(Z['weights'])[0].split('__')[1]}, real letters moved away from their place. Share of blank px a letter beats, difference; 97.5 % ends by ADDC. Deciding weighting: {DECIDE}.")
    for s in ('PHerc0814', 'PHerc0139'):
        for l in LINES:
            for how, (u, B, N) in lines(out, Z, l, s).items():
                if l != 'INK AWAY FROM PLACE' and how != DECIDE: continue
                r = u.bound('RP', bins=B); print(f"  {s} {l:27s} {'DECIDES ' if how == DECIDE and l == 'INK AWAY FROM PLACE' else ''}{how}: {int(N.sum()) if len(B) > 1 or how in ('letters', 'places') else int(N[:, B[0]].sum())} letters, {len(N)} places ({r['places']:.1f} effective): {fmt(r)}")
                if l == 'INK AWAY FROM PLACE' and how == DECIDE: p = power(u, B, r['v']); print(f"      {'yardstick reads ink (lower end above +.05)' if r['v'] - r['addc'] > .05 else 'YARDSTICK TOO WEAK, not decided'}. POWER of 'P at least 80 % of R' if P truly equals R: {p[0]:.0%} if P and R find the same places hard, {p[1]:.0%} if their places are unrelated; the lower one counts, under 50 % a fail reads: can't tell at this size")
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'score': p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'spots', 'split', 'weights', 'seal', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); score(p.parse_args())
    elif c == 'yard': yard(*sys.argv[2:5])
    else: stop('unknown command; the paint line [P - .8 R] gets its own filing')
