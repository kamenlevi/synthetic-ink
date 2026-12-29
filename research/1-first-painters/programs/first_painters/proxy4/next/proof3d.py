"""THE PROOF, STEP 2 (the test rules, (90)): do 3D readers trained only on paint read REAL 0814 ink moved away from its place at least 80 % as well as readers trained on real letters? DEVELOPMENT ONLY: 'DONE' needs one V2 look with fresh seeds.
Letters and spots: away_pairs2.py. SEL is read by every cell; H1A (1A's training half) only by 1B's readers, H1B only by 1A's; a window or a place of a reader's training half is refused. Versions of a crop, score and context as away3d.py. Both pasted patches (donor's and letter's K + 8 px) come from the letter's window; for a target in another window both are carried there by the reader's own window statistics (px.norm_stats: centre, scale), rounded, clipped.
  INK AWAY FROM PLACE = tgtink - tgtfill (DECIDES)   FILL ALONE = tgtfill - target   |  same-window letters only: PLACE WITHOUT INK = ownfill - tgtfill, AT ITS PLACE = own - tgtfill
  declare SEAL.json DEVLIST.json        the XS readers of this seal become DEVELOPMENT READERS, never scored at V2; written once, before any of them sees a real letter
  score PACK PAIRS_P2.npz SPLIT3 WEIGHTS SEAL.json OUT --device D [--dev DEVLIST.json] [--go F] [--limit N] [--dry]      names and times only. A paint arm needs --dev and every weight's md5 in it
  sealr WEIGHTS SEAL.json 1A            md5 seal of the real-ink readers of cell 1A when they are back
  yard OUT_R SEAL_R[,SEAL_R2]           real-ink readers only: the yardstick and the power. May be repeated as letters are added
  proof OUT_R SEAL_R[,SEAL_R2] OUT_P SEAL_P RESULT.json      the ONE reading of the paint readers; refuses if RESULT exists
STATISTICS: 'places' decides (strengths pooled, letters equal in a place, a place weighs sqrt(letters)); a place's value = mean over the cells that read it; range ends 97.5 % = places redrawn and each cell's own seeds, each with its own t (rule59's ADDC, extended to cells that read different places)."""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, away3d as W; from scipy import stats
T3, A, AS, AP, G33 = W.T3, W.A, W.AS, W.AP, W.G33; cg5, VER, stop = W.cg5, W.VER, W.stop; READS = dict(SEL=('0B', '1A', '1B'), H1A=('1B',), H1B=('1A',)); MIX = np.array([.45, .35, .20]); LINES = {'INK AWAY FROM PLACE': ('tgtink', 'tgtfill', 0), 'FILL ALONE': ('tgtfill', 'target', 0), 'PLACE WITHOUT INK': ('ownfill', 'tgtfill', 1), 'AT ITS PLACE': ('own', 'tgtfill', 1)}; BAR = .8
TAG = "Development, not a result. H letters: A's test letters (A scored them; A's faint hint came from them)."
def declare(sl, out):
    os.path.exists(out) and stop('declared already'); Z = json.load(open(sl)); Z['arm'] == 'XS' or stop('XS only'); json.dump(dict(what='DEVELOPMENT READERS (the test rules: may see real public TRAIN letters in the proof of 0814; never scored at V2', weights=Z['weights'], seal=A.md5f(sl), dry=Z['dry'], when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('DECLARED', len(Z['weights']), A.md5f(out))
def sealr(w, out, cell, seeds='4'):
    """seal of one more cell's real-ink readers, by the filed seal of score3d.py"""
    import score3d as Q; cell in ('1A',) or stop('cell'); Q.A.CELLS = (cell,); Q.seal(w, out, 'RP', seeds)
def versions(V, TV, K, own, don, tgt, s0, s1):
    """V, s0: the letter's window and its (centre, scale); TV, s1: the target's"""
    Km = AS.sdist(K) <= AS.MPX; cut = lambda X, q: np.array(X[:, q[0]:q[0] + 160, q[1]:q[1] + 160]); o, d, t = cut(V, own), cut(V, don), cut(TV, tgt); carry = (lambda x: x) if TV is V else (lambda x: np.clip(np.rint((x.astype(np.float64) - s0[0]) / s0[1] * s1[1] + s1[0]), 0, 255).astype(np.uint8)); put = lambda b, x: (lambda z: (z.__setitem__((slice(None), Km), x[:, Km]), z)[1])(b.copy()); return dict(own=o, target=t, ownfill=put(o, d), tgtfill=put(t, carry(d)), tgtink=put(t, carry(o)))
def score(a):
    Z = json.load(open(a.seal)); arm = Z['arms'][0] if 'arms' in Z else Z['arm']; names = Z['weights']
    if arm != 'RP': dv = json.load(open(a.dev)) if a.dev else stop(f'{arm}: a paint reader needs the filed list of development readers'); all(dv['weights'].get(n) == h for n, h in names.items()) and dv['dry'] == Z['dry'] or stop('a paint reader that is not on the list')
    Z['dry'] and not a.dry and stop('a dry seal'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); a.limit and not a.dry and stop('--limit only with --dry'); A.md5f(a.split) == Z['split'] or stop('other split')
    import torch; torch.set_num_threads(2); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); Q = np.load(a.pairs); str(Q['code']) == A.md5f(f'{H}/away_pairs2.py') or stop('pairs of another code'); SP = json.load(open(a.split)); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; PK = {}; get = lambda s, f: PK.setdefault((s != 'SEL', f), None) or PK.__setitem__((s != 'SEL', f), cg5.Pack(a.pack, f, 'inner' if s == 'SEL' else 'train')) or PK[s != 'SEL', f]; os.makedirs(a.out, exist_ok=True); st, blank = {}, {}
    def stat(k):
        if k not in st: P = PK[k[:2]]; D = type('D', (), dict(V=staticmethod(lambda n: P.sv[P.names.index(n)]), P=staticmethod(lambda n: P.pap[P.names.index(n)]))); st[k] = px.norm_stats(D, [P.names[k[2]]], {})[0]; blank[k] = px.allow_of(P.t[k[2]], P.pap[k[2]])
        return st[k]
    keep = np.arange(len(Q['set'])); keep = np.random.default_rng(1).permutation(keep)[:a.limit] if a.limit else keep; L = {}
    for i in keep:
        s = str(Q['set'][i]); f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, Q['rows'][i]); P = get(s, f); d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or stop('letter differs from the list'); P.names[w] == str(Q['win'][i]) and P.names[tw] == str(Q['twin'][i]) and comp[P.names[w]] == comp[P.names[tw]] or stop('window differs from the list'); tw != w or AP.apart(AS.sdist(K), (dy, dx), (ty, tx)) or stop('donor and target touch'); kw, kt = (s != 'SEL', f, w), (s != 'SEL', f, tw); V = P.sv[w]; L[int(i)] = (s, kw, kt, K, versions(V, V if tw == w else P.sv[tw], K, (y, x), (dy, dx), (ty, tx), stat(kw), stat(kt)), dict(own=(kw, (y, x)), ownfill=(kw, (y, x)), target=(kt, (ty, tx)), tgtfill=(kt, (ty, tx)), tgtink=(kt, (ty, tx))))
    for n, h in names.items():
        fp = f'{a.out}/PROOF__{n}.npz'; c = n.split('__')[2]
        if os.path.exists(fp): print('done already', n); continue
        A.md5f(f'{a.weights}/{n}.pt') == h or stop(f'{n} is not the sealed weight'); mine = [i for i in L if c in READS[L[i][0]]]; tr = set(SP['cells'][c]['train']); wi = {str(Q[k][i]) for i in mine for k in ('win', 'twin')}; wi & tr and stop('a scored window is in training'); hw = {comp[str(Q['win'][i])] for i in mine if L[i][0] != 'SEL'}; hw & {comp[x] for x in tr} and stop('a cross-half place is in training')
        t = time.time(); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); X = np.full((len(VER), len(mine)), np.nan)
        for k in sorted({L[i][5][v][0] for i in mine for v in VER}):
            V = np.asarray(PK[k[:2]].sv[k[2]]); sb = np.sort(px.smooth(px.infer(m, V, st[k], a.device))[blank[k]])
            for q, i in enumerate(mine):
                for v, name in enumerate(VER):
                    kk, (y, x) = L[i][5][name]
                    if kk != k: continue
                    y0, y1, x0, x1 = G33.box(y, x); cr = np.array(V[:, y0:y1, x0:x1]); s = (slice(y - y0, y - y0 + 160), slice(x - x0, x - x0 + 160)); cr[(slice(None),) + s] = L[i][4][name]; X[v, q] = float(px.rank_in(sb, px.smooth(px.infer(m, cr, st[k], a.device))[s][L[i][3]]).mean())
        np.isfinite(X).all() or stop('a score is missing'); np.savez(fp[:-4] + '.tmp.npz', X=X, letter=np.array(mine), b=Q['rows'][mine, 1], comp=Q['comp'][mine], set=Q['set'][mine], same=Q['rows'][mine, 3] == Q['rows'][mine, 9], meta=json.dumps(dict(run=n, weights=h, pairs=A.md5f(a.pairs), scorer=A.md5f(os.path.abspath(__file__)), dry=a.dry))); os.replace(fp[:-4] + '.tmp.npz', fp); print(f'scored {n}: {len(mine)} letters in {time.time() - t:.0f} s', flush=True)
def load(out, seals):
    """{cell: {seed: scores}}"""
    R, pr = {}, set()
    for sl in seals.split(','):
        Z = json.load(open(sl))
        for n, h in Z['weights'].items(): z = dict(np.load(f'{out}/PROOF__{n}.npz')); e = json.loads(str(z['meta'])); e['weights'] == h and e['dry'] == Z['dry'] and e['scorer'] == A.md5f(os.path.abspath(__file__)) or stop(f'{n}: score of another weight, mode or code'); pr.add(e['pairs']); R.setdefault(n.split('__')[2], {})[int(n.split('__s')[1])] = z
    len(pr) == 1 or stop('scored on different letter lists'); return R
def table(R, line, sets=None, same=None, pool=True):
    """places, N (places, bins), {cell: (seeds, places, bins)}; nan where a cell does not read a place"""
    a, b, only = LINES[line]; S = {c: {s: (z['X'][VER.index(a)] - z['X'][VER.index(b)], z) for s, z in q.items()} for c, q in R.items()}; keep = lambda z: np.isin(z['set'], sets or list(READS)) & (z['same'] if only else np.ones(len(z['same']), bool) if same is None else z['same'] == same); places = sorted({x for q in S.values() for _, z in q.values() for x in z['comp'][keep(z)]}); nb = 1 if pool else 3; N = {}; D = {}
    for c, q in S.items():
        D[c] = []
        for s in sorted(q): v, z = q[s]; k = keep(z); g = np.array([places.index(x) for x in z['comp'][k]], int); bn = z['b'][k] * (not pool); n = np.zeros((len(places), nb)); m = n.copy(); np.add.at(n, (g, bn), 1); np.add.at(m, (g, bn), v[k]); D[c].append(np.where(n > 0, m / np.maximum(n, 1), np.nan)); N[c] = n
        D[c] = np.array(D[c])
    for c in N:
        for d in N: q = (N[c].sum(1) > 0) & (N[d].sum(1) > 0); (N[c][q] == N[d][q]).all() or stop('cells read other letters of one place')
    return places, np.max([N[c] for c in N], 0), D
def est(N, D, how='places', lv=.975, nb=4000):
    """value, half-width, effective places, parts"""
    w = (N if how == 'letters' else np.sqrt(N)); mix = np.ones(1) if N.shape[1] == 1 else MIX * (N.sum(0) > 0); mix = mix / mix.sum(); E = sum(np.isfinite(d[0]) for d in D.values()); v = sum(np.nan_to_num(d.mean(0)) for d in D.values()) / np.maximum(E, 1); lev = lambda n: (lambda s: ((n @ (w * v)) / np.maximum(s, 1e-12) * mix * (s > 0)).sum(1) / np.maximum((mix * (s > 0)).sum(1), 1e-12))(n @ w); co = w / np.maximum(w.sum(0), 1e-12) * mix; me = 1 / (co.sum(1) ** 2).sum(); B = np.random.default_rng(59).multinomial(len(N), np.full(len(N), 1 / len(N)), nb).astype(float); vp = lev(B).var() * me / (me - 1) if me > 1 else np.nan; y = {c: np.nansum(d * co / np.maximum(E, 1), (1, 2)) for c, d in D.items()}; x = np.array([q.var(ddof=1) / len(q) for q in y.values()]); k = np.array([len(q) for q in y.values()]); vs = x.sum(); df = vs ** 2 / max((x ** 2 / (k - 1)).sum(), 1e-30); tp = stats.t.ppf(lv, me - 1) if me > 1 else np.nan; return float(lev(np.ones((1, len(N))))[0]), float(np.sqrt(tp ** 2 * vp + stats.t.ppf(lv, df) ** 2 * vs)), float(me), (vp, vs, me, df)
ln = lambda r: f'{r[0]:+.3f} [{r[0] - r[1]:+.3f}, {r[0] + r[1]:+.3f}]'
def power(r):
    """chance that [P - .8 R] has its lower end above 0 if P truly equals R: same places hard / unrelated places"""
    v, (vp, vs, me, df) = r[0], r[3]; o = []
    for k in ((1 - BAR) ** 2, 1 + BAR ** 2): c = np.sqrt(stats.t.ppf(.975, me - 1) ** 2 * k * vp + stats.t.ppf(.975, df) ** 2 * (1 + BAR ** 2) * vs); o.append(float(stats.norm.cdf(((1 - BAR) * v - c) / np.sqrt(k * vp + (1 + BAR ** 2) * vs))))
    return o
def lines(R, who):
    s_ = [s for s in READS if any((z['set'] == s).any() for q in R.values() for z in q.values())]; n_ = 'INK AWAY FROM PLACE'; r = {}
    for tag, kw in [('pooled', {})] + ([('33 windows only, letters A never scored', dict(sets=['SEL']))] if len(s_) > 1 else []) + [(f'{s} only', dict(sets=[s])) for s in s_ if s != 'SEL'] + [('target in the own window', dict(same=True)), ('target in another window', dict(same=False))]:
        p, N, D = table(R, n_, **kw)
        if len(p) < 4: print(f'  {who} {n_}, {tag}: {int(N.sum())} letters on {len(p)} places, too few'); continue
        r[tag] = est(N, D); print(f'  {who} {n_}, {tag}: {int(N.sum())} letters, {len(p)} places ({r[tag][2]:.1f} effective): {ln(r[tag])}')
    for how in ('letters', 'mix'): p, N, D = table(R, n_, pool=how != 'mix'); z = est(N, D, how); print(f'     beside it, weighting {how}: {ln(z)} ({z[2]:.1f} effective places)')
    p, N, D = table(R, n_, pool=False)
    for b, n in enumerate(('faint', 'middle', 'strong')):
        k = N[:, b] > 0
        if k.sum() >= 4: z = est(N[k][:, [b]], {c: d[:, k][:, :, [b]] for c, d in D.items()}); print(f'     {n} letters alone: {int(N[k, b].sum())} on {int(k.sum())} places: {ln(z)}')
    for l in list(LINES)[1:]: p, N, D = table(R, l); r[l] = est(N, D); print(f'  {who} {l}{" (same-window letters)" if LINES[l][2] else ""}: {int(N.sum())} letters, {len(p)} places: {ln(r[l])}')
    return r
def yard(out, seals):
    R = load(out, seals); print(f"YARDSTICK, readers trained on real letters, cells {sorted(R)}, real 0814 letters moved away from their place; 97.5 % ends. {TAG}"); r = lines(R, 'R'); v = r['pooled']; p = power(v); print(f"  {'yardstick reads ink (lower end above +.05)' if v[0] - v[1] > .05 else 'YARDSTICK TOO WEAK, not decided'}. POWER of 'P at least 80 % of R' if P truly equals R: {p[0]:.0%} if both find the same places hard, {p[1]:.0%} if unrelated; the lower one counts, under 50 % a fail reads: can't tell at this size"); return R, v, p
def proof(out, seals, outp, sealp, res):
    os.path.exists(res) and stop('the paint readers are read once'); R, v, p = yard(out, seals); P = load(outp, sealp); set(P) >= set(R) or stop('cells differ'); P = {c: P[c] for c in R}; ref = [(c, s) for c in R for s in R[c]]
    for c in R: sorted(P[c]) == sorted(R[c]) or stop(f'{c}: other seed numbers'); [(P[c][s]['letter'] == R[c][s]['letter']).all() or stop('other letters') for s in R[c]]
    print('PAINT-TRAINED READERS, the same letters, cells and seed numbers.'); rp = lines(P, 'P'); D = {c: {s: dict(P[c][s], X=P[c][s]['X'] - BAR * R[c][s]['X']) for s in R[c]} for c in R}; O = {}
    for tag, kw in (('pooled', {}), ('33 windows only, letters A never scored', dict(sets=['SEL']))): q, N, d = table(D, 'INK AWAY FROM PLACE', **kw); O[tag] = est(N, d); print(f"  {'DECIDES ' if tag == 'pooled' else '  beside it, '}[P - {BAR} x R], {tag}: {ln(O[tag])}")
    q, N, d = table({c: {s: dict(P[c][s], X=P[c][s]['X'] - R[c][s]['X']) for s in R[c]} for c in R}, 'INK AWAY FROM PLACE'); e = est(N, d); z = O['pooled']; ok = z[0] - z[1] > 0; weak = v[0] - v[1] <= .05; word = "YARDSTICK TOO WEAK: can't tell" if weak else 'PARITY LINE MET (development); (85) 1.3 and 1.4 still decide' if ok else 'CLEARLY BELOW 80 % of real-ink readers (the whole range is under 0)' if z[0] + z[1] < 0 else "can't tell at this size" if min(p) < .5 else 'PARITY LINE NOT MET'; b_ = rp['pooled']; w_ = rp['PLACE WITHOUT INK']; sec = 'paint-trained readers read real 0814 ink away from its place, above chance' if b_[0] - b_[1] > 0 else 'paint-trained readers are not shown to read real 0814 ink'; sec += f' ({ln(b_)}); their place without ink {ln(w_)}'; print(f"  P - R: {ln(e)}{'; at or above real labels' if e[0] >= 0 else ''}\n  WORD: {word}\n  SECOND WORD, report-only: {sec}"); json.dump(dict(R=v[:3], P=rp['pooled'][:3], parity={k: x[:3] for k, x in O.items()}, diff=e[:3], power=p, word=word, second=sec, code=A.md5f(os.path.abspath(__file__))), open(res, 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'score': p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'pairs', 'split', 'weights', 'seal', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--dev'); p.add_argument('--go'); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); score(p.parse_args())
    elif c in ('declare', 'sealr', 'yard', 'proof'): globals()[c](*sys.argv[2:])
    else: stop('unknown command')
