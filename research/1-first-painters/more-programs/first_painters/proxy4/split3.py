"""
Writes grounds/GROUND_NAME/: SPLIT3.json, letters (units3_f*.pkl) and pack/ = manifest of the windows in use + links to v5's pack. Excluded windows (the judge the test rules: split B) are an input, may be an empty list, and are used for nothing: no letter, no blank papyrus, no test.
'surface' also drops every window that shares >= 1 % of its surface with one of them, either direction; 'names' drops the listed windows only.
Windows = v5's folds 58cb8e63 without BOTH inner sets. Each fold is cut into halves by surface component ('comp' = windows chained at >= 1 % surface, the units of folds_v5.py), 20,000 seeded draws, best balance of the scorer's letters per bin (8 strong, 4 mid, 1 faint),
then of the number of windows; the first draw in that order whose halves are also < 1 % against each other's UNION is taken (components only guarantee < 1 % per pair). No window is dropped. Cell fX: reader trains on half X, is tested on the other half; the painter is v5's model of the OTHER fold.
Asserted with TUNERS's dense hit lists (winleak.Leak, 4 voxels, the same files folds_v5.py uses), union, both directions, < 1 %: reader training | test; painter training + its inner windows | reader training and test; every window | the listed DEV windows (v5_supply.py's definition; the judge the test rules), TEST A + B, the 55 common TEST, the 17 extra TEST, the 34 reserve windows.
Reserve SEGMENTS: no window lies on one (asserted). Surface shared with one is measured and printed, window by window."""
import sys, os, re, ast, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import a3data as A; sys.path.insert(0, 'LABS/TUNERS/code')
S = A.S; A8 = 'LABS/READERWORK/ds'; FG = 'LABS/TUNERS'; R2 = 'LABS/checks/work/out/reserve_1215/LIST_92d.txt'; PK = f'{S}/data/cgen5/pack'; FO = f'{S}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json'; DV = 'DISK/prizes_renders/READERWORK8/devdata/FETCH_DEV.json'; SEED, DRAWS = 20261216, 20000
PINS = {FO: '58cb8e63fb5ee06ddd8d71769696c081', f'{PK}/MANIFEST_V5.json': 'd5f670278f7ac87e060b37027d1c19a0', f'{PK}/STORES.json': 'c6613df7b9be73e4a0276c49d6ffdb81', f'{FG}/data/WINHITS_00P2.npz': '91f55928', f'{FG}/data/WINHITS_0139.npz': '8d119b5d', f'{FG}/data/WINHITS_0814.npz': 'd9800b1b', f'{FG}/code/winleak.py': '22296bac', f'{A8}/LIST_b0c.json': '1da6cdbcf57055debbbb2dcf4c488542', R2: 'fed8f5a6', f'{A8}/armd/OPTIONB.json': 'acf12f4f', f'{FG}/data/FRESH_SPLIT_14A.json': '04d3afa8790fbd696d191a317fb468b3', DV: 'c5637c6e0703a4e1bdca5c6c759a926d'}
def main(name, xf, xm, mode, root=A.GROUND):
    OUT = f'{root}/{name}'; assert mode in ('surface', 'names'); assert A.md5f(xf) == xm, 'exclude list: md5 differs'; X = json.load(open(xf)); assert not os.path.exists(f'{OUT}/SPLIT3.json'), 'this ground exists already'; os.makedirs(f'{OUT}/pack', exist_ok=True)
    for p, m in PINS.items(): assert A.md5f(p).startswith(m), p
    cg5, px, a2, run = A.frozen(); from winleak import Leak; J = json.load(open(FO)); I = J['window_info']; M = json.load(open(f'{PK}/MANIFEST_V5.json')); inner = {f: set(q['inner']) for f, q in J['folds'].items()}; D = {f: A.Data(PK, f) for f in (0, 1)}
    W = {f: list(D[f].names) for f in (0, 1)}; assert all(set(W[f]) == set(J['folds'][str(f)]['windows']) - inner[str(f)] for f in (0, 1)) and not set(W[0] + W[1]) & (inner['0'] | inner['1'])
    L = {s: Leak(s) for s in ('PHerc0139', 'PHerc0814', 'PHerc0500P2')}; K = lambda w: (I[w]['seg'], I[w]['y0'], I[w]['x0']); sc = lambda w: I[w]['sample']
    def share(X, T):
        """largest share of a window of X within 4 voxels of the UNION of T, and of each T window in the union of X. T, X = lists of (scroll, key)"""
        r = [0.]
        for s in L:
            x, t = [k for q, k in X if q == s], [k for q, k in T if q == s and k in L[s].id]
            if not x or not t: continue
            mx, mt = L[s].mask(x), L[s].mask(t); r += [float(np.nan_to_num(L[s].share(k, mask=mt))) for k in x] + [float(np.nan_to_num(L[s].share(k, mask=mx))) for k in t]
        return max(r)
    kk = lambda ws: [(sc(w), K(w)) for w in ws]; TU = {}; px.us(); xk = [(q['sample'], (q['seg'], q['y0'], q['x0'])) for q in X['windows']]; assert all(s in L and k in L[s].id for s, k in xk), 'a listed window is not in the hit lists'
    named = {w for w in W[0] + W[1] if (sc(w), K(w)) in set(xk)}; near = {w for w in W[0] + W[1] if w not in named and share(kk([w]), xk) >= .01} if mode == 'surface' and xk else set(); gone = named | near; print(f"excluded: list '{X['what']}' {len(xk)} windows, {len(named)} of them are ours, {len(near)} more by the surface rule ({mode})"); W = {f: [w for w in W[f] if w not in gone] for f in W}
    M['windows'] = [q for q in M['windows'] if q['win'] in set(W[0] + W[1])]; json.dump(M, open(f'{OUT}/pack/MANIFEST_V5.json', 'w')); [os.path.lexists(f'{OUT}/pack/{n}') or os.symlink(f'{PK}/{n}', f'{OUT}/pack/{n}') for n in ['STORES.json'] + [f'{t}_{f}.npy' for t in ('sv', 't', 'pap') for f in (0, 1)]]; D = {f: A.Data(f'{OUT}/pack', f) for f in (0, 1)}; assert all(D[f].names == W[f] for f in (0, 1))
    if mode == 'surface' and xk: assert share(kk(W[0] + W[1]), xk) < .01 or max(share(kk([w]), xk) for w in W[0] + W[1]) < .01
    for f in (0, 1): TU |= A.units(px, D[f], W[f], f'{OUT}/units3_f{f}.pkl')
    n = {w: np.bincount((TU[w]['tmed'] >= px.CUTS[0]).astype(int) + (TU[w]['tmed'] >= px.CUTS[1]), minlength=3) if TU[w] else np.zeros(3, int) for w in TU}; cells = {}; print('windows without a scorable letter or with too little blank:', sum(TU[w] is None for w in TU))
    for f in (0, 1):
        cs = collections.defaultdict(list); [cs[I[w]['comp']].append(w) for w in W[f]]; ks = sorted(cs); C = np.array([sum(n[w] for w in cs[k]) for k in ks]); nw = np.array([len(cs[k]) for k in ks]); rg = np.random.default_rng([SEED, f]); Z = rg.random((DRAWS, len(ks))) < .5; T = C.sum(0)
        e = (np.abs(2 * (Z @ C) - T) / T * [1, 4, 8]).sum(1) + np.abs(2 * (Z @ nw) - nw.sum()) / nw.sum(); half = lambda z: [sorted(w for k, b in zip(ks, z) if b == v for w in cs[k]) for v in (False, True)]
        for rank, i in enumerate(np.argsort(e, kind='stable')[:2000]):                        # best balance first; the first draw that is also < 1 % against the UNION of the other half
            h = half(Z[i]); v = share(kk(h[0]), kk(h[1]))
            if v < .01: break
        assert v < .01, f'fold {f}: no clean draw'; print(f'fold {f}: draw ranked {rank} by balance is the first clean one')
        pt = J['folds'][str(1 - f)]['windows']; v2 = share(kk(h[0] + h[1]), kk(pt)); assert v2 < .01, v2
        for x in (0, 1):
            tr, te = h[x], h[1 - x]; cells[f'{f}{"AB"[x]}'] = dict(fold=f, painter_fold=1 - f, train=tr, test=te, max_share_train_test=v, max_share_painter=v2, letters_train=dict(zip(A.BINS, map(int, sum(n[w] for w in tr)))), letters_test=dict(zip(A.BINS, map(int, sum(n[w] for w in te)))), comps_train=len({I[w]['comp'] for w in tr}), comps_test=len({I[w]['comp'] for w in te}), comps_test_with=dict(zip(A.BINS, (len({I[w]['comp'] for w in te if n[w][b]}) for b in range(3)))))
            q = cells[f'{f}{"AB"[x]}']; print(f"cell {f}{'AB'[x]}: painter = model {1 - f} | train {len(tr)} windows, {q['comps_train']} components, letters {q['letters_train']} | test {len(te)} windows, {q['comps_test']} components (with a letter {q['comps_test_with']}), letters {q['letters_test']}")
        print(f'fold {f}: largest share between the halves {v:.4f}, with the painter\'s fold {v2:.4f}')
    al = kk(W[0] + W[1]); TE = []
    for g in 'AB':
        for q in open(f'{A8}/TEST_WINDOWS_{g}.txt'): a, y, x = q.split(); TE.append((a[3:].rsplit('_W', 1)[0].split('_')[-1][:14], int(y), int(x)))
    RES = {s for v in json.load(open(f'{A8}/LIST_b0c.json'))['reserved'].values() for s in v}; DEV = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{A8}/d1_fetch.py').read(), re.S).group(1))); assert len(RES) == 15 and len(DEV) == 10
    R34 = [(s, int(y), int(x)) for _, s, y, x in (q.split() for q in open(R2) if q.strip())]; FT = [w for w in json.load(open(f'{FG}/data/FRESH_SPLIT_14A.json'))['windows'] if w['part'] == 'TEST']; OB = json.load(open(f'{A8}/armd/OPTIONB.json'))['rows']; assert len(R34) == 34 and len(FT) == 55 and len(OB) == 17
    allsc = lambda T: [(s, t) for t in T for s in L if t in L[s].id]; B = {'TEST A + B': allsc(TE), '55 common TEST': [(w['sample'], (w['seg'], w['y0'], w['x0'])) for w in FT], '17 extra TEST': allsc([(w['seg'], int(w['y0']), int(w['x0'])) for w in OB]), '34 reserve windows': allsc(R34), 'DEV windows': allsc([(r['seg'], int(y), int(x)) for r in json.load(open(DV)) for y, x in r['wins']])}; R = {}
    for k, T in B.items():                                                                       # as folds_v5.near: each window against the union of the guarded set; each guarded window against each single window of ours
        R[k] = max(share([w], T) for w in al); u = share(al, T); print(f'all windows | {k}: {R[k]:.4f} ({len(T)} cells) | a guarded window against the union of ALL our windows, report only: {u:.4f}')
    ds = [(s, k) for s in L for k in L[s].id if k[0] in DEV]; ws = [w for w in W[0] + W[1] if share(kk([w]), ds) >= .01]; print(f'report only: {len(ws)} windows share >= 1 % with some other part of a DEV segment; none is a DEV window (the judge filed (13): the listed windows count)')
    assert max(R.values()) < .01, R; assert not {I[w]['seg'] for w in W[0] + W[1]} & (RES | DEV), 'a window lies on a reserve or DEV segment'
    RS = {}                                                                                      # surface shared with whole reserve segments
    for w in W[0] + W[1]: l = L[sc(w)]; v = float(np.nan_to_num(l.share(K(w), mask=l.mask(sorted(RES))))); RS |= {w: round(v, 4)} if v >= .01 else {}
    cl = {w: c for c, q in cells.items() for w in q['train']}; print('windows sharing >= 1 % of their surface with one of the 15 reserve SEGMENTS:', len(RS), {c: sum(cl[w] == c for w in RS) for c in cells}, '| by source', dict(collections.Counter(I[w]['src'] for w in RS)))
    json.dump(dict(what='A3 cells, PROPOSAL_A3.md 770d088d; public TRAIN windows only', ground=name, exclude=dict(what=X['what'], md5=xm, mode=mode, listed=len(xk), ours=len(named), by_surface=len(near)), excluded=sorted(gone), seed=SEED, draws=DRAWS, pins={os.path.basename(p): m for p, m in PINS.items()}, code_md5=A.md5f(os.path.abspath(__file__)), a3data_md5=A.md5f(A.__file__), max_share=R, reserve_segment_share=RS, letters_total={f: dict(zip(A.BINS, map(int, sum(n[w] for w in W[f])))) for f in (0, 1)}, comp={w: I[w]['comp'] for w in W[0] + W[1]}, cells=cells), open(f'{OUT}/SPLIT3.json', 'w'), indent=1); print(f'{name}/SPLIT3.json', A.md5f(f'{OUT}/SPLIT3.json')); return f'{OUT}/SPLIT3.json'
if __name__ == '__main__': main(*sys.argv[1:])
