"""AUDIT of the painter screen after its one reading (our standing word: on a bad outcome audit the test first). Diagnosis only, never a result, changes no verdict.
Question: did the readers trained on paint learn to see their own paint, and does that carry over to other paint and to real ink? The 40 returned readers (SO, RP, NO; 4 seeds a cell) look at 160 ink crops of 128 x 128 px each of five kinds:
 PO paint of their own cell, as they were trained on it (fresh draws of the same letters) | BO the same crops with the ink left out (null) | PX paint of the other cell (letters, bare spots, painter never seen) | BX the same crops with the ink left out | RS real letters of the 33 selection windows (tuning ground, no reader trained on them)
No real letter of A's training or test halves is scored (the checker, 18:44: each cell's training half is another cell's test half); painted letters use outlines and bare spots from there. V2, reserve, DEV, TEST, 0211 are not opened. No dial is used.
Number: AUC of ink px against blank px inside each crop, mean over crops and seeds. 95 % range = places and seeds, each with its own t quantile, added in squares (the judge (59)'s ADD; places alone let an untrained network 'carry over' by luck, smoke test 18:49).
WITHOUT ANY READER, same crops: the plain depth projection (V2's lean weights) at each px, and smoothed over 3 px: how visible the ink is at all, painted against real. COVERAGE (the judge (63) 2): share of each outline's px where the paint is at least a quarter / half of the outline's own mean, before the papyrus is added; and the paint's strength in the same units as V2's (real ink on 0139: .17).
READING RULE, fixed before the run. SO on PO minus SO on BO, paired by crop: LEARNED if the lower end is above +.05; TOO HARD TO LEARN if the range takes in 0 or the mean is under +.05; else OPEN. SO on PX - BX: the same words. SO on RS minus .5: CARRIES OVER if the lower end is above 0, else NOT SEEN TO CARRY OVER. RP on PX - BX beside RP on RS - .5: report-only, how much painted ink looks like ink to a reader of real ink. Groups under 10 places are not printed. NO of 0B is printed with and without seed 35 (it didn't learn, training loss .603).
"""
import glob, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, torch, screen2d as S; from scipy import stats; from scipy.ndimage import gaussian_filter; from scipy.stats import rankdata; import diag_ct as Q1; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); torch.set_num_threads(4); pack, split, sel, root, pods, out = sys.argv[1:7]; NC = int(sys.argv[8]) if '--limit' in sys.argv else 160; SP = json.load(open(split)); z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
Q0 = Q1.lean(np.load(f'{os.path.dirname(os.path.abspath(out))}/dials/unit.npy' if os.path.exists(f'{os.path.dirname(os.path.abspath(out))}/dials/unit.npy') else os.environ['UNIT']))[0]
def auc(p, y): a, b = p[y == 1], p[y == 0]; r = rankdata(np.concatenate([a, b])); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def crops(c):
    """kind -> list of (normalised crop, labels, place, scroll, strength of the paint or nan, class)"""
    D = A.Data(pack, int(c[0])); TU = A.units(px, D, D.names); ink = M.Ink(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); q = Q0; cov = []; o = dict(P=[], B=[]); st = lambda n: px.norm_stats(D, [n])[0]; j = 0
    while len(o['P']) < NC:
        r = np.random.default_rng([9191, int(c[0]), j]); j += 1; i, e, _, _ = ink.use(r, False, px.CMIX); l = ink.lab[i]; p = np.flatnonzero(l == 1); y, x = (int(np.clip(v - 64, 0, 32)) for v in divmod(int(p[r.integers(len(p))]), 160)); Y = l[y:y + 128, x:x + 128]
        if min((Y == 1).sum(), (Y == 0).sum()) < 60: continue
        h = ink.I[i]; B = np.array(D.V(ink.w[i])[:, h[7]:h[7] + 160, h[8]:h[8] + 160]); m, s = st(ink.w[i]); k = np.unpackbits(ink.M[i]).reshape(160, 160).astype(bool); kk = l[k] == 1; w_ = (q @ e)[kk]; t = float(w_.mean() / s); cov.append([(w_ >= f * w_.mean()).mean() for f in (.25, .5)])
        for a, X in (('P', ink.crop(B, i, e)), ('B', B)): o[a].append(((X[:, y:y + 128, x:x + 128].astype(np.float32) - m) / s, Y, D.seg[ink.w[i]], ink.sc[i], t, int(h[0])))
    o['cov'] = np.array(cov); return o
def real():
    """real letters of the 33 selection windows, cut as the ink crops are"""
    J = S.real3.sel(sel); E = S.Sel(pack, J); TE = A.units(px, E, E.names); names = {d['win']: d['sample'] for d in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}; pool = a2.Pool(E, TE, list(E.names)); o = []; r = np.random.default_rng([9192, 33])
    while len(o) < NC:
        b = int(np.searchsorted(px.CMIX, r.random(), 'right')); L = pool.ink[b]; i, p = L[int(r.integers(len(L)))]; y, x = (int(np.clip(v - 64, 0, px.HW - 128)) for v in divmod(int(p[r.integers(len(p))]), px.HW)); Y = pool.lab[i][y:y + 128, x:x + 128]; n = pool.w[i]
        if min((Y == 1).sum(), (Y == 0).sum()) < 60: continue
        m, s = px.norm_stats(E, [n])[0]; o.append(((E.V(n)[:, y:y + 128, x:x + 128].astype(np.float32) - m) / s, Y, J['windows'][n]['comp'], names[n], np.nan, b))
    return o
def rng(u, L, keep=slice(None)):
    """u (seeds, crops) -> mean, lo, hi, places"""
    u = np.atleast_2d(u)[:, keep]; v = u.mean(0); g = np.unique(np.array([q[2] for q in L])[keep], return_inverse=True)[1]; k = g.max() + 1; w = np.random.default_rng(4).integers(0, k, (2000, k)); s, n = np.bincount(g, v), np.bincount(g); b = s[w].sum(1) / n[w].sum(1); e = n.sum() ** 2 / (n ** 2).sum(); h = (stats.t.ppf(.975, max(e - 1, 1)) ** 2 * b.var() * e / max(e - 1, 1) + (stats.t.ppf(.975, len(u) - 1) ** 2 * u.mean(1).var(ddof=1) / len(u) if len(u) > 1 else 0)) ** .5; return float(v.mean()), float(v.mean() - h), float(v.mean() + h), int(k)
def word(v): return 'LEARNED' if v[1] > .05 else 'TOO HARD TO LEARN' if v[1] <= 0 or v[0] < .05 else 'OPEN'
if __name__ == '__main__':
    C = {c: crops(c) for c in S.CELLS}; RS = real(); R = {}; lin = lambda L, sg: np.array([auc(gaussian_filter(np.tensordot(Q0, v[0], 1), sg) if sg else np.tensordot(Q0, v[0], 1), v[1]) - .5 for v in L]); f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({v[3]} places)'; assert not {v[2] for v in C['0B']['P']} & {v[2] for v in C['1B']['P']} and not {v[2] for v in RS} & {v[2] for c in C for v in C[c]['P']}, 'a place in two sets'; print('AUDIT, not a result. AUC above .5; places per set:', {c: len({v[2] for v in C[c]['P']}) for c in C} | {'33 windows': len({v[2] for v in RS})})
    for sg in (0, 3):
        print(f'NO READER, projection{" smoothed 3 px" if sg else ""}: ' + ' | '.join(f'{n} {f(rng(lin(L, sg), L))}' for n, L in (('0B paint', C['0B']['P']), ('0B bare', C['0B']['B']), ('1B paint', C['1B']['P']), ('1B bare', C['1B']['B']), ('REAL', RS))), flush=True)
        for s in ('PHerc0139', 'PHerc0814'): k = np.array([q[3] == s for q in RS]); print(f'     real {s}: {f(rng(lin(RS, sg), RS, k))}')
    for c in S.CELLS: print(f"COVERAGE {c}: share of the outline with at least a quarter / half of the mean paint, median letter {np.median(C[c]['cov'], 0).round(2).tolist()}, worst tenth {np.percentile(C[c]['cov'], 10, axis=0).round(2).tolist()}")
    for c in S.CELLS:
        o = [d for d in S.CELLS if d != c][0]; K = dict(PO=C[c]['P'], BO=C[c]['B'], PX=C[o]['P'], BX=C[o]['B'], RS=RS); t = np.array([v[4] for v in C[c]['P']]); print(f'{c}: strength of its paint inside the outline (papyrus spreads), 10/50/90 %: {np.percentile(t, [10, 50, 90]).round(3).tolist()}', flush=True)
        for arm in ('SO', 'RP', 'NO'):
            F = sorted(glob.glob(f'{pods}/{c}_s*/out/weights/T2D__{arm}__*.pt')); assert len(F) == 4; U = {k: [] for k in K}
            for q in F:
                m = px.build_net(a2.NETS['S']); m.load_state_dict(torch.load(q, map_location='cpu')); m.eval()
                with torch.no_grad():
                    for k, L in K.items(): U[k].append([auc(p, v[1]) for b in range(0, NC, 16) for p, v in zip(m(torch.from_numpy(np.stack([v[0] for v in L[b:b + 16]]))).numpy().reshape(-1, 128, 128), L[b:b + 16])])
            for tag, keep in [('', slice(None))] + ([(' without seed 35', [i for i, q in enumerate(F) if '__s35' not in q])] if (c, arm) == ('0B', 'NO') else []):
                u = {k: np.array(v)[keep] for k, v in U.items()}; a = u; d = dict(own=rng(a['PO'] - a['BO'], K['PO']), other=rng(a['PX'] - a['BX'], K['PX']), real=rng(a['RS'] - .5, RS), bare_own=rng(a['BO'] - .5, K['BO']), bare_other=rng(a['BX'] - .5, K['BX']), seeds={k: (v.mean(1) - .5).astype(float).round(3).tolist() for k, v in u.items()}); d['scroll'] = {}
                for n, v, L in (('other', a['PX'] - a['BX'], K['PX']), ('real', a['RS'] - .5, RS)):
                    for s in ('PHerc0139', 'PHerc0814'):
                        k = np.array([q[3] == s for q in L]); z_ = rng(v, L, k) if k.any() else None
                        if z_ and z_[3] >= 10: d['scroll'][f'{n} {s}'] = z_
                h = (a['PO'] - a['BO']).mean(0); d['own_by_strength'] = [(round(lo, 3), round(hi, 3), round(float(h[(t >= lo) & (t <= hi)].mean()), 3)) for lo, hi in zip(np.quantile(t, [0, .25, .5, .75]).tolist(), np.quantile(t, [.25, .5, .75, 1]).tolist())]; R[f'{c} {arm}{tag}'] = d
                print(f"{c} {arm}{tag}: own paint {f(d['own'])}{' ' + word(d['own']) if arm == 'SO' else ''} | other paint {f(d['other'])}{' ' + word(d['other']) if arm == 'SO' else ''} | real {f(d['real'])}{(' CARRIES OVER' if d['real'][1] > 0 else ' NOT SEEN TO CARRY OVER') if arm == 'SO' else ''} | bare spots {d['bare_own'][0]:+.3f} / {d['bare_other'][0]:+.3f}\n     seeds {d['seeds']}\n     own paint by its strength, quarters (from, to, gain): {d['own_by_strength']}\n     per scroll: " + '; '.join(f'{k} {f(v)}' for k, v in d['scroll'].items()), flush=True)
    json.dump(dict(R=R, crops=NC, code=A.md5f(os.path.abspath(__file__))), open(out, 'w'), indent=1)
