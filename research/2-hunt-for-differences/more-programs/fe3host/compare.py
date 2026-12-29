"""lab fe3host, the test rules / PREFILE_FE3HOST_A1 e747cefc section 6 + A2 bc548213 (candidate C, (245)): the comparison statistic, on per-letter target rows (targets.py / methodB.py format).
Per half H: truth rows (HAND), B rows, optional B-VC rows (beside); A and M0 fixed numbers. E(m) = |dG5|/238 + |dG6|/.05 + |dG8|/.048 + mean_o |dG9_o|/h_o (h = .028 .030 .0405 .0435).
Estimators (vectorised copies, self-tested equal to meas_targets.py a041169f on full samples): G5 / G8 tratio.est's (finite letters; place means; weights sqrt(n_p) x draw count);
G6 letter-pooled share (sum count x hits / sum count x n); G9 depth analyze's Pool (place nanmean of the E4-aligned profile; weights sqrt(n_p, all depth rows) x count x finite).
Draws: places of H (union of truth and B places, sorted) resampled with replacement, 4000 draws, seed 59 (rng = default_rng(59), counts = bincount(integers(0, P, P))); truth, B, B-VC recomputed per draw;
C (A2): each DISTINCT eligible place p in the draw (>= n truth letters), n letters without replacement by rng([59, b, i_p, n]) (b = 0 full sample, 1..4000 draws), plain means, scored against the draw's truth without p;
E(C)_b = mean over those p. D(X, Y) = E(X) - E(Y) per draw; 95 % percentile interval. Words: X BETTER / Y BETTER / NO DIFFERENCE SHOWN; vs M0: BETTER THAN M0 / WORSE THAN M0 / NO DIFFERENCE SHOWN.
Pooled over halves: per draw, the mean of the two halves' E (draw b of P4A with draw b of P4B).

       compare.py selftest                    (plumbing on fold data only: estimators vs meas_targets; no Paris4 file is read)"""
import os, sys, json
import numpy as np
HERE = 'LABS/fe3host'; sys.path.insert(0, HERE)
TG = ['G5', 'G6', 'G8', 'G9-1', 'G9+0', 'G9+1', 'G9+2']; HALF = {'G5': 238., 'G6': .05, 'G8': .048, 'G9-1': .028, 'G9+0': .030, 'G9+1': .0405, 'G9+2': .0435}; NB = 4000; OFF = np.arange(-6, 7); G9I = [list(OFF).index(o) for o in (-1, 0, 1, 2)]
def rows(J):
    """per-letter arrays from a targets.py-format JSON: place, area, ctx, dose (basics rows) and the E4-aligned profile at o = -1..+2 (depth rows; aligned() of depth analyze)"""
    b, d = J['basics'], J['depth']; len(b) == len(d) and all(x['place'] == y['place'] for x, y in zip(b, d)) or sys.exit('basics / depth rows do not align')
    pl = np.array([o['place'] for o in b]); area = np.array([o['shape'][0] for o in b], float); dose = np.array([o['dose'] if o.get('dose') is not None else np.nan for o in b], float)
    ctx = np.array([o.get('d_K_other_ink') is not None and np.isfinite(float(o['d_K_other_ink'])) for o in b], float); A = np.full((len(d), 4), np.nan)
    for i, o in enumerate(d):
        if o.get('E4') is None or not np.isfinite(o['E4']): continue
        P = np.asarray(o['prof'], float); zz = int(np.rint(o['E4'])) + OFF; okz = (zz >= 0) & (zz < 17); al = np.full(len(OFF), np.nan); al[okz] = P[zz[okz]]; A[i] = al[G9I]
    return dict(place=pl, area=area, ctx=ctx, dose=dose, g9=A)
def place_sums(R, places):
    """per place (in the order of `places`): counts and sums the estimators need"""
    ix = {p: i for i, p in enumerate(places)}; g = np.array([ix[p] for p in R['place']], int); P = len(places); S = {}
    for k in ('area', 'dose'):
        v = R[k]; ok = np.isfinite(v); S[k + '_n'] = np.bincount(g[ok], minlength=P).astype(float); S[k + '_s'] = np.bincount(g[ok], v[ok], minlength=P)
    S['n'] = np.bincount(g, minlength=P).astype(float); S['ctx_s'] = np.bincount(g, R['ctx'], minlength=P)
    S['g9_s'] = np.stack([np.bincount(g[np.isfinite(R['g9'][:, j])], R['g9'][np.isfinite(R['g9'][:, j]), j], minlength=P) for j in range(4)], 1)
    S['g9_n'] = np.stack([np.bincount(g[np.isfinite(R['g9'][:, j])], minlength=P).astype(float) for j in range(4)], 1); return S
def est_from(S, c):
    """targets from place sums with place weights c (draw counts; 1 = full sample)"""
    out = {}
    for k, nm in (('area', 'G5'), ('dose', 'G8')):
        n = S[k + '_n']; pm = S[k + '_s'] / np.maximum(n, 1); w = np.sqrt(n) * c; out[nm] = float((w * pm).sum() / w.sum()) if w.sum() > 0 else np.nan
    out['G6'] = float((c * S['ctx_s']).sum() / (c * S['n']).sum()) if (c * S['n']).sum() > 0 else np.nan
    fin = S['g9_n'] > 0; pm = np.where(fin, S['g9_s'] / np.maximum(S['g9_n'], 1), 0.); w = (np.sqrt(S['n']) * c)[:, None] * fin; v = (w * pm).sum(0) / np.where(w.sum(0) > 0, w.sum(0), np.nan)
    for j, k in enumerate(('G9-1', 'G9+0', 'G9+1', 'G9+2')): out[k] = float(v[j])
    return out
def E(pred, tru): return abs(pred['G5'] - tru['G5']) / 238 + abs(pred['G6'] - tru['G6']) / .05 + abs(pred['G8'] - tru['G8']) / .048 + np.mean([abs(pred[k] - tru[k]) / HALF[k] for k in ('G9-1', 'G9+0', 'G9+1', 'G9+2')])
def c_targets(R, idx):
    a = R['area'][idx]; d = R['dose'][idx]; g = R['g9'][idx]; o = dict(G5=float(np.nanmean(a)), G6=float(np.mean(R['ctx'][idx])), G8=float(np.nanmean(d)))
    for j, k in enumerate(('G9-1', 'G9+0', 'G9+1', 'G9+2')): o[k] = float(np.nanmean(g[:, j])) if np.isfinite(g[:, j]).any() else np.nan
    return o
def half(cfg, M0, sizes):
    T = rows(json.load(open(cfg['truth']))); B = rows(json.load(open(cfg['B']))); BV = rows(json.load(open(cfg['BVC']))) if cfg.get('BVC') else None; A = cfg['A']
    places = sorted(set(T['place']) | set(B['place'])); P = len(places); ST, SB = place_sums(T, places), place_sums(B, places); SV = place_sums(BV, places) if BV else None
    tl = {p: np.flatnonzero(T['place'] == p) for p in places}; elig = {n: [i for i, p in enumerate(places) if len(tl[p]) >= n] for n in sizes}
    def one(c, b):
        tru = est_from(ST, c); r = dict(truth=tru, E_A=E(A, tru), E_M0=E(M0, tru), E_B=E(est_from(SB, c), tru)); r['B'] = est_from(SB, c)
        if SV: r['E_BVC'] = E(est_from(SV, c), tru)
        for n in sizes:
            ps = [i for i in elig[n] if c[i] > 0]; es = []
            for i in ps:
                idx = np.random.default_rng([59, b, i, n]).choice(tl[places[i]], n, replace=False); c2 = c.copy(); c2[i] = 0
                if (c2 * ST['n']).sum() == 0: continue
                es.append(E(c_targets(T, idx), est_from(ST, c2)))
            r[f'E_C{n}'] = float(np.mean(es)) if es else np.nan; r[f'C{n}_places'] = len(es)
        return r
    full = one(np.ones(P), 0); rng = np.random.default_rng(59); D = [one(np.bincount(rng.integers(0, P, P), minlength=P).astype(float), b) for b in range(1, NB + 1)]
    return dict(places=P, truth_letters=len(T['place']), B_letters=len(B['place']), eligible={str(n): len(v) for n, v in elig.items()}, full=full, draws=D)
def word(d, x, y, m0=False):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0: return dict(n=0, word='UNRESOLVED (no draws)')
    lo, hi = np.percentile(d, [2.5, 97.5]); w = (f'{x} BETTER THAN M0' if hi < 0 else f'{x} WORSE THAN M0' if lo > 0 else 'NO DIFFERENCE SHOWN') if m0 else (f'{x} BETTER' if hi < 0 else f'{y} BETTER' if lo > 0 else 'NO DIFFERENCE SHOWN')
    return dict(n=int(len(d)), ci95=[float(lo), float(hi)], word=w)
def compare(H, sizes):
    """H: {half: half() output} -> D lines per half and pooled (mean of halves per draw)"""
    arms = ['A', 'B', 'M0'] + [f'C{n}' for n in sizes]; out = {}
    cres = {(h, n): H[h]['eligible'][str(n)] >= 2 for h in H for n in sizes}          # A2: C needs >= 2 eligible places on a half, else UNRESOLVED there
    def hs_for(hs, m):
        if not m.startswith('C'): return hs, ''
        n = int(m[1:]); ok = [h for h in hs if cres[(h, n)]]; return ok, ('' if len(ok) == len(hs) else f' [C{n} UNRESOLVED on {sorted(set(hs) - set(ok))}' + ('; pooled = the other half alone]' if ok else ']'))
    def series(hs, m): return np.mean([[r[f'E_{m}'] for r in H[h]['draws']] for h in hs], 0)
    def line(hs, x, y, m0=False):
        hx, fx = hs_for(hs, x); hy, fy = hs_for(hs, y); hh = [h for h in hs if h in hx and h in hy]
        if not hh: return dict(n=0, word='UNRESOLVED' + fx + fy)
        r = word(series(hh, x) - series(hh, y), x, y, m0); r['word'] += fx + fy; r['halves'] = hh; return r
    for tag, hs in [(h, [h]) for h in H] + ([('pooled', list(H))] if len(H) > 1 else []):
        L = {}
        for x, y in [('A', 'B')] + [(f'C{n}', z) for n in sizes for z in ('A', 'B')]: L[f'D({x},{y})'] = line(hs, x, y)
        for x in ['A', 'B'] + [f'C{n}' for n in sizes]: L[f'D({x},M0)'] = line(hs, x, 'M0', True)
        L['E_full'] = {m: float(np.mean([H[h]['full'][f'E_{m}'] for h in hs_for(hs, m)[0]])) if hs_for(hs, m)[0] else None for m in arms}
        # (245b) 2: C as ONE candidate: eligible only if BOTH sizes are BETTER THAN M0; vs A / B the weaker of the two sizes' words; tie-break E(C) = the larger of the two sizes' E
        if sizes:
            def rank(w, z): return 2 if w.startswith('C') else 0 if w.startswith(f'{z} BETTER') else 1          # 2 = C better, 1 = no difference / unresolved, 0 = the other better
            def weaker(z):
                ws = [L[f'D(C{n},{z})']['word'] for n in sizes]; r = min(rank(w, z) for w in ws)
                if any(w.startswith('UNRESOLVED') for w in ws): return dict(word='UNRESOLVED', sizes=ws)          # the checker 14:42: either size UNRESOLVED -> UNRESOLVED (not NO DIFFERENCE SHOWN)
                return dict(word={2: 'C BETTER', 1: 'NO DIFFERENCE SHOWN', 0: f'{z} BETTER'}[r], sizes=ws)
            Ef = [L['E_full'][f'C{n}'] for n in sizes]
            L['C (245b)'] = dict(eligible_vs_M0=all(L[f'D(C{n},M0)']['word'].startswith(f'C{n} BETTER THAN M0') for n in sizes), vs_A=weaker('A'), vs_B=weaker('B'), E_tiebreak=(max(Ef) if all(e is not None for e in Ef) else None))
        out[tag] = L
    return out
def selftest():
    import meas_targets as M
    ok = True
    for f, sc in (('out/T_filed.json', None), ('out/T_1A_all_v2in.json', ['PHerc0139']), ('out/T_0A_all_v2in.json', ['PHerc0814'])):
        J = json.load(open(f'{HERE}/{f}'))
        if sc: keep = [i for i, o in enumerate(J['basics']) if o['scroll'] in sc]; J = dict(basics=[J['basics'][i] for i in keep], depth=[J['depth'][i] for i in keep])
        R = rows(J); places = sorted(set(R['place'])); mine = est_from(place_sums(R, places), np.ones(len(places))); ref = M.targets(J); fl = dict(G5=ref['G5']['v'], G6=ref['G6']['v'], G8=ref['G8']['v'], **{f'G9{k}': ref['G9'][k]['v'] for k in ('-1', '+0', '+1', '+2')})
        dif = {k: abs(mine[k] - fl[k]) for k in TG}; good = all(d < 1e-12 for d in dif.values()); ok &= good; print(f'selftest {f} {sc}: max |mine - meas_targets| {max(dif.values()):.2e} -> {"EQUAL" if good else "DIFFERENT"}')
    J1, J2 = json.load(open(f'{HERE}/out/T_1A_all_v2in.json')), json.load(open(f'{HERE}/out/T_1B_all_v2in.json'))          # plumbing only: 1A rows as 'truth', 1B rows as 'B' (different places: tests the union / zero-weight path); 40 draws
    global NB; NB = 40; tmp = f'{HERE}/logs/st'; os.makedirs(tmp, exist_ok=True); json.dump(J1, open(f'{tmp}/t.json', 'w')); json.dump(J2, open(f'{tmp}/b.json', 'w'))
    M0 = dict(G5=1380.5, G6=.441, G8=.110, **{'G9-1': .042, 'G9+0': .067, 'G9+1': .080, 'G9+2': .067}); H = {'X': half(dict(truth=f'{tmp}/t.json', B=f'{tmp}/b.json', A=M0), M0, [15, 40])}
    print('selftest plumbing (40 draws, fold data, no Paris4):', json.dumps({k: v.get('word') if isinstance(v, dict) and 'word' in v else v for k, v in compare(H, [15, 40])['X'].items()})[:600]); return ok
if __name__ == '__main__':
    if sys.argv[1] == 'selftest': sys.exit(0 if selftest() else 2)
    import hashlib; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), 'CONFIG_MD5S.json')))          # the checker 14:42 (b): the filed md5s of config, A, B, B-VC must hold
    bad = [f for f, m in S.items() if md(f) != m]; bad and sys.exit(f'not as filed in CONFIG_MD5S: {bad}'); os.path.abspath(sys.argv[2]) in S or sys.exit('CONFIG not in CONFIG_MD5S')
    C = json.load(open(sys.argv[2])); TRUTH_MD5 = {h: md(c['truth']) for h, c in C['halves'].items()}; print('truth md5s at the read:', TRUTH_MD5, flush=True); sizes = C.get('C_sizes', [15, 40]); H = {h: half(c, C['M0'], sizes) for h, c in C['halves'].items()}; R = dict(code=__import__('hashlib').md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), config=C, config_md5s=S, truth_md5=TRUTH_MD5, lines=compare(H, sizes),
                                                                                                                                      halves={h: {k: v for k, v in x.items() if k != 'draws'} for h, x in H.items()})
    json.dump(R, open(sys.argv[3], 'w'), indent=1); print(json.dumps(R['lines'], indent=1))
