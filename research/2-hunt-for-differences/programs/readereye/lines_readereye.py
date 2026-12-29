"""lab readereye reading (PF0_READEREYE.md). Reads out/<TAG>__<reader>.npz from readereye.py; prints the controls, the family words, and the report-only lines.
  firstlook (TAG QL): numbers only, no words.   lines (TAG RE): the one reading (refuses a second).
Families (the test rules bar 4): LAYER s-3..s+8 (12), BAND FINE / MIDDLE / COARSE (3), REGION sd bins (7); each cell = part insertion f(BARE + part) - f(BARE), f = mean sigmoid over K.
Statistics: proof3d.est (readers as seeds, places resampled, sqrt-n weights), 99 % (lv .995), as lab hug. Report-only lines use a place bootstrap (4000 draws, seed 59)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import readereye as R
np, H = R.np, R.H; OUT = R.OUT; PAINTS = ('FS', 'FM', 'FE'); LV = .995
from scipy import stats
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def load(tag):
    fs = sorted(f for f in os.listdir(OUT) if f.startswith(tag + '__') and f.endswith('.npz') and '.tmp' not in f); fs or stop(f'no {tag} files')
    Z = {f.split('__', 1)[1][:-4]: np.load(f'{OUT}/{f}') for f in fs}; mt = {n: json.loads(str(z['meta'])) for n, z in Z.items()}
    len({m['code'] for m in mt.values()}) == 1 or stop('files of different code'); len({z['todo'].tobytes() for z in Z.values()}) == 1 or stop('files of different hosts'); return Z, mt
def est_of(x, place, kp, lv=LV):
    """x (readers, hosts) -> proof3d.est (value, half-width, eff. places) on hosts kp (finite in every reader)"""
    import proof3d as Q
    kk = kp & np.isfinite(x).all(0); pl = place[kk]; xx = x[:, kk]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl); n = np.zeros((len(P_), 1)); np.add.at(n, (g_, 0), 1)
    d = np.stack([np.bincount(g_, weights=r, minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in xx]); e = Q.est(n, {'R': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]}, lv=lv); return e[0], e[1], e[2], int(kk.sum())
def boot(x, place, nb=4000, lv=LV, seed=59):
    """x (hosts,) or (hosts, F): place-cluster bootstrap of the host mean -> (mean, lo, hi, se)"""
    x = np.asarray(x, float); x = x[:, None] if x.ndim == 1 else x; ok = np.isfinite(x).all(1); x, pl = x[ok], place[ok]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl)
    S = np.zeros((len(P_), x.shape[1])); np.add.at(S, g_, x); C = np.bincount(g_, minlength=len(P_)).astype(float); W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float)
    B = (W @ S) / (W @ C)[:, None]; m = S.sum(0) / C.sum(); a = (1 - lv); return m, np.quantile(B, a, 0), np.quantile(B, 1 - a, 0), B.std(0)
ln = lambda e: f'{e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}]'
def main(tag, words):
    Z, mt = load(tag); rd = sorted(Z); z0 = Z[rd[0]]; todo = z0['todo']; VERS = list(z0['vers']); IGV = list(z0['igv']); PN = mt[rd[0]]['pn']; DN = mt[rd[0]]['dn']
    _, _, zi, place_all, half_all = R.load(); place = place_all; half = half_all; n = len(place); kp = np.zeros(n, bool); kp[todo] = True
    PA = np.stack([Z[r]['PA'] for r in rd]); SC = np.stack([Z[r]['SC'] for r in rd]); vi = lambda v: VERS.index(v); ai = lambda v: IGV.index(v); pj = lambda nm: PN.index(nm)
    print(f'lab readereye {tag}: {int(kp.sum())} hosts, {len(set(place[kp]))} places, readers {rd}; code {mt[rd[0]]["code"]}; files ' + ' '.join(f'{r.split("__")[-1]} {R.md5(f"{OUT}/{tag}__{r}.npz")[:8]}' for r in rd), flush=True)
    # ---- scores (beside): the HUG harness's number on K
    for v in VERS[1:]:
        x = SC[:, vi(v)] - SC[:, vi('BARE')]; print(f'  score {v} - BARE: {ln(est_of(x, place, kp))}' + ('  (own site against NEAR 1: different site, beside)' if v == 'OWN' else ''))
    print('  score MOVED - paint (paired): ' + '; '.join(f'{v} {ln(est_of(SC[:, vi("MOVED")] - SC[:, vi(v)], place, kp))}' for v in PAINTS))
    fam = dict(FULL=['FULL'], LAYER=[p for p in PN if p.startswith('L ')], BAND=[p for p in PN if p.startswith('B ')], REGION=[p for p in PN if p.startswith('R ')])
    cell = lambda arm, p: PA[:, ai(arm), :, pj(p)]
    # ---- controls
    print('CONTROLS')
    plc = {p: est_of(cell('PLACM', p), place, kp) for p in PN}; print('  placebo PLACM (bare papyrus swap) - BARE, per cell: ' + '; '.join(f'{p} {ln(plc[p])}' for p in PN))
    fsfm = {p: est_of(cell('FS', p) - cell('FM', p), place, kp) for p in fam['LAYER'] + fam['BAND']}; sig = lambda e: e[0] - e[1] > 0 or e[0] + e[1] < 0
    hit = [p for p in fam['LAYER'] if sig(fsfm[p])]; c1 = bool(hit) and set(hit) <= {'L s+1', 'L s+2'}
    print('  (a) FS - FM, layer family: ' + '; '.join(f'{p} {ln(fsfm[p])}' for p in fam['LAYER']) + f' -> layers found {hit} -> {"PASS" if c1 else "MISS"} (must be within s+1 / s+2, at least one)')
    print('      band family (beside): ' + '; '.join(f'{p} {ln(fsfm[p])}' for p in fam['BAND']))
    fefm = {p: est_of(cell('FE', p) - cell('FM', p), place, kp) for p in fam['REGION']}; out_ = ['R 0..2', 'R 2..5', 'R 5..8', 'R 8..11']; hit2 = [p for p in out_ if sig(fefm[p])]; c2 = bool(hit2)
    print('  (b) FE - FM, region family: ' + '; '.join(f'{p} {ln(fefm[p])}' for p in fam['REGION']) + f' -> outside-K bins found {hit2} -> {"PASS" if c2 else "MISS"} (at least one sd > 0 bin)')
    mv = est_of(cell('MOVED', 'FULL') - cell('PLACM', 'FULL'), place, kp); c3 = mv[0] - mv[1] > 0
    print(f'  (c) MOVED - PLACM, FULL (real ink is seen in this pipeline): {ln(mv)} -> {"PASS" if c3 else "MISS"}')
    PAm = PA.mean(0)          # A2 beside, no role: readers fixed (their mean), places resampled (boot)
    bl = lambda x: (lambda r: f'{r[0][0]:+.4f} [{r[1][0]:+.4f}, {r[2][0]:+.4f}]')(boot(x[kp], place[kp]))
    print('  beside (readers fixed, place bootstrap 99 %): (a) FS - FM ' + '; '.join(f'{p} {bl(PAm[ai("FS"), :, pj(p)] - PAm[ai("FM"), :, pj(p)])}' for p in ('L s+1', 'L s+2', 'B FINE', 'B MIDDLE'))
          + ' | (b) FE - FM ' + '; '.join(f'{p} {bl(PAm[ai("FE"), :, pj(p)] - PAm[ai("FM"), :, pj(p)])}' for p in out_) + f' | (c) MOVED - PLACM FULL {bl(PAm[ai("MOVED"), :, 0] - PAm[ai("PLACM"), :, 0])}')
    ok = c1 and c2 and c3; print(f'  CONTROLS {"PASS" if ok else "FAILED: the list is NOT SHOWN TO SEE"}')
    # ---- the main contrast: MOVED - paint, family cells
    print('MAIN: MOVED real - paint, same host, per family cell (99 %, readers as seeds, places resampled); word needs: interval excludes 0, |point| > the placebo cell\'s 99 % bound, every reader the same sign')
    rows = []
    for X in PAINTS:
        for f_, cells in fam.items():
            for p in cells:
                d = cell('MOVED', p) - cell(X, p); e = est_of(d, place, kp); pb = np.nan_to_num(max(abs(plc[p][0] - plc[p][1]), abs(plc[p][0] + plc[p][1])));          # a cell the placebo never touches (all exact 0) has bound 0
                pr = np.array([np.nanmean(d[r][kp]) for r in range(len(rd))])
                agree = bool((pr > 0).all() or (pr < 0).all()); w = 'NOT SHOWN'
                if sig(e) and abs(e[0]) > pb and agree: w = 'REAL MORE' if e[0] > 0 else 'PAINT MORE'
                rows.append((X, f_, p, e, pb, pr, w)); print(f'  {X} {f_:6s} {p:12s} {ln(e)}  placebo bound {pb:.4f}  readers ' + ' '.join(f'{v:+.4f}' for v in pr) + (f'  -> {w}' if words and ok else ''))
    for X in PAINTS: print(f'  beside: (MOVED - PLACM) - ({X} - BARE), FULL: {ln(est_of((cell("MOVED", "FULL") - cell("PLACM", "FULL")) - cell(X, "FULL"), place, kp))}')
    if words and ok:
        for X in PAINTS:
            rk = sorted([r for r in rows if r[0] == X and r[6] != 'NOT SHOWN' and r[1] != 'FULL'], key=lambda r: -abs(r[3][0]) / max(r[3][1], 1e-12) * 2.576)
            print(f'  RANKED ({X}): ' + ('; '.join(f'{r[2]} {r[6]} {r[3][0]:+.4f}' for r in rk) or 'nothing shown'))
    # reader consistency over the 22 family cells
    for X in PAINTS:
        G_ = np.array([[np.nanmean((cell('MOVED', p) - cell(X, p))[r][kp]) for p in PN[1:]] for r in range(len(rd))]); rr = [stats.spearmanr(G_[a], G_[b])[0] for a in range(len(rd)) for b in range(a + 1, len(rd))]
        print(f'  reader consistency ({X}): Spearman of the readers\' 22-cell gap profiles, pairs: min {min(rr):+.2f}, median {np.median(rr):+.2f}')
    # ---- reader-free descriptors (physics)
    print('DESCRIPTORS (reader-free, at the host; MOVED - paint and OWN - paint, place bootstrap 99 %)')
    DS = Z[rd[0]]['DS']
    for X in PAINTS:
        m, lo, hi, _ = boot(DS[vi('MOVED')][kp] - DS[vi(X)][kp], place[kp]); m2, lo2, hi2, _ = boot(DS[vi('OWN')][kp] - DS[vi(X)][kp], place[kp])
        print(f'  {X}: ' + '; '.join(f'{d} {m[j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}] (own {m2[j]:+.3f})' for j, d in enumerate(DN)))
    for v in ('MOVED', 'OWN', 'PLACM') + PAINTS:
        m, lo, hi, _ = boot(DS[vi(v)][kp] - (DS[vi('BARE')][kp] if v != 'OWN' else 0), place[kp]); print(f'  {v}{" - BARE" if v != "OWN" else " (own site, own ring)"}: ' + '; '.join(f'{d} {m[j]:+.3f}' for j, d in enumerate(DN)))
    # ---- channels (report-only)
    print('CHANNELS (report-only; per reader; feature = unit response CORE - RING, EDGE - RING, SPILL - RING; gap = MOVED - paint, paired; t from the place bootstrap)')
    names2 = [f'{u}:{c}' for u, nc in R.UNITS2 for c in range(nc)]; names3 = [f'stem{b}:{c}@s{d:+d}' for b, nc in (('1', 8), ('2', 8), ('A', 1)) for c in range(nc) for d in R.RELZ]
    def feats(Zr, v):
        A2 = Zr['A2'][vi(v)].astype(float); A3 = Zr['A3'][vi(v)].astype(float); f2 = np.concatenate([A2[..., j] - A2[..., 3] for j in (0, 1, 2)], 1); f3 = np.concatenate([(A3[..., j] - A3[..., 3]).reshape(len(A3), -1) for j in (0, 1, 2)], 1); return np.concatenate([f2, f3], 1)
    FN = [f'{n_} {r_}' for r_ in ('CORE', 'EDGE', 'SPILL') for n_ in names2] + [f'{n_} {r_}' for r_ in ('CORE', 'EDGE', 'SPILL') for n_ in names3]
    dD = {v: DS[vi(v)][kp] - DS[vi('BARE')][kp] for v in ('MOVED',) + PAINTS}
    for r in rd:
        Zr = Z[r]; FB = feats(Zr, 'BARE')[kp]; FMv = feats(Zr, 'MOVED')[kp] - FB; FPl = feats(Zr, 'PLACM')[kp] - FB
        _, _, _, se1 = boot(np.where(half[kp][:, None] == 1, FMv, np.nan)[half[kp] == 1], place[kp][half[kp] == 1]); _, _, _, se2 = boot(FMv[half[kp] == 2], place[kp][half[kp] == 2])
        rr = (np.nanmean(FMv[half[kp] == 1], 0) - np.nanmean(FMv[half[kp] == 2], 0)) / np.sqrt(se1 ** 2 + se2 ** 2 + 1e-12); mp, _, _, sep = boot(FPl, place[kp]); tp = mp / (sep + 1e-12)
        cal = float(np.nanquantile(np.abs(np.concatenate([rr, tp])), .99))
        for X in PAINTS:
            G_ = FMv - (feats(Zr, X)[kp] - FB); m, lo, hi, se = boot(G_, place[kp]); t = m / (se + 1e-12); good = np.isfinite(t); o = np.argsort(-np.abs(np.where(good, t, 0)))
            top = []
            for j in o[:6]:
                rho = [stats.spearmanr(FMv[:, j], dD['MOVED'][:, q], nan_policy='omit')[0] for q in range(len(DN))]; q = int(np.nanargmax(np.abs(rho)))
                top.append(f'{FN[j]} t {t[j]:+.1f} ({"real more" if t[j] > 0 else "paint more"}; tracks {DN[q]} rho {rho[q]:+.2f})')
            print(f'  {r.split("__")[-1]} {X}: |t| > calibration {cal:.1f} (99th pct of |t| over REAL P1 - P2 and placebo): {int((np.abs(t) > cal).sum())} of {int(good.sum())}; top: ' + ' | '.join(top))
    # ---- probe (report-only): pooled penultimate (d2, 24 ch x 4 regions), real vs paint, leave-places-out
    print('PROBE (report-only): logistic (L2 1, Newton) on d2 x 4 regions; 5 folds of places; accuracy, place bootstrap 99 %')
    off = sum(c for u, c in R.UNITS2[:R.UNITS2.index(('d2', 24))]); Pk = sorted(set(place[kp])); fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(7).permutation(Pk))}
    def fit(X, y):
        w = np.zeros(X.shape[1])
        for _ in range(50):
            pr = 1 / (1 + np.exp(-X @ w)); g = X.T @ (pr - y) + w; Hs = (X * (pr * (1 - pr))[:, None]).T @ X + np.eye(X.shape[1]); w -= np.linalg.solve(Hs, g)
        return w
    for r in rd:
        Zr = Z[r]; line = []
        for a_, b_ in (('MOVED', 'PLACM'), ('PLACM', 'BARE')) + tuple(('MOVED', X) for X in PAINTS):
            Fa = Zr['A2'][vi(a_)][kp][:, off:off + 24].reshape(int(kp.sum()), -1).astype(float); Fb = Zr['A2'][vi(b_)][kp][:, off:off + 24].reshape(int(kp.sum()), -1).astype(float); ok = np.isfinite(Fa).all(1) & np.isfinite(Fb).all(1)
            X_ = np.concatenate([Fa[ok], Fb[ok]]); y = np.r_[np.ones(ok.sum()), np.zeros(ok.sum())]; pl = np.r_[place[kp][ok], place[kp][ok]]; fo = np.array([fold[p] for p in pl]); cor = np.zeros(len(y)); sc = np.zeros(len(y))
            for f_ in range(5):
                tr = fo != f_; mu, sd = X_[tr].mean(0), X_[tr].std(0) + 1e-9; w = fit(np.c_[(X_[tr] - mu) / sd, np.ones(tr.sum())], y[tr]); sc[~tr] = np.c_[(X_[~tr] - mu) / sd, np.ones((~tr).sum())] @ w; cor[~tr] = (sc[~tr] > 0) == (y[~tr] == 1)
            m, lo, hi, _ = boot(cor, pl); line.append(f'{a_} vs {b_} {m[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]')
            if b_ in PAINTS:
                dd = np.concatenate([DS[vi(a_)][kp][ok], DS[vi(b_)][kp][ok]]); rho = [stats.spearmanr(sc, dd[:, q], nan_policy='omit')[0] for q in range(len(DN))]; o = np.argsort(-np.abs(np.nan_to_num(rho)))[:3]
                line[-1] += ' (score tracks ' + ', '.join(f'{DN[q]} {rho[q]:+.2f}' for q in o) + ')'
        print(f'  {r.split("__")[-1]}: ' + '; '.join(line))
if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'firstlook': main('QL', False)
    elif cmd == 'lines':
        os.path.exists(f'{OUT}/LINES_READ') and stop('read once already'); open(f'{OUT}/LINES_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n'); main('RE', True)
