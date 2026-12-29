"""lab purity real.py: the PREREG.md estimators on the real letters, per scroll x cell x strength bin (+ pooled lines, report-only).

Run only AFTER sim.py's coverage check (PREREG). argus3 (R) enters no bound: descriptive lines only (the checker 11:38)."""
import os, sys, json, zlib, time, argparse, hashlib
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '2')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import est
BINS = ('faint', 'mid', 'strong')
def load(feat, cell, restrict=None):
    Z = np.load(f'{feat}/feat_{cell}.npz'); meta = json.loads(str(Z['meta'])); ok = (Z['nl'] >= 10) & np.isfinite(Z['L'])
    if restrict:   # keep only letters that the restrict run kept by ITS rule (v1: >= 10 loose and >= 10 blank placements, finite S)
        Y = np.load(f'{restrict}/feat_{cell}.npz'); my = json.loads(str(Y['meta'])); ky = (Y['nl'] >= 10) & (Y['nb'] >= 10) & np.isfinite(Y['S'])
        kept = {(my['wins'][w], int(u)) for w, u, k in zip(Y['win'], Y['uid'], ky) if k}; ok &= np.array([(meta['wins'][w], int(u)) in kept for w, u in zip(Z['win'], Z['uid'])])
    keys = ('L', 'Ll', 'Lb', 'S', 'Sb', 'Sl', 'R', 'Rb', 'Rl', 'H', 'Hl', 'Hb', 'comp', 'scroll', 'bin', 'win', 'tmed', 'npx')
    G = {k: Z[k] for k in keys if k in Z.files}; G['ok'] = ok; G['cellname'] = np.array([cell] * len(ok)); G['gcomp'] = np.array([f'{cell}:{meta["comps"][c]}' for c in Z['comp']])
    return G, meta
def unit_auc(x, nul):
    """per letter: share of its own null values below it (ties half), averaged; NaN-aware"""
    v = np.isfinite(nul); lo = np.where(v, nul < x[:, None], False).sum(1) + .5 * np.where(v, nul == x[:, None], False).sum(1)
    with np.errstate(all='ignore'): a = lo / v.sum(1)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float('nan')
def zr(G):
    """z of the argus3 mean against the letter's blank placements (descriptive only)"""
    m, sd = np.nanmean(G['Rb'], 1), np.nanstd(G['Rb'], 1, ddof=1)
    with np.errstate(all='ignore'): return (G['R'] - m) / sd, (G['Rb'] - m[:, None]) / sd[:, None]
def corr_boot(x, y, cl, C, CN):
    ok = np.isfinite(x) & np.isfinite(y); x, y, cl = x[ok], y[ok], cl[ok]
    S = [est.csum(cl, v, C) for v in (np.ones(len(x)), x, y, x * x, y * y, x * y)]
    def f(W):
        n, sx, sy, sxx, syy, sxy = [W @ s if W.ndim == 2 else (W * s).sum() for s in S]
        with np.errstate(all='ignore'): return (sxy / n - sx * sy / n ** 2) / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2))
    pt = f(np.ones(C)); bt = f(CN); bt = bt[np.isfinite(bt)]
    return dict(r=float(pt), lo95=float(np.quantile(bt, .025)) if len(bt) else float('nan'), hi95=float(np.quantile(bt, .975)) if len(bt) else float('nan'), n=int(len(x)))
def groups_of(G, sel):
    H = {k: v[sel] for k, v in G.items()}; return H
def analyse(G, CN, C, cl_key):
    """all lines for one scroll (G = its valid letters of one cell or pooled cells); cl_key names the cluster field"""
    out = {}; byb = {}
    for bi, bn in enumerate(BINS):
        H = groups_of(G, G['bin'] == bi); H['cl'] = H[cl_key]; byb[bn] = H
    for bi, bn in enumerate(BINS):
        H = byb[bn]
        if len(H['L']) < 5: out[bn] = dict(n=int(len(H['L'])), note='fewer than 5 letters: not estimated'); continue
        refs = {k: byb[k] for k in ('mid', 'strong') if k != bn and BINS.index(k) > bi and len(byb[k]['L']) >= 5}
        o = est.run(H, CN, C, refs)
        z, zb, zl = est.zs(H); o['CT_unitAUC_vs_blank'] = unit_auc(z, zb); zR, zRb = zr(H); o['R_desc'] = dict(n_with_map=int(np.isfinite(zR).sum()), mean_zR=float(np.nanmean(zR)) if np.isfinite(zR).any() else None, unitAUC_vs_blank=unit_auc(zR, zRb) if np.isfinite(zR).any() else None, note='descriptive only; enters no bound (the checker 11:38)')
        o['tmed_median'] = float(np.median(H['tmed'])); o['npx_median'] = float(np.median(H['npx']))
        out[bn] = o
    # independence checks
    allp = {k: np.concatenate([byb[b][k] for b in BINS]) for k in ('Ll', 'Sl', 'Sb', 'S', 'L', 'cl')}
    z, zb, zl = est.zs(dict(S=allp['S'], Sb=allp['Sb'], Sl=allp['Sl'], L=allp['L'], Ll=allp['Ll']))
    K = allp['Ll'].shape[1]; clp = np.repeat(allp['cl'], K)
    out['indep_null'] = dict(what='over loose placements of all letters (no ink there): corr(1[L > 96], z_S); 0 expected if papyrus CT does not change with distance to writing', **corr_boot((allp['Ll'] > est.DLB).astype(float).ravel(), zl.ravel(), clp, C, CN))
    Hs = byb['strong']
    if len(Hs['L']) >= 10:
        zs_, _, _ = est.zs(Hs); out['indep_strong'] = dict(what='within strong letters: corr(1[L > 96], z_S) (within-class link, biases MOM)', **corr_boot((Hs['L'] > est.DLB).astype(float), zs_, Hs['cl'], C, CN))
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--cells', default='1A,1B,0B'); ap.add_argument('--B', type=int, default=2000); ap.add_argument('--feat', default='out'); ap.add_argument('--restrict', default=None); a = ap.parse_args()
    T0 = time.time(); res = dict(per_cell={}, pooled={}, dropped={}, info={})
    Gs = {}
    for cell in a.cells.split(','):
        G, meta = load(a.feat, cell, a.restrict); Gs[cell] = (G, meta); res['info'][cell] = dict(feat_md5=meta['code_md5'], input_md5=meta['input_md5'], windows=len(meta['wins']), seconds=meta['seconds'])
        res['dropped'][cell] = {f'{meta["scrolls"][s]} {BINS[b]}': dict(all=int(((G['scroll'] == s) & (G['bin'] == b)).sum()), dropped_under_10_loose=int(((G['scroll'] == s) & (G['bin'] == b) & ~G['ok']).sum()), not_in_CT_estimators=int(((G['scroll'] == s) & (G['bin'] == b) & ~(G['ok'] & est.okS(G))).sum())) for s in range(2) for b in range(3)}
        C = len(meta['comps'])
        for s, sc in enumerate(meta['scrolls']):
            H = groups_of(G, G['ok'] & (G['scroll'] == s))
            if len(H['L']) < 5: continue
            rng = np.random.default_rng([zlib.crc32(f'real{cell}{sc}'.encode())]); CN = est.counts(C, a.B, rng)
            res['per_cell'][f'{sc} {cell}'] = analyse(H, CN, C, 'comp'); print(sc, cell, 'done', f'{time.time() - T0:.0f}s', flush=True)
    # pooled, report-only: 0814 over 1A + 1B; 0139 over 0B + 1A + 1B; clusters = global surface components
    for sc, cells in (('PHerc0814', ('1A', '1B')), ('PHerc0139', ('0B', '1A', '1B'))):
        parts = [Gs[c][0] for c in cells if c in Gs]
        if not parts: continue
        G = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; si = Gs[[c for c in cells if c in Gs][0]][1]['scrolls'].index(sc)
        H = groups_of(G, G['ok'] & (G['scroll'] == si)); u, H['gcl'] = np.unique(H['gcomp'], return_inverse=True); C = len(u)
        rng = np.random.default_rng([zlib.crc32(f'pooled{sc}'.encode())]); CN = est.counts(C, a.B, rng)
        res['pooled'][f'{sc} {"+".join(cells)}'] = analyse(H, CN, C, 'gcl'); print(sc, 'pooled done', flush=True)
    code = {f: hashlib.md5(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), 'rb').read()).hexdigest() for f in ('real.py', 'est.py', 'feat.py')}
    res.update(feat=a.feat, restrict=a.restrict, code_md5=code, B=a.B, seconds=round(time.time() - T0, 1), D=est.D, CS=est.CS, DLB=est.DLB, HS=est.HS)
    json.dump(res, open(a.out, 'w'), indent=1); print('WROTE', a.out)
if __name__ == '__main__': main()
