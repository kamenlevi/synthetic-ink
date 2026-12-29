"""lab purity sim.py: semi-synthetic coverage check (PREREG.md), run BEFORE any faint-letter number is read.

Per cell: 'ink' = the cell's mid + strong letters (pooled scrolls; per scroll too where >= 60); round(pi n) of them, chosen at random, are replaced by their
own outline at one of their own loose placements ('not ink'); that placement leaves the letter's null. Error kinds: E0 random; E1 CT-correlated (highest z_S of 4);
E2 text-correlated (smallest L of 4); E3 both (highest rank z_S - rank L of 4). Reads ONLY mid / strong letters: faint letters are not loaded."""
import os, sys, json, zlib, time, argparse
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '2')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import est
PIS = (0.0, .25, .5, .75); KINDS = ('E0', 'E1', 'E2', 'E3')
def load(feat, cell, bins):
    Z = np.load(f'{feat}/feat_{cell}.npz'); meta = json.loads(str(Z['meta']))
    ok = np.isin(Z['bin'], bins) & (Z['nl'] >= 10) & np.isfinite(Z['L'])
    G = {k: Z[k][ok] for k in ('L', 'Ll', 'Lb', 'S', 'Sb', 'Sl', 'H', 'Hl', 'Hb', 'comp', 'scroll', 'bin', 'win')}
    drop = {int(b): int((np.isin(Z['bin'], [b]) & ~ok).sum()) for b in bins}
    return G, meta, drop
def sub(G, m):
    H = {k: v[m] for k, v in G.items()}; u, H['cl'] = np.unique(H['comp'], return_inverse=True); return H, len(u)
def corrupt(H, idx, kind, rng, pool='loose'):
    """replace letters idx by one of their own placements (pool 'loose' or 'blank'), chosen by error kind; that placement leaves the letter's null"""
    L, S, Ll, Sl, Sb, Hh, Hl = H['L'].copy(), H['S'].copy(), H['Ll'].copy(), H['Sl'].copy(), H['Sb'].copy(), H['H'].copy(), H['Hl'].copy(); z, zb, zl = est.zs(H)
    PL, PS, PZ, PH = (Ll, Sl, zl, Hl) if pool == 'loose' else (H['Lb'], Sb, zb, H['Hb'])
    for i in idx:
        v = np.flatnonzero(np.isfinite(PL[i]) & np.isfinite(PS[i])); hz = np.isfinite(PZ[i, v]).all()
        if kind == 'E0' or (kind == 'E1' and not hz): j = rng.choice(v)
        else:
            c = rng.choice(v, min(4, len(v)), replace=False)
            if kind == 'E2' or not hz: j = c[np.argmin(PL[i, c])]
            elif kind == 'E1': j = c[np.argmax(PZ[i, c])]
            else: j = c[np.argmax(np.argsort(np.argsort(PZ[i, c])) - np.argsort(np.argsort(PL[i, c])))]
        L[i], S[i], Hh[i] = PL[i, j], PS[i, j], PH[i, j]
        if pool == 'loose': Ll[i, j] = np.nan; Sl[i, j] = np.nan; Hl[i, j] = np.nan
        else: Sb[i, j] = np.nan
    return dict(H, L=L, S=S, Ll=Ll, Sl=Sl, Sb=Sb, H=Hh, Hl=Hl)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--cells', default='1A,1B,0B'); ap.add_argument('--nsim', type=int, default=200); ap.add_argument('--B', type=int, default=400); ap.add_argument('--feat', default='out'); ap.add_argument('--pool', default='loose', choices=['loose', 'blank']); a = ap.parse_args()
    T0 = time.time(); res = []; info = {}
    for cell in a.cells.split(','):
        if not os.path.exists(f'{a.feat}/feat_{cell}.npz'): print('missing', cell); continue
        G, meta, drop = load(a.feat, cell, (1, 2)); info[cell] = dict(n_ms=int(len(G['L'])), dropped_no_placement=drop, feat_md5=meta['code_md5'])
        groups = [('pooled', np.ones(len(G['L']), bool))] + [(sc, G['scroll'] == i) for i, sc in enumerate(meta['scrolls']) if (G['scroll'] == i).sum() >= 60]
        for gname, m in groups:
            H, C = sub(G, m & (est.okS(G) if a.pool == 'blank' else True)); n = len(H['L'])
            for pi in PIS:
                for kind in KINDS:
                    if pi == 0 and kind != 'E0': continue
                    rows = []
                    for s in range(a.nsim):
                        rng = np.random.default_rng([zlib.crc32(f'{cell}{gname}{pi}{kind}'.encode()), s]); k = int(round(pi * n)); idx = rng.choice(n, k, replace=False)
                        Hc = corrupt(H, idx, kind, rng, a.pool) if k else H; CN = est.counts(C, a.B, rng); o = est.run(Hc, CN, C)
                        keep = np.ones(n, bool); keep[idx] = False; qt = float((Hc['L'][keep] > est.DLB).mean())
                        Ro = est.prepare(Hc); orc = est.lb(Ro['far96'], Ro['p096'], Hc['cl'], C, CN, qt)
                        rows.append((o['UB_L']['ub'], o['UB_L']['min_point'], o['UB_S']['ub'], o['UB_LS']['ub'], o['MOM']['lo90'], o['MOM']['hi90'], o['MOM']['point'], orc['lb'], orc['point'], o['LB_L']['q=0.00']['lb'], o['UB_H']['ub'], o['UB_H']['min_point']))
                    X = np.array(rows, float); cov = lambda v: float(np.mean(v >= pi - 1e-9))
                    r = dict(cell=cell, group=gname, pool=a.pool, n=n, clusters=C, pi=pi, kind=kind, nsim=a.nsim,
                             UB_L_cover=cov(X[:, 0]), UB_L_mean=float(np.mean(X[:, 0])), UB_L_minpoint_bias=float(np.nanmean(X[:, 1]) - pi),
                             UB_S_cover=cov(X[:, 2]), UB_S_mean=float(np.mean(X[:, 2])), UB_LS_cover=cov(X[:, 3]), UB_LS_mean=float(np.mean(X[:, 3])),
                             MOM_cover90=float(np.mean((X[:, 4] <= pi + 1e-9) & (X[:, 5] >= pi - 1e-9))), MOM_median=float(np.nanmedian(X[:, 6])),
                             LB_oracle_cover=float(np.mean(X[:, 7] <= pi + 1e-9)), LB_oracle_point_mean=float(np.nanmean(X[:, 8])), LB_q0_mean=float(np.mean(X[:, 9])), UB_H_cover=cov(X[:, 10]), UB_H_mean=float(np.mean(X[:, 10])), UB_H_minpoint_bias=float(np.nanmean(X[:, 11]) - pi))
                    res.append(r); print(json.dumps(r), flush=True)
    code = {f: __import__('hashlib').md5(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), 'rb').read()).hexdigest() for f in ('sim.py', 'est.py')}
    json.dump(dict(rows=res, info=info, code_md5=code, nsim=a.nsim, B=a.B, pool=a.pool, seconds=round(time.time() - T0, 1)), open(a.out, 'w'), indent=1); print('WROTE', a.out, f'{time.time() - T0:.0f}s')
if __name__ == '__main__': main()
