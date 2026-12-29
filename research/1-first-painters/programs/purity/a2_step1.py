"""lab purity a2_step1.py (PREREG_ADDENDUM_A2 step 1): positive control on MID/STRONG letters ONLY (faint rows are dropped at load, never used).
Letters not touching other mid/strong ink (L >= 10) vs their own loose placements with L >= 10: share with band count < 1 over the mean share of placements,
per band variant; cluster bootstrap (surface components) 2000 draws, 95 % percentile interval. Selection (A2): V* = lowest upper end for 0814 mid+strong pooled
over 1A+1B+0B; A2 continues only if that upper end < 1.00. 0139 printed as a check, not used for selection.
"""
import sys, json, zlib
import numpy as np
F, OUT = sys.argv[1], sys.argv[2]; VARS = ('H', 'H20', 'HO40', 'HO20'); res = {}
def load(cell):
    Z = np.load(f'{F}/feat_{cell}.npz'); meta = json.loads(str(Z['meta'])); keep = (Z['bin'] >= 1) & (Z['nl'] >= 10) & np.isfinite(Z['L'])   # mid / strong only
    d = {k: Z[k][keep] for k in ('L', 'Ll', 'scroll', 'bin', 'comp') + VARS + tuple(v + 'l' for v in VARS)}
    d['cl'] = np.array([f'{cell}:{meta["comps"][c]}' for c in d['comp']]); d['sc'] = np.array([meta['scrolls'][s] for s in d['scroll']]); return d
def ratio(G, v, name, B=2000):
    a = G['L'] >= 10; Pl = G[v + 'l']; vl = np.isfinite(Pl) & np.isfinite(G['Ll']) & (G['Ll'] >= 10); keep = a & (vl.sum(1) >= 5)
    num = (G[v][keep] < 1).astype(float); den = np.where(vl, Pl < 1, False).sum(1)[keep] / vl.sum(1)[keep]; cl = G['cl'][keep]
    u, c = np.unique(cl, return_inverse=True); C = len(u); ns, ds = np.bincount(c, num, C), np.bincount(c, den, C)
    rng = np.random.default_rng([zlib.crc32(name.encode())]); W = np.stack([np.bincount(rng.integers(C, size=C), minlength=C) for _ in range(B)]).astype(float)
    with np.errstate(all='ignore'): bt = (W @ ns) / (W @ ds)
    return dict(n=int(keep.sum()), clusters=C, rate=float(num.mean()), null=float(den.mean()), point=float(ns.sum() / ds.sum()), lo95=float(np.nanquantile(bt, .025)), hi95=float(np.nanquantile(bt, .975)))
Gs = {c: load(c) for c in ('1A', '1B', '0B')}
cat = lambda gs: {k: np.concatenate([g[k] for g in gs]) for k in gs[0]}
groups = {}
for sc in ('PHerc0814', 'PHerc0139'):
    allc = cat([Gs[c] for c in Gs]); m = allc['sc'] == sc; groups[f'{sc} pooled 1A+1B+0B mid+strong'] = {k: v[m] for k, v in allc.items()}
    for b, bn in ((1, 'mid'), (2, 'strong')): mb = m & (allc['bin'] == b); groups[f'{sc} pooled {bn}'] = {k: v[mb] for k, v in allc.items()}
    for c in Gs:
        mc = Gs[c]['sc'] == sc
        if mc.sum() >= 10: groups[f'{sc} {c} mid+strong'] = {k: v[mc] for k, v in Gs[c].items()}
for g, G in groups.items():
    res[g] = {v: ratio(G, v, f'{g}{v}') for v in VARS}
    print(f'{g:40s} ' + ' | '.join(f"{v} {r['point']:.2f} [{r['lo95']:.2f},{r['hi95']:.2f}] ({r['rate']:.2f}/{r['null']:.2f})" for v, r in res[g].items()) + f"  n {res[g]['H']['n']} C {res[g]['H']['clusters']}")
sel = res['PHerc0814 pooled 1A+1B+0B mid+strong']; vstar = min(VARS, key=lambda v: sel[v]['hi95']); passed = sel[vstar]['hi95'] < 1.0
res['selection'] = dict(rule='V* = lowest upper 95 % end, 0814 mid+strong pooled; continue only if < 1.00', vstar=vstar, hi95=sel[vstar]['hi95'], passes=bool(passed))
print('SELECTION:', json.dumps(res['selection'])); json.dump(res, open(OUT, 'w'), indent=1)
