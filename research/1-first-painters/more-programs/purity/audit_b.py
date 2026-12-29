"""lab purity audit_b.py (report-only, post hoc): does the spatial view have power BEYOND adjacency? Per scroll x cell x bin, letters with L >= 10 px (not touching
mid/strong ink) against their own placements with L >= 10: far-rate (L > 96) and empty same-line band (H < 1). Cluster bootstrap of the ratio (letters / null), 2000 draws.
"""
import sys, json, zlib
import numpy as np
F, OUT = sys.argv[1], sys.argv[2]; BINS = ('faint', 'mid', 'strong'); res = {}
def ratio(num, den, cl, rng, B=2000):
    u, c = np.unique(cl, return_inverse=True); C = len(u); ns = np.bincount(c, num, C); ds = np.bincount(c, den, C)
    W = np.stack([np.bincount(rng.integers(C, size=C), minlength=C) for _ in range(B)]).astype(float)
    with np.errstate(all='ignore'): bt = (W @ ns) / (W @ ds)
    return dict(point=float(ns.sum() / ds.sum()), lo95=float(np.nanquantile(bt, .025)), hi95=float(np.nanquantile(bt, .975)), clusters=C)
def run(groups):
    for name, (L, Ll, H, Hl, cl) in groups.items():
        rng = np.random.default_rng([zlib.crc32(name.encode())]); a = L >= 10; vl = np.isfinite(Ll) & (Ll >= 10)
        if a.sum() < 5: continue
        p0f = np.where(vl, Ll > 96, False).sum(1) / np.maximum(vl.sum(1), 1); p0h = np.where(vl & np.isfinite(Hl), Hl < 1, False).sum(1) / np.maximum((vl & np.isfinite(Hl)).sum(1), 1)
        keep = a & (vl.sum(1) >= 5)
        res[name] = dict(n_all=int(len(L)), n_nonadjacent=int(keep.sum()), share_adjacent=float(np.mean(~a)),
                         far96=ratio((L[keep] > 96).astype(float), p0f[keep], cl[keep], rng), H0=ratio((H[keep] < 1).astype(float), p0h[keep], cl[keep], rng),
                         far96_rate=float(np.mean(L[keep] > 96)), far96_null=float(np.mean(p0f[keep])), H0_rate=float(np.mean(H[keep] < 1)), H0_null=float(np.mean(p0h[keep])))
        r = res[name]; print(f"{name:26s} n {r['n_all']:4d} adjacent {r['share_adjacent']:.2f} | non-adjacent n {r['n_nonadjacent']:4d}: far96 {r['far96_rate']:.2f} vs null {r['far96_null']:.2f} ratio {r['far96']['point']:.2f} [{r['far96']['lo95']:.2f}, {r['far96']['hi95']:.2f}] | H0 {r['H0_rate']:.2f} vs {r['H0_null']:.2f} ratio {r['H0']['point']:.2f} [{r['H0']['lo95']:.2f}, {r['H0']['hi95']:.2f}] C {r['H0']['clusters']}")
G = {}; P = {}
for cell in ('1A', '1B', '0B'):
    Z = np.load(f'{F}/feat_{cell}.npz'); meta = json.loads(str(Z['meta'])); ok = (Z['nl'] >= 10) & np.isfinite(Z['L'])
    for s, sc in enumerate(meta['scrolls']):
        for b, bn in enumerate(BINS):
            m = ok & (Z['scroll'] == s) & (Z['bin'] == b); cl = np.array([f'{cell}:{meta["comps"][c]}' for c in Z['comp'][m]])
            G[f'{sc} {cell} {bn}'] = (Z['L'][m], Z['Ll'][m], Z['H'][m], Z['Hl'][m], cl)
            pk = f'{sc} pooled {bn}'; P.setdefault(pk, []).append((Z['L'][m], Z['Ll'][m], Z['H'][m], Z['Hl'][m], cl))
run(G); print('POOLED (all three training halves; report-only)')
run({k: tuple(np.concatenate([p[i] for p in v]) for i in range(5)) for k, v in P.items()})
json.dump(res, open(OUT, 'w'), indent=1)
