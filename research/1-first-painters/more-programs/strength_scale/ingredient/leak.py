"""lab ingredient leak print (the test rules(c); PF0 amendment 4 item 1). LABEL-FREE: no reader, no score, nothing decided.
For each deciding band b (FINE: wavelengths under 6.3 px; MIDDLE: 6.3-25 px; COARSE: over 25 px, with the mean) and each H1A letter:
  the removed part r = rm_b - own = where(Km, fband(where(Km, fill - own, 0), b), 0)   (ops.bandswap exactly; the outer where is the cut at Km)
  its leak = the share of r's energy that lies OUTSIDE band b after the cut: ||r - fband(r, b)||^2 / ||r||^2
  (the three Fourier bands split the spectrum, so the leak also splits into the two other bands: printed beside).
The same on the bare twins (target tile, fill = donor inside Km; same-window targets only), which is what C2 subtracts.
Printed per band: the energy-weighted leak (sum of outside / sum of total) and the median, 10 % and 90 % values over items.
Saves OUT/LEAK.json; its 'summary' is what read_ingredient.py prints beside pass 1. Memory: the Pack, as ingredient.py; 1 thread.
"""
import json, os, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor'); sys.path.insert(0, HERE)
import numpy as np
import ingredient as I, ops as O
BANDS = O.BANDS
def leak(a, f, Km):
    """per band i: (energy of the removed part, energy outside band i, energy in each band) for the version bandswap(a, f, i, Km)"""
    out = []
    for i in range(3):
        r = (O.bandswap(a, f, i, Km) - a).astype(np.float64); e = float((r ** 2).sum())
        eb = [float((O.fband(r, q).astype(np.float64) ** 2).sum()) for q in range(3)]; eo = float(((r - O.fband(r, i)) ** 2).sum())
        out.append((e, eo, eb))
    return out
def summ(L):
    """L = [(e, eo, eb)] -> energy-weighted leak, median, 10 %, 90 % of per-item leaks, and the energy-weighted split over the three bands"""
    e = np.array([x[0] for x in L]); eo = np.array([x[1] for x in L]); eb = np.array([x[2] for x in L]); k = e > 1e-9; s = eo[k] / e[k]
    return dict(n=int(k.sum()), weighted=float(eo[k].sum() / e[k].sum()), median=float(np.median(s)), p10=float(np.percentile(s, 10)), p90=float(np.percentile(s, 90)),
                split={q: float(eb[k, j].sum() / e[k].sum()) for j, q in enumerate(BANDS)})
def main(out):
    t = time.time(); tr = set(json.load(open(I.SPLIT))['cells']['1B']['train']); P = I.cg5.Pack(I.PACK, 1, 'train'); H, _, _ = I.load_items(P, tr, 1)
    acc = {(k, p): [] for k in ('letters', 'bare_twins') for p in BANDS}
    for w in sorted({h.w for h in H}):
        V = np.asarray(P.sv[w])
        for h in (h for h in H if h.w == w):
            own = I.tile(V, h.at); don = I.tile(V, h.don); own.shape == don.shape == (17, 160, 160) or I.stop('17-layer tiles only')
            c = O.Ctx(h.K, own, don, key=(h.j,)); items = [('letters', own, np.where(c.Km, don, own))]
            if h.same: tg = I.tile(V, h.tgt); items.append(('bare_twins', tg, np.where(c.Km, don, tg)))
            for k, a, f in items:
                for p, x in zip(BANDS, leak(a, f, c.Km)): acc[(k, p)].append(x)
    S = {p: {k: summ(acc[(k, p)]) for k in ('letters', 'bare_twins')} for p in BANDS}
    R = dict(what="the test rules(c): share of the removed part's energy outside its band after the cut at Km (label-free; report-only)", tag=I.TAGLINE,
             code={f: hashlib.md5(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in ('leak.py', 'ingredient.py', 'ops.py')}, seconds=round(time.time() - t), detail=S,
             summary={p: dict(letters=round(S[p]['letters']['weighted'], 4), bare_twins=round(S[p]['bare_twins']['weighted'], 4),
                              letters_median_p10_p90=[round(S[p]['letters'][q], 4) for q in ('median', 'p10', 'p90')]) for p in BANDS})
    json.dump(R, open(f'{out}/LEAK.tmp.json', 'w'), indent=1); os.replace(f'{out}/LEAK.tmp.json', f'{out}/LEAK.json')
    for p in BANDS: print(f'{p}: leak outside the band after the Km cut, energy-weighted: letters {S[p]["letters"]["weighted"]:.3f} (median {S[p]["letters"]["median"]:.3f}, 10-90 % {S[p]["letters"]["p10"]:.3f}-{S[p]["letters"]["p90"]:.3f}; n {S[p]["letters"]["n"]}) | bare twins {S[p]["bare_twins"]["weighted"]:.3f} (n {S[p]["bare_twins"]["n"]}) | split letters ' + ', '.join(f'{q} {v:.3f}' for q, v in S[p]['letters']['split'].items()), flush=True)
    print(f'saved {out}/LEAK.json | {I.TAGLINE}')
if __name__ == '__main__': main(sys.argv[1])
