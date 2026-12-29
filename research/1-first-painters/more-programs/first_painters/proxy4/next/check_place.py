"""Is P4's finding ink or place? fit_paintv compared real letters with bare papyrus at OTHER places (the host spots). Here each real letter is compared with bare outlines in its OWN window (lab halo's saved measurements, training halves only, no reader, no score). Report-only.
RULE, written before looking: P4 keeps its basis in a cell only if 'layers together' REAL minus MOVED (same letters, its draws averaged, places redrawn, 95 %) lies wholly below 0. 'layers together' uses no ring mask, so the mask fault of the halo can't enter. RANDOM and the exact-mask spots are printed beside it. All other features are printed as means; their spreads need equal masks and are not judged here.
First run redrew LETTERS by mistake ('comp' is one number a letter; CHECK_PLACE_letters.txt 2abd0d35); this one redraws places. The rule was not changed.
"""
import sys, numpy as np; N = ['grain 0-1', 'grain 1-2', 'grain 2-4', 'grain 4-8', 'halo 2-8', 'halo 8-14', 'layers together', 'strength']
for c in ('0B', '1A', '1B'):
    z, x = np.load(f'{sys.argv[1]}/halo_{c}.npz'), np.load(f'{sys.argv[1]}/maskx_{c}.npz'); assert (z['item'] == x['item']).all(); R, comp = z['REAL'], z['place']; C = dict(HOST=z['BLANK'][:, None], MOVED=z['MOVED'], RANDOM=z['RANDOM'], EXACT=np.concatenate([x['near'], x['any']], 1)); print(f"{c}: {len(R)} letters, {len(np.unique(comp))} places, scrolls {dict(zip(*np.unique(z['scroll'], return_counts=True)))}")
    for f in (6, 7, 0, 1, 2, 3, 4, 5):
        o = []
        for n, q in C.items():
            with np.errstate(all='ignore'): import warnings; warnings.simplefilter('ignore'); m = np.nanmean(q[..., f], 1)
            d = R[:, f] - m; ok = np.isfinite(d); d, g = d[ok], np.unique(comp[ok], return_inverse=True)[1]; G = g.max() + 1; s, k = np.bincount(g, d, G), np.bincount(g, minlength=G); r = np.random.default_rng([7806, f]).integers(0, G, (4000, G)); b = s[r].sum(1) / k[r].sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); w = (' BASIS HOLDS' if hi < 0 else ' NO BASIS SHOWN') if f == 6 and n == 'MOVED' else ''; o.append(f'{n} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] n {len(d)}/{G}{w}')
        print(f'   {N[f]:16s} real minus ' + ' | '.join(o))
