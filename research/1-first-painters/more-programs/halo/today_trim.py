"""lab halo TODAY-MM, report-only POST HOC (after the filed word and the skeptic review): symmetric robustness of the filed one-mask Delta (halo 2-8),
and how often a host window is shared by several places (place bootstrap treats places as independent). Seed 7890 as the filed line.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
for pair in sys.argv[1:]:
    h, t = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(t)); assert (Z['item'] == X['item']).all(); c = str(Z['cell'])
    R, TD = X['REAL_m'][:, 4], X['TODAY_m'][:, 4]; base = ~np.isnan(R) & ~np.isnan(TD) & ~np.isnan(X['BLANK_m'][:, 4])
    def dl(ok):
        W = HC.draws(Z['place'][ok], 2000, 7890); return g(HC.ci(HC.wstats(R[ok][:, None], W)[1] - HC.wstats(TD[ok][:, None], W)[1]))
    zr, zt = np.abs(R - np.nanmedian(R[base])), np.abs(TD - np.nanmedian(TD[base])); ex = base.copy(); ex[np.nanargmax(np.where(base, zr, -1))] = False; ex[np.nanargmax(np.where(base, zt, -1))] = False
    lo, hi = np.nanpercentile(R[base], [1, 99]); lt, ht = np.nanpercentile(TD[base], [1, 99]); tr = base & (R >= lo) & (R <= hi) & (TD >= lt) & (TD <= ht)
    hs = Z['host'].astype(str); pl = Z['place'].astype(str); sh = {k: len(set(pl[hs == k])) for k in set(hs[base])}; multi = {k: v for k, v in sh.items() if v > 1}
    print(f'{c}: filed {dl(base)} (n {base.sum()}) | drop most extreme REAL AND most extreme TODAY {dl(ex)} (n {ex.sum()}) | trim 1 % both tails of REAL and TODAY {dl(tr)} (n {tr.sum()}) | host windows {len(sh)}, shared by > 1 place {len(multi)} (max {max(multi.values()) if multi else 0} places)')
