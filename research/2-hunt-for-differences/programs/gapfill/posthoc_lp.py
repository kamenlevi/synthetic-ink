"""POST-HOC, no word (lab gapfill, after the one run): per-layer letter - placebo (paired, letters with both sites) from out/GAPFILL.npz 0dc19404; brightness, texture and dCV. Same tratio.est."""
import sys; sys.path.insert(0, 'LABS/gapfill'); import gapfill as G
np = G.np; f = f'{G.OUT}/GAPFILL.npz'; G.E.md5f(f) == '0dc1940424bd6b71c49054fe06f2cf28' or G.stop('npz')
Z = np.load(f, allow_pickle=True); D, sel, place, half = Z['D'], Z['sel'], Z['place'], Z['half']; L = D[:, 0] - D[:, 1]
print('POST-HOC letter - placebo (own core-ring minus NEAR 1 core-ring), per layer at fractional s + o; 99 %, places resampled; no word')
for j, o in enumerate(G.OFFS):
    ok = sel & np.isfinite(L[:, :, j]).all(1); e = [G.est(L[:, x, j], ok, place) for x in range(3)]; cv = [G.est(L[:, b, j] - L[:, 2, j], ok, place) for b in (0, 1)]
    print(f'  s{o:+d} ({ok.sum()}): dlrms FINE {G.f4(e[0])} MIDDLE {G.f4(e[1])}; dlog mean {G.f4(e[2])} | dCV FINE {G.f4(cv[0])} MIDDLE {G.f4(cv[1])}')
