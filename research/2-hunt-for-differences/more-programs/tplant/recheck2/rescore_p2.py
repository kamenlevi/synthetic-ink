"""(133) / the lead 08:15: close process 2's check. Reader s124 (process 2: s132, s121, s124) re-scored ALONE in one process on 10 hosts (the first 10 of
one window, in host order) x all 31 versions x 3 regions, with tplant.py 9761afde's own score_reader; prints only difference statistics against TP__s124."""
import sys, os, numpy as np; sys.argv = ['x']; sys.path.insert(0, 'LABS/tplant'); import tplant as T
T.filed(); T.pins(); px, a2, torch = T.E.frozen(); P = T.cg5.Pack(T.E.PACK, 0, 'train'); z, H_ = T.load_items(); _, K = T.E.load_props(type('A', (), dict(out=T.EF)))
nm = 'T3__RP__1A__s124'; nms, load = T.readers(px, a2, torch, [nm]); idx = list(range(10)); w0 = sorted({H_[i]['hw'] for i in idx})
zz = {'hw': np.array(w0)}; X = T.score_reader(px, a2, torch, P, load(nm), nm, zz, [H_[i] for i in idx], K); S = np.load(f'{T.OUT}/TP__{nm}.npz')['X'][:, :, idx]
d = np.abs(X - S); ok = np.isfinite(S); print(f'{nm} alone, the first {len(idx)} hosts (windows {w0}) x {len(T.VER)} versions x 3 regions: largest difference {np.nanmax(d[ok]):.3g}; {int((d[ok] > 1e-6).sum())} of {int(ok.sum())} differ by > 1e-6 -> ' + ('EXACT' if (d[ok] <= 1e-6).all() else 'MISMATCH'))
