"""REPORT-ONLY post-hoc diagnostic (17 Dec, after the 1A/1B runs): on <cell>-0814, where does the same-mask halo 2-8 spread of real letters
(var REAL - var HOST) come from? Split: letters WITH an own-window bare spot vs WITHOUT one (crowded / low-coverage windows), and the
"""
import sys, numpy as np
sys.path.insert(0, 'LABS/LAB_PURITY_0211/fitfix/code'); import analyse as A
Z = dict(np.load(sys.argv[1], allow_pickle=False)); c = str(Z['cell']); sc, place = Z['scroll'].astype(str), Z['place'].astype(str)
own = (Z['oyx'][:, 0] >= 0) if Z['oyx'].ndim == 2 else None
for gr in ('PHerc0814', 'PHerc0139'):
    for lab, m, sub in (('same, all', 'same', None), ('same, with own spot', 'same', True), ('same, NO own spot', 'same', False), ('same3, with own spot', 'same3', True)):
        ix = Z[f'{m}|ix']; sel = sc[ix] == gr
        if sub is not None: sel &= own[ix] == sub
        if sel.sum() < 8: print(f'  {c} {gr[5:]} {lab:22s} n {int(sel.sum())}: too few'); continue
        R, T, H = (Z[f'{m}|{s}'][sel, 4] for s in ('REAL', 'TODAY', 'BLANK')); val = ~np.isnan(R) & ~np.isnan(T) & ~np.isnan(H)
        W = A.draws(place[ix][sel], A.NB, A.SEED) * val; vr, vt, vh = (A.mv(W, x)[1] for x in (R, T, H)); mr, mh = A.mv(W, R)[0], A.mv(W, H)[0]
        d = A.ci(vr - vh); g = A.ci(np.maximum(vr - vh, 0) - np.maximum(vt - vh, 0)); mm = A.ci(mr - mh)
        print(f'  {c} {gr[5:]} {lab:22s} n {int(val.sum()):3d} ({len(np.unique(place[ix][sel]))} places)  var R - var H {A.fmt(d)}  G {A.fmt(g)}  mean R - H {A.fmt(mm)}')
