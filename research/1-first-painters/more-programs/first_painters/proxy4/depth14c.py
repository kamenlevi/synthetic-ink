"""REPORT-ONLY, the judge (46) §2: depth14.py's comparison once more with the depth SPREAD OFF. Every letter sits at the filed 0814 law's centre (c = 0 for both painters, so shift 0); nothing else differs: same windows, places, halves, seeds, bars and limits. Its own calibration: truth = the place's own real ink at its own depth, -3 / +3 = that ink 3 layers shallower / deeper. Filed by md5 before any number; printed whatever it shows. Decides nothing.
The distance limit and the offset are depth14's, so a pass means 'the painter's ink sits where 0814's real ink sits', not 'the training crops do': those keep the filed spread.
"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import depth14 as G
assert G.m5(G.__file__) == 'f0af48b20f601eda69c4f45d305c7b72' and all(G.L['depth'][f'{m} {G.SC}']['c'] == 0 for m in (0, 1)), 'REFUSED: not the filed depth14.py, or the law has another centre'
G.U.shift = lambda r, c: 0; G.U.first = lambda L, m, sc, g: 0          # place() draws again only for letters below the floor; depth14 reads the FIRST shift, so a redraw never reaches the print
a = sys.argv[1:]; assert a and a[0] in ('calib', 'read') and all('CENTRE' in os.path.basename(p) for p in ([a[1]] if a[0] == 'calib' else [a[1], a[4]])), 'REFUSED: file names must say CENTRE, so the two calibrations are never mixed'
print('SPREAD OFF (the judge (46) 2), every letter at the law\'s centre, shift 0 |', G.m5(os.path.abspath(__file__))); dict(calib=G.calib, read=G.read)[a[0]](*a[1:])
