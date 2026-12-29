""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, away_spots as AS, train3d as T3; from scipy import ndimage as ndi; from collections import defaultdict
px = T3.A.frozen()[1]; SH = json.load(open(sys.argv[3])); sp = json.load(open(sys.argv[2])); keep = {n for n in SH['rows'] if n not in SH['dropped']}
for fold in (0, 1):
    P = AS.cg5.Pack(sys.argv[1], fold, 'train'); comp = {q['win']: q['comp'] for q in json.load(open(f'{sys.argv[1]}/MANIFEST_V5.json'))['windows']}; R = defaultdict(list)
    for w, n in enumerate(P.names):
        v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w])
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            k = int(P.comps[j, 1]); m = lab == k
            if m.sum() < 100: continue
            t = np.median(np.asarray(P.t[w])[m]); R[P.w[w]['sample']].append((float((v[:, m] == 0).mean()), n, comp[n], int(np.digitize(t, px.CUTS))))
    for s, r in R.items(): g = np.array([q[0] for q in r]); print(f'fold {fold} {s}: {len(g)} letters (100 px+), empty px: median {np.median(g):.3%}, letters with 1 % or more {int((g >= .01).sum())} ({(g >= .01).mean():.1%}), over 10 % {int((g > .1).sum())}; share of all letter px {g.mean():.3%}')
    if fold == 0:
        for c in ('0A', '0B'):
            T = set(sp['cells'][c]['test']) & keep; print('cell', c, 'reads', len(T), 'of', len(sp['cells'][c]['test']), 'windows:', {s: (len(q := [x for x in r if x[1] in T and x[3] == 0 and x[0] < .01]), 'faint letters,', len({x[2] for x in q}), 'places') for s, r in R.items()})
