"""the painter lab: (288) 69fde113 UNOFFICIAL PREVIEW of DIVERSE Part A parts (DVA1 / DVA4) on P4A's faint letters. Not the read: no words, no interval, no better / worse; never cited as a result.
Made from preview_bsl 3a164d1f by swaps: imports read_p4dva.py 5b2712e0 UNCHANGED (its weight() for DVA1 / DVA4 and, through read_p4r2 4d262088, for R2-1's cells); P.common(a) with the read's freeze / test rules args (refuses without R114).
For each D part present and each comparator part from R2-1 (U1R0 for DVA1, U4R0 for DVA4; r2/parts): the read's part checks (code, device cpu, threads 3, names, weight, freeze, same letters), then the per-seed value:
  f(INTACT letter - NEAR) with est()'s sqrt(n)-per-place weighting over the letters finite in every loaded part (the read's common set spans 19 cells, so counts are printed).
Places from LAB's PLACES_P4_letters.npz 'P4A' list, used only if the parts' letter counts say place_differs_from_list == 0 and the list length equals the part rows.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4dva as M; sys.argv = _argv
P, R = M.P, M.R; R.md5(M.__file__) == '5b2712e068102723bba626580caf88ec' or R.stop('read_p4dva.py is not 5b2712e0')
LABEL = ('Unofficial preview: one run, not the read, no words. One run can differ from another by about 0.015 just from its seed, so a single run can mislead. The read decides.')
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('roots', 'partdir_r2', 'partdir_dv')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]
a = p.parse_args(); P.common(a)
S, LET, have = {}, None, {}
for x, d_ in (('U1R0', a.partdir_r2), ('U4R0', a.partdir_r2), ('DVA1', a.partdir_dv), ('DVA4', a.partdir_dv)):
    for s in M.CELLS[x][1]:
        n = M.NM(x, s); f = f'{d_}/part_{n}.npz'
        if not os.path.exists(f): x in M.DV or R.stop(f'comparator part {n} missing'); continue
        Q = np.load(f, allow_pickle=False); h = M.weight(a, n); code = M.ME() if x in M.DV else M.R2.ME()
        str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
        LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); have.setdefault(x, []).append((s, n, R.md5(f)))
('DVA1' in have or 'DVA4' in have) or R.stop('no Part A part yet')
C = json.loads(LET); C.get('place_differs_from_list') == 0 or R.stop('places differ from the LAB list: preview cannot use it')
LT = json.loads(str(np.load(f'{P.LB}/PLACES_P4_letters.npz', allow_pickle=False)['letters']))['P4A']; pl0 = np.array([e['place'] for e in LT])
nL = len(S[have['U4R0'][0][1]]); nL == len(pl0) == C['kept'] or R.stop(f'row count {nL} vs list {len(pl0)} vs kept {C.get("kept")}')
IT = {n: np.array([q[0] - q[1] for q in S[n]], dtype=float) for x in have for _, n, _ in have[x]}; keep = np.all([np.isfinite(v) for v in IT.values()], 0); pl = pl0[keep]
up, g = np.unique(pl, return_inverse=True); nl = np.bincount(g, minlength=len(up)); w = np.sqrt(nl)
f = lambda V: (w * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / w.sum()
print(LABEL); print(f'preview_dva {R.md5(os.path.abspath(__file__))}; read_p4dva {M.ME()}; letters finite in every loaded part: {int(keep.sum())} on {len(up)} places (the read uses its 19-cell common set; filed 1 642 / 162)')
for x, cmp_ in (('DVA1', 'U1R0'), ('DVA4', 'U4R0')):
    for s, n, m in have.get(x, []): print(f'{x} s{s} (part {m}): {f(IT[n][keep]):+.4f}')
    if x in have: pub = [(s, f(IT[n][keep])) for s, n, _ in have[cmp_]]; print(f'comparator {cmp_} (R2-1) on P4A per seed: ' + ', '.join(f's{s} {v:+.4f}' for s, v in pub) + f'; mean {np.mean([v for _, v in pub]):+.4f}' + (' (U1R0 caveat (279): read unusually low in R2-1)' if cmp_ == 'U1R0' else ''))
print('parts: ' + '; '.join(f'{n} {m}' for x in have for _, n, m in have[x])); print('replay: not run ((285))')
