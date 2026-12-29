"""the painter lab: (288) 69fde113 UNOFFICIAL PREVIEW of one DIVERSE Part B part (DVB4) on P4B's faint letters. Not the read: no words, no interval, no better / worse; never cited as a result.
Imports read_p4dvb.py cf138959 UNCHANGED (its weight() for DVB4 and, through read_p4fu5 5564eb45, for FU5; read_p4 / read_mix through it). Made from preview_bsl 3a164d1f by name swaps; comparator FU5 (the read's) and P.common(a) with the read's own freeze / test rules args (refuses without R114).
For each DVB4 part present and each FU5 part (r3/fu5/parts): the same checks the read makes (code, device cpu, threads 3, names, weight, freeze, same letters), then the per-seed value the read's SEED NOISE line uses:
  f(INTACT letter - NEAR, equal place weights) with est()'s sqrt(n)-per-place weighting, over the letters finite in every loaded part (DVB4 parts present + FU5 s511-513; the read's common set spans eleven cells, so counts are printed).
Places come from LAB's PLACES_P4_letters.npz (P4B list), used only when the parts' own letter counts say place_differs_from_list == 0 and the list length equals the part rows.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4dvb as M; sys.argv = _argv
P, R = M.P, M.R; R.md5(M.__file__) == 'cf138959c6f5b7439e5b8f8530eedcdf' or R.stop('read_p4dvb.py is not cf138959')
LABEL = ('Unofficial preview: one run, not the read, no words. One run can differ from another by about 0.015 just from its seed, so a single run can mislead. The read decides.')
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('roots', 'partdir3', 'partdir4')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]
a = p.parse_args(); P.common(a)
S, LET, have = {}, None, {}
for x, d_ in (('FU5', a.partdir3), ('DVB4', a.partdir4)):
    for s in M.SEEDS:
        n = M.NM(x, s); f = f'{d_}/part_{n}.npz'
        if not os.path.exists(f): x == 'FU5' and R.stop(f'FU5 part {n} missing'); continue
        Q = np.load(f, allow_pickle=False); h = M.weight(a, n); code = M.ME() if x == 'DVB4' else M.F5.ME()
        str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
        LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); have.setdefault(x, []).append((s, n, R.md5(f)))
'DVB4' in have or R.stop('no DVB4 part yet')
C = json.loads(LET); C.get('place_differs_from_list') == 0 or R.stop('places differ from the LAB list: preview cannot use it')
LT = json.loads(str(np.load(f'{P.LB}/PLACES_P4_letters.npz', allow_pickle=False)['letters']))['P4B']; pl0 = np.array([e['place'] for e in LT])
nL = len(S[have['FU5'][0][1]]); nL == len(pl0) == C['kept'] or R.stop(f'row count {nL} vs list {len(pl0)} vs kept {C.get("kept")}')
IT = {n: np.array([q[0] - q[1] for q in S[n]], dtype=float) for x in have for _, n, _ in have[x]}; keep = np.all([np.isfinite(v) for v in IT.values()], 0); pl = pl0[keep]
up, g = np.unique(pl, return_inverse=True); nl = np.bincount(g, minlength=len(up)); w = np.sqrt(nl)
f = lambda V: (w * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / w.sum()
print(LABEL); print(f'preview_dvb {R.md5(os.path.abspath(__file__))}; read_p4dvb {M.ME()}; letters finite in every loaded part: {int(keep.sum())} on {len(up)} places (the read uses its eleven-cell common set; filed 1 542 / 161)')
pub = [(s, f(IT[n][keep])) for s, n, _ in have['FU5']]
for s, n, m in have['DVB4']: print(f'DVB4 s{s} (part {m}): {f(IT[n][keep]):+.4f}')
print('comparator FU5 on P4B per seed: ' + ', '.join(f's{s} {v:+.4f}' for s, v in pub) + f'; mean {np.mean([v for _, v in pub]):+.4f}')
print('parts: ' + '; '.join(f'{n} {m}' for x in have for _, n, m in have[x])); print('replay: not run ((285))')
