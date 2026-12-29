"""the painter lab: (288) 69fde113 UNOFFICIAL PREVIEW of one FU5 part on P4B's faint letters. Not the read: no words, no interval, no better / worse; never cited as a result.
Imports read_p4fu5.py 5564eb45 UNCHANGED (its weight(), CODE, nm and read_p4h / read_p4 / read_mix through it) and P.common(a) with the read's own freeze / test rules args (refuses without R114).
For each FU5 part present and each PUB part (read1/parts): the same checks the read makes (code, device cpu, threads 3, names, weight, freeze, same letters), then the per-seed value the read's SEED NOISE line uses:
  f(INTACT letter - NEAR, equal place weights) with est()'s sqrt(n)-per-place weighting, over the letters finite in every loaded part (FU5 parts present + PUB s511-513; the read's common set spans ten cells, so counts are printed).
Places come from LAB's PLACES_P4_letters.npz (P4B list), used only when the parts' own letter counts say place_differs_from_list == 0 and the list length equals the part rows.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4fu5 as M; sys.argv = _argv
P, R = M.P, M.R; R.md5(M.__file__) == '5564eb45ad1334b8bf7ee2306ed5f999' or R.stop('read_p4fu5.py is not 5564eb45')
LABEL = ('Unofficial preview: one run, not the read, no words. One run can differ from another by about 0.015 just from its seed, so a single run can mislead. The read decides.')
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('roots', 'partdir1', 'partdir3')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]
a = p.parse_args(); P.common(a)
S, LET, have = {}, None, {}
for x, d_ in (('PUB', a.partdir1), ('FU5', a.partdir3)):
    for s in M.SEEDS:
        n = f'T3__FU5__0B__s{s}' if x == 'FU5' else M.nm(x, s); f = f'{d_}/part_{n}.npz'
        if not os.path.exists(f): x == 'PUB' and R.stop(f'PUB part {n} missing'); continue
        Q = np.load(f, allow_pickle=False); h = M.weight(a, n); code = M.ME() if x == 'FU5' else M.CODE[x]
        str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
        LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); have.setdefault(x, []).append((s, n, R.md5(f)))
'FU5' in have or R.stop('no FU5 part yet')
C = json.loads(LET); C.get('place_differs_from_list') == 0 or R.stop('places differ from the LAB list: preview cannot use it')
LT = json.loads(str(np.load(f'{P.LB}/PLACES_P4_letters.npz', allow_pickle=False)['letters']))['P4B']; pl0 = np.array([e['place'] for e in LT])
nL = len(S[have['PUB'][0][1]]); nL == len(pl0) == C['kept'] or R.stop(f'row count {nL} vs list {len(pl0)} vs kept {C.get("kept")}')
IT = {n: np.array([q[0] - q[1] for q in S[n]], dtype=float) for x in have for _, n, _ in have[x]}; keep = np.all([np.isfinite(v) for v in IT.values()], 0); pl = pl0[keep]
up, g = np.unique(pl, return_inverse=True); nl = np.bincount(g, minlength=len(up)); w = np.sqrt(nl)
f = lambda V: (w * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / w.sum()
print(LABEL); print(f'preview_fu5 {R.md5(os.path.abspath(__file__))}; read_p4fu5 {M.ME()}; letters finite in every loaded part: {int(keep.sum())} on {len(up)} places (the read uses its ten-cell common set; filed 1 542 / 161)')
pub = [(s, f(IT[n][keep])) for s, n, _ in have['PUB']]
for s, n, m in have['FU5']: print(f'FU5 s{s} (part {m}): {f(IT[n][keep]):+.4f}')
print('comparator PUB on P4B per seed: ' + ', '.join(f's{s} {v:+.4f}' for s, v in pub) + f'; mean {np.mean([v for _, v in pub]):+.4f}')
print('parts: ' + '; '.join(f'{n} {m}' for x in have for _, n, m in have[x])); print('replay: not run ((285))')
