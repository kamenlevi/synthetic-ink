""""""
import sys, os, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import read_mix3 as R3; R = R3.R
P, L, C = R.letters(*sys.argv[1:4], False); rng = np.random.default_rng(3); pe = {p: rng.normal(0, .03) for p in {e['place'] for e in L}}; S = {}
for x in ('MB', 'MX', 'MS', 'MH', 'MF'):
    for s in R.SEEDS:
        if x in ('MH', 'MF') and s == 514: continue
        S[f'T3__{x}__0B__s{s}'] = [(.55 + pe[e['place']] + rng.normal(0, .08) + .03 * (x == 'MS') + .05 * (x == 'MF'), .5, [.5] * len(e['near'])) for e in L]
J4, o4 = R3.L4(L, S, C); J, out = R.lines(L, S, C)
print('(1) 4-seed block unchanged:', out[:len(o4)] == o4, '| 4-seed arms:', J['arms'])
b3 = out[len(o4):]; print('(2) 3-seed block:'); print('    ' + '\n    '.join(q for q in b3 if ' - M' in q and '(ii) all' in q or 'MS - MH (arm' in q or 'CONTROLS' in q or 'THREE' in q))
print('    3-seed pairings:', sorted({q.split(' | ', 1)[1].split(' (')[0] for q in b3 if ' | ' in q and ' - M' in q and 'CONTROL' not in q}), '| 3-seed arms:', J['three_seeds']['arms'], '| words allowed:', J['three_seeds']['words_allowed'])
print('    any 4-seed MS / MX / MB line repeated in the 3-seed block:', [q for q in b3 if ' | ' in q and not R3.TAG(q.split(' | ', 1)[1])])
S5 = dict(S); [S5.__setitem__(f'T3__{x}__0B__s514', [(10., .5, [.5] * len(e['near'])) for e in L]) for x in ('MH', 'MF')]; J5, o5 = R.lines(L, S5, C)
print('(3) MH_514 / MF_514 poisoned (+10) and present: 3-seed block unchanged:', o5[len(o5) - len(b3):] == b3, '| 3-seed lines equal:', J5['three_seeds']['lines'] == J['three_seeds']['lines'])
S6 = {k: v for k, v in S.items() if k != 'T3__MS__0B__s514'}
try: R.lines(L, S6, C); print('(4) MS_514 missing: NOT REFUSED')
except SystemExit as e: print('(4) MS_514 missing: refused')
S7 = {k: v for k, v in S.items() if k != 'T3__MH__0B__s512'}
try: R.lines(L, S7, C); print('    MH_512 missing: NOT REFUSED')
except SystemExit as e: print('    MH_512 missing: refused')
