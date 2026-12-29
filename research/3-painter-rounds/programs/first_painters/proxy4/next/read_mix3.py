"""THE PAIRED SECOND READING WITH MH / MF ON THREE SEEDS (the test rules the test rules ea5edeab; (b) of the painter lab 04:15, the checker's terms 04:15). read_mix2.py 3d699f40 UNCHANGED (seal2, scoring, the MB / MX = first reading check, the stop time); read_mix.py cd485b4b UNCHANGED.
WHY: arms2b-0b-514 trained only MS (slow host); both rescue attempts were refused by pod3d's 12-core guard. So MH_514 and MF_514 don't exist, and read_mix.lines keeps only arms with all four seeds.
WHAT IS ADDED, after the 4-seed lines (exactly (a), printed first and unchanged):
  
  MH - MB, MF - MB, MH - MX, MF - MX, MF - MS, MS - MH (ALIGNMENT on (i)), and MH / MF alone. Both arms of each pair are on seeds 511-513.
  MS, MX and MB keep their 4-seed lines above; nothing in the 4-seed block changes.
  WORDS on the 3-seed lines need BOTH the 4-seed controls AND the 3-seed controls to pass.
REFUSAL ((125)): every weight must be there except MH and MF of seed 514 (and MN, stopped by (123)); any other missing weight stops before a line.
"""
import os, sys, hashlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import read_mix2 as R2; R = R2.R
hashlib.md5(open(R2.__file__, 'rb').read()).hexdigest() == '3d699f406424b5beb6448ae4ac0b5844' or R.stop('read_mix2.py is not the checked 3d699f40')
L4, S3 = R.lines, (511, 512, 513); T3 = '3 seeds (511-513)'; TAG = lambda k: 'MH' in k or 'MF' in k or k.startswith('CONTROL')
def lines3(L, S, C):
    need = [f'T3__{x}__{R.CELL}__s{s}' for x in ('MB', 'MX', 'MS') for s in R.SEEDS] + [f'T3__{x}__{R.CELL}__s{s}' for x in ('MH', 'MF') for s in S3]; miss = [n for n in need if n not in S]; miss and R.stop(f'(125): missing weights {miss}')
    J, out = L4(L, S, C); ok4 = 'CONTROLS PASS' in out; keep = R.SEEDS; R.SEEDS = S3
    try: J3, o3 = L4(L, {n: v for n, v in S.items() if int(n.rsplit('s', 1)[1]) in S3}, C)
    finally: R.SEEDS = keep
    ok3 = 'CONTROLS PASS' in o3; o3 = [q for q in o3 if TAG(q)]
    if not ok4: o3 = [q.split('  -> ')[0] + ('  (no word: the 4-seed controls failed)' if '  -> ' in q else '') for q in o3]; [v.__setitem__('word', '') for v in J3['lines'].values()]
    out += ['', 'THREE SEEDS (511-513), MH and MF lines only (the checker 04:15, (b)); 514 has MS only. MS, MX and MB keep their 4-seed lines above.'] + [f'{T3} | ' + q for q in o3]
    J['three_seeds'] = dict(seeds=list(S3), arms=J3['arms'], controls_pass=ok3, words_allowed=ok3 and ok4, lines={f'{T3} | {k}': v for k, v in J3['lines'].items() if TAG(k)}); J['code3'] = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(); return J, out
R.lines = lines3
if __name__ == '__main__':                                                                    # read_mix2's own command line, calling its unchanged seal2 / read2
    import argparse
    if sys.argv[1] == 'seal2': R2.seal2(*sys.argv[2:5]); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'first', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--stop', required=True); p.add_argument('--go'); R2.read2(p.parse_args())
