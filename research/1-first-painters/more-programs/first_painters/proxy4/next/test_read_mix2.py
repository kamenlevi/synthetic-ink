""""""
import sys, os, json, inspect, subprocess, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import read_mix2 as R2; R = R2.R
print('(1) arms:', R.ARMS, '| lines() replaced from text:', R.lines.__code__.co_filename == '<string>')
P, L, C = R.letters(*sys.argv[1:4], False); rng = np.random.default_rng(2); pe = {p: rng.normal(0, .03) for p in {e['place'] for e in L}}; S = {}
for x in R.ARMS:
    for s in R.SEEDS: S[f'T3__{x}__0B__s{s}'] = [(.55 + pe[e['place']] + rng.normal(0, .08) - .03 * (x == 'MN') + .03 * (x == 'MS') + .05 * (x == 'MF'), .5, [.5] * len(e['near'])) for e in L]
J, out = R.lines(L, S, C); print('(2)', '\n    '.join(q for q in out if any(k in q for k in ('MN - MX', 'MS - MX', 'MS - MH', 'CONTROLS', 'MN - MB (ii)', 'MF - MS', 'MF - MN')))); pairs = sorted({q.split(' (')[0] for q in out if ' - M' in q and 'CONTROL' not in q}); print('    every pairing printed:', pairs)
r = subprocess.run([sys.executable, '-B', f'{H}/read_mix2.py', 'seal2', sys.argv[4], 'LABS/first_painters/data/teach/MIX_SEAL.json', 'TMP'], capture_output=True, text=True); print('(3) dry arms weights:', [q for q in r.stdout.splitlines() if 'STOP' in q or 'LIST_ec5' in q])
r = subprocess.run([sys.executable, '-B', f'{H}/read_mix2.py', 'read2', *sys.argv[1:4], 'x', 'x', 'x', 'TMP', '--test rules', 'x', '--test rules-md5', 'x', '--device', 'cpu', '--stop', '00:00'], capture_output=True, text=True); print('    late start:', [q for q in r.stdout.splitlines() if 'STOP' in q])
