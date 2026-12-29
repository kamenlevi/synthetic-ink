"""THE PAIRED SECOND READING, arms version 2 (the test rules; PF0_ARMS2.md). read_mix.py cd485b4b UNCHANGED for letters, NEAR, D, b, scoring, statistics, controls and words; ONLY the arms and their pairings change:
  arms MB, MX (the practice run's seal MIX_SEAL d7b9dcc6, re-read) and MN, MS, MH, MF (train3arms2.py 65507e89, seeds 511-514);
  pairings: every arm against MB; MN, MS, MH, MF against MX; MF against MN and against MS, if both exist (two text changes of read_mix's lines(), shown below); MS against MH, ALIGNMENT on (i). Device: Mac GPU (mps) through gpuq, as the first reading.
CHECK: MB and MX are scored again from the same seal and code path; the largest difference from the first reading's saved scores (MIXREAD_scores.npz e90eefb4) is printed and must be 0, else STOP before any line.
STOP TIME: refuses to start after --stop (local HH:MM), and stops if a reader finishes after it.
  seal2  ROOT[,ROOT..] MIX_SEAL OUT.json        the 16 new weights against their records (net HS, cell 0B, train3arms2 65507e89, steps and split as MIX_SEAL, not dry) + MIX_SEAL's 8; once
  read2  PACK SPLIT3 SHARES ROOTS SEAL2 FIRST_SCORES OUT --test rules F --test rules-md5 M --device D --stop HH:MM [--go F]"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b')
NEW, A2 = ('MN', 'MS', 'MH', 'MF'), ('train3arms2.py', '65507e8909091f4f5cc9c97f92e578c6'); MIXSEAL, FIRST = 'd7b9dcc6999603ca6de99b123da1f530', 'e90eefb4a356db8899250d2e15207fe2'
src = inspect.getsource(R.lines); old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; src.count(old) == 1 or R.stop('lines() differs'); exec(src.replace(old, "[(x, 'MX') for x in ('MN', 'MS', 'MH', 'MF') if x in arms] + [('MF', r) for r in ('MN', 'MS') if 'MF' in arms and r in arms]"), R.__dict__)   # THE TWO TEXT CHANGES: MN against MX; MF against MN and MS ((120) 4, the checker 02:47), skipped when an arm is missing
R.ARMS = ('MB', 'MX') + NEW
def seal2(roots, mix, out):
    os.path.exists(out) and R.stop('a seal exists'); R.md5(mix) == MIXSEAL or R.stop('not the practice seal'); Z = json.load(open(mix)); W, miss = dict(Z['weights']), []
    for arm in NEW:
        for s in R.SEEDS:
            n = f'T3__{arm}__{R.CELL}__s{s}'; r = R.find(roots, n)
            if r is None: miss.append(n); continue
            J = json.load(open(f'{r}/{n}.json')); c = ast.literal_eval(J['code']) if isinstance(J['code'], str) else J['code']; (J['arm'], J['cell'], J['seed'], J['net']) == (arm, R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get(A2[0]) == A2[1] and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, code, split, length or dry differ')
            W[n] = J['weights']
    json.dump(dict(arms={a: sum(n.split('__')[1] == a for n in W) for a in R.ARMS}, weights=W, missing=miss, split=Z['split'], steps=Z['steps'], dry=False, mix_seal=MIXSEAL, when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('LIST_ec5', len(W), 'weights; missing', miss, R.md5(out))
def read2(a):
    hm = lambda: time.strftime('%H:%M'); late = lambda: hm() >= a.stop and hm() < '12:00'
    late() and R.stop(f'past the stop time {a.stop}'); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or R.stop('no gpuq grant')
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters'); Z = json.load(open(a.seal)); Z.get('mix_seal') == MIXSEAL and not Z['dry'] or R.stop('not a seal2 of the practice seal'); R.md5(a.split) == Z['split'] or R.stop('other split'); R.md5(a.first) == FIRST or R.stop('not the first reading\'s scores')
    P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); sc0 = R.score
    def timed(a_, P_, L_, Z_):
        S = {}
        for n, h in Z_['weights'].items():
            S |= sc0(a_, P_, L_, dict(weights={n: h}))
            late() and R.stop(f'past the stop time {a.stop} after {n}')
        return S
    S = timed(a, P, L, Z); F = json.loads(str(np.load(a.first)['S'])); d = max(abs(x - y) for n in F for p, q in zip(F[n], S[n]) for x, y in zip([p[0], p[1]] + p[2], [q[0], q[1]] + q[2]))
    print(f'LARGEST MB / MX DIFFERENCE FROM THE FIRST READING: {d:.3g}', flush=True); d == 0 or R.stop('MB / MX differ from the first reading')
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), first_diff=d); J, out = R.lines(L, S, C); J |= dict(seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), read_mix=R.md5(R.__file__), filed=a.filed_md5, first_diff=d); print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    if sys.argv[1] == 'seal2': seal2(*sys.argv[2:5]); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'first', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--stop', required=True); p.add_argument('--go'); read2(p.parse_args())
