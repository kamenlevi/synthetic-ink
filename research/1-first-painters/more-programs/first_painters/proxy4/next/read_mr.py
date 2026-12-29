"""
scoring, statistics, controls and words, exactly as read_mix2.py 3d699f40 used it for MIXREAD2. ONLY the arms and their pairings change:
  arms MB, MX (the practice run's seal MIX_SEAL d7b9dcc6, re-read) and MR (train3arms4.py at the md5 the checker confirms after KREF_R is written in; seeds 511-514, cell 0B, net HS);
  pairings: MX - MB and MR - MB (every arm against MB), and MR - MX. One text change of read_mix's lines(), shown below. Device: Mac GPU (mps) through gpuq, alone, as the first reading.
CHECK: MB and MX are scored again from the same seal and code path; the largest difference from the first reading's saved scores (MIXREAD_scores.npz e90eefb4) is printed and must be 0,
  else STOP before any line. This is the integrity re-score with known weights.
THE WORDS (read_mix's, unchanged): on lines (i) non-bright letters and (ii) all faint letters, AHEAD if the 95 % interval's lower end > 0, BEHIND if the upper end < 0, else NO DIFFERENCE SHOWN;
  only if CONTROLS PASS ((a) MB alone INTACT > 0; (b) MX - MB with letter / NEAR swapped by a coin includes 0). (iii) and 0814-apart lines carry no word.
WHAT DECIDES (112): 'MR - MX (ii) all faint letters -> AHEAD' = MR beats MX; only then is (112)'s bar run. Anything else: MR does not beat MX, and (112) is not run for MR.
  MR - MB is read beside it (is MR's paint any use over no paint).
REFUSALS: every MR weight of seeds 511-514 must be there (no 3-seed fallback); records must name arm MR, cell 0B, the seed, net HS, train3arms4.py at --train-md5, split / steps as MIX_SEAL,
  not dry; (105) test rules R114 names these letters; reads once.
  seal_mr  ROOT[,ROOT..] MIX_SEAL TRAIN_MD5 OUT.json
  read_mr  PACK SPLIT3 SHARES ROOTS MR_SEAL FIRST_SCORES OUT --test rules F --test rules-md5 M --device D [--go F]"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b')
MIXSEAL, FIRST = 'd7b9dcc6999603ca6de99b123da1f530', 'e90eefb4a356db8899250d2e15207fe2'
src = inspect.getsource(R.lines); old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; src.count(old) == 1 or R.stop('lines() differs'); exec(src.replace(old, "[(x, 'MX') for x in ('MR',) if x in arms]"), R.__dict__)
R.ARMS = ('MB', 'MX', 'MR')
def seal_mr(roots, mix, train_md5, out):
    os.path.exists(out) and R.stop('a seal exists'); R.md5(mix) == MIXSEAL or R.stop('not the practice seal'); Z = json.load(open(mix)); W = {n: h for n, h in Z['weights'].items() if n.split('__')[1] in ('MB', 'MX')}
    sum(n.split('__')[1] == 'MB' for n in W) == sum(n.split('__')[1] == 'MX' for n in W) == len(R.SEEDS) or R.stop('MB / MX need every seed')
    for s in R.SEEDS:
        n = f'T3__MR__{R.CELL}__s{s}'; r = R.find(roots, n); r is None and R.stop(f'{n} missing: MR needs all four seeds')
        J = json.load(open(f'{r}/{n}.json')); c = ast.literal_eval(J['code']) if isinstance(J['code'], str) else J['code']
        (J['arm'], J['cell'], J['seed'], J['net']) == ('MR', R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms4.py') == train_md5 and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, code, split, length or dry differ')
        W[n] = J['weights']
    json.dump(dict(arms={a: sum(n.split('__')[1] == a for n in W) for a in R.ARMS}, weights=W, split=Z['split'], steps=Z['steps'], dry=False, mix_seal=MIXSEAL, train3arms4=train_md5, when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('LIST_ec5', len(W), 'weights', R.md5(out))
def read_mr(a):
    (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or R.stop('no gpuq grant')
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters'); Z = json.load(open(a.seal)); Z.get('mix_seal') == MIXSEAL and not Z['dry'] or R.stop('not an MR seal of the practice seal'); R.md5(a.split) == Z['split'] or R.stop('other split'); R.md5(a.first) == FIRST or R.stop('not the first reading\'s scores')
    P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); S = R.score(a, P, L, Z); F = json.loads(str(np.load(a.first)['S']))
    d = max(abs(x - y) for n in F if n in S for p, q in zip(F[n], S[n]) for x, y in zip([p[0], p[1]] + p[2], [q[0], q[1]] + q[2])); nmx = sum(n in S for n in F)
    print(f'LARGEST MB / MX DIFFERENCE FROM THE FIRST READING ({nmx} weights): {d:.3g}', flush=True); (d == 0 and nmx == 2 * len(R.SEEDS)) or R.stop('MB / MX differ from the first reading')
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), first_diff=d); J, out = R.lines(L, S, C)
    dec = J['lines'].get('MR - MX (ii) all faint letters', {}); beats = dec.get('word') == 'AHEAD'; out.append(f"(112) DECIDER: MR - MX (ii) all faint letters -> {dec.get('word') or 'no word'}: MR {'BEATS' if beats else 'DOES NOT BEAT'} MX; (112)'s bar {'is run' if beats else 'is not run'} for MR")
    J |= dict(seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), read_mix=R.md5(R.__file__), filed=a.filed_md5, first_diff=d, mr_beats_mx=beats); print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    if sys.argv[1] == 'seal_mr': seal_mr(*sys.argv[2:6]); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'first', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); p.add_argument('--device', default='mps', choices=['cpu', 'mps']); p.add_argument('--go'); a = p.parse_args(); a.cmd == 'read_mr' or R.stop('unknown command'); read_mr(a)
