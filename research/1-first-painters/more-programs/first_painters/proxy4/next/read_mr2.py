"""
ranking, statistics (est, 95 %), controls and words, exactly as read_mr.py 15733d41 used it; read_avg.py 36ad022f's score3 for the maps (SINGLE and AVG4 only; AVG8 dropped to save time).
ARMS: MB, MX, MR from MR_SEAL ad364454 (12 weights) and MR2 (= M2) seeds 511-514 from MR2_SEAL (seal_mr2: cell 0B, net HS, train3arms5.py at --train-md5, split / steps as MIX_SEAL, not dry;
  all four seeds required). PAIRINGS (one text change of read_mix.lines): every arm - MB; MR - MX, M2 - MX; M2 - MR.
INTEGRITY ((175)(d)): MB / MX / MR are scored again; every SINGLE and AVG4 score must equal AVGREAD_scores.npz b897bae2 exactly (whose SINGLE = MRREAD's), else STOP before any line.
  --integrity all: all 12 weights (filed default); one: seed 511 of each arm (3 weights), the other 9 taken from AVGREAD's saved scores (only if the judge allows; saves ~18 min of GPU).
LINES AND WORDS: read_mix.lines on the SINGLE scores decides (controls, (i) / (ii) words, (iii), 0814 apart); the same lines on AVG4 are printed beside with no word.
THE DECIDER ((175)(e)): 'M2 - MX (ii) all faint letters -> AHEAD' = MR2 beats MX; only then is (112)'s bar run. M2 - MB and M2 - MR beside.
TAGS ((175)(f), (g)), on SINGLE, 95 %, read_mix.est:
  SPLIT: M2 - MX (ii) for 0139 alone and 0500P2 alone; tag if a scroll alone reads the opposite word (AHEAD vs BEHIND).
  SEED-SENSITIVE: M2 - MX (ii) per seed and leaving each seed out (rows of est = the remaining seeds); tag if any leave-one-out word differs from the decider's.
  A tagged AHEAD goes to the judge before (112).
  BARE-FIRING (a warning): each arm's mean score on bare NEAR sites (q[1], the mean NEAR rank); M2 - MX on it, paired by letter, (ii) letters; tag if the lower end > 0.
  read_mr2 seal  ROOT[,ROOT..] MR_SEAL TRAIN_MD5 OUT.json
  read_mr2 read  PACK SPLIT3 SHARES ROOTS MR2_SEAL AVG_SCORES OUT --test rules F --test rules-md5 M --device D [--go F] [--integrity all|one]
  read_mr2 test  (made-up scores through the lines and tags; not a result)"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b'); R.md5(RA.__file__) == '36ad022f73c659faab41b2c9f6cc1e96' or R.stop('read_avg.py is not 36ad022f')
MRSEAL, MIXSEAL, AVGSC = 'ad364454215175d9d1b622f1299731ac', 'd7b9dcc6999603ca6de99b123da1f530', 'b897bae26e296e3239eb8a64600f9df6'
src = inspect.getsource(R.lines); old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; src.count(old) == 1 or R.stop('lines() differs')
exec(src.replace(old, "[(x, 'MX') for x in ('MR', 'M2') if x in arms] + [(x, 'MR') for x in ('M2',) if x in arms and 'MR' in arms]"), R.__dict__)
R.ARMS = ('MB', 'MX', 'MR', 'M2'); RA.OFFS = {k: RA.OFFS[k] for k in ('SINGLE', 'AVG4')}
nm = lambda x, s: f'T3__{x}__{R.CELL}__s{s}'
def seal(roots, mrseal, train_md5, out):
    os.path.exists(out) and R.stop('a seal exists'); R.md5(mrseal) == MRSEAL or R.stop('not the MR reading seal'); Z = json.load(open(mrseal)); W = dict(Z['weights'])
    for s in R.SEEDS:
        n = nm('M2', s); r = R.find(roots, n); r is None and R.stop(f'{n} missing: MR2 needs all four seeds')
        J = json.load(open(f'{r}/{n}.json')); c = ast.literal_eval(J['code']) if isinstance(J['code'], str) else J['code']
        (J['arm'], J['cell'], J['seed'], J['net']) == ('M2', R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms5.py') == train_md5 and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, code, split, length or dry differ')
        W[n] = J['weights']
    json.dump(dict(arms={a: sum(n.split('__')[1] == a for n in W) for a in R.ARMS}, weights=W, split=Z['split'], steps=Z['steps'], dry=False, mr_seal=MRSEAL, mix_seal=MIXSEAL, train3arms5=train_md5, when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('LIST_ec5', len(W), 'weights', R.md5(out))
def tags(L, S):
    pl, sc = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]); dec = np.isin(sc, R.DEC); out, J = [], {}
    G = lambda x, f, seeds=R.SEEDS: np.array([[f(S[nm(x, s)][i]) for i in range(len(L))] for s in seeds])
    ah = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
    def line(tag, val, sel):
        k = sel & np.isfinite(val).all(0)
        if k.sum() == 0 or len(set(pl[k])) < 3: out.append(f'{tag}: too few'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = ah(lo, hi); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places -> {w}'); return w
    it = lambda q: q[0] - q[1]; d = G('M2', it) - G('MX', it); w0 = line('DECIDER again: M2 - MX (ii) all faint letters', d, dec)
    ws = {s_: line(f'SPLIT: M2 - MX (ii), {s_} alone', d, sc == s_) for s_ in R.DEC}; opp = {'AHEAD': 'BEHIND', 'BEHIND': 'AHEAD'}
    split = any(w == opp.get(w0) for w in ws.values()) or set(ws.values()) >= {'AHEAD', 'BEHIND'}      # a scroll reads the opposite of the pooled word, or the two scrolls read opposite words
    for j, s in enumerate(R.SEEDS): line(f'SEED {s} alone: M2 - MX (ii)', d[j:j + 1], dec)
    loo = {s: line(f'LEAVE OUT seed {s}: M2 - MX (ii)', np.delete(d, j, 0), dec) for j, s in enumerate(R.SEEDS)}; seed_sens = any(w != w0 for w in loo.values())
    bare = G('M2', lambda q: q[1]) - G('MX', lambda q: q[1]); bw = line('BARE-FIRING: M2 - MX mean score on bare NEAR sites, (ii) letters', bare, dec); bf = bw == 'AHEAD'
    out.append(f'TAGS: SPLIT {split}; SEED-SENSITIVE {seed_sens}; BARE-FIRING {bf}' + ('; a TAGGED AHEAD goes to the judge before (112)' if w0 == 'AHEAD' and (split or seed_sens) else ''))
    J.update(SPLIT=bool(split), SEED_SENSITIVE=bool(seed_sens), BARE_FIRING=bool(bf)); return J, out
def read(a):
    (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or R.stop('no gpuq grant')
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('mr_seal') == MRSEAL and not Z['dry'] and Z['arms'].get('M2') == 4 or R.stop('not an MR2 seal of the MR reading seal'); R.md5(a.split) == Z['split'] or R.stop('other split'); R.md5(a.avg) == AVGSC or R.stop('not AVGREAD scores')
    F = json.loads(str(np.load(a.avg)['S'])); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True)
    re_ = [n for n in Z['weights'] if n.split('__')[1] != 'M2' and (a.integrity == 'all' or n.endswith('__s511'))]; new = [n for n in Z['weights'] if n.split('__')[1] == 'M2']
    Zs = dict(Z, weights={n: Z['weights'][n] for n in re_ + new}); S = RA.score3(a, P, L, Zs)
    dd = max(abs(x - y) for k in ('SINGLE', 'AVG4') for n in re_ for p, q in zip(F[k][n], S[k][n]) for x, y in zip([p[0], p[1]] + p[2], [q[0], q[1]] + q[2]))
    print(f'INTEGRITY: LARGEST DIFFERENCE FROM AVGREAD (SINGLE and AVG4, {len(re_)} re-scored weights, --integrity {a.integrity}): {dd:.3g}', flush=True); dd == 0 and len(re_) == (12 if a.integrity == 'all' else 3) or R.stop('MB / MX / MR differ from AVGREAD')
    for k in ('SINGLE', 'AVG4'):
        for n in Z['weights']:
            if n not in S[k]: S[k][n] = F[k][n]      # --integrity one: the 9 weights not re-scored come from AVGREAD's saved, integrity-checked scores
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), integrity=a.integrity, first_diff=dd)
    J, out = R.lines(L, S['SINGLE'], C); dec = J['lines'].get('M2 - MX (ii) all faint letters', {}); beats = dec.get('word') == 'AHEAD'
    Jt, ot = tags(L, S['SINGLE']); Ja, oa = R.lines(L, S['AVG4'], C)
    out.append(f"(112) DECIDER: M2 (MR2) - MX (ii) all faint letters -> {dec.get('word') or 'no word'}: MR2 {'BEATS' if beats else 'DOES NOT BEAT'} MX" + (" (TAGGED: to the judge before (112))" if beats and (Jt['SPLIT'] or Jt['SEED_SENSITIVE']) else f"; (112)'s bar {'is run' if beats else 'is not run'} for MR2"))
    out += ['TAGS (SINGLE, 95 %):'] + ot + ['BESIDE, NO WORD: the same lines on AVG4 scores (words there are not words):'] + oa
    J |= dict(tags=Jt, avg4=Ja, seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), read_mix=R.md5(R.__file__), read_avg=R.md5(RA.__file__), filed=a.filed_md5, integrity=a.integrity, first_diff=dd, mr2_beats_mx=beats)
    print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
def test():
    rng = np.random.default_rng(1); n = 300; pls = [f'p{i % 30}' for i in range(n)]; scs = ['PHerc0139' if i % 30 < 20 else 'PHerc0500P2' if i % 30 < 26 else 'PHerc0814' for i in range(n)]
    L = [dict(place=p, scroll=s, b=float(rng.normal()), bright=list(rng.random(3)), w=0) for p, s in zip(pls, scs)]; S = {}
    lift = dict(MB=.07, MX=.075, MR=.067, M2=.09)
    for x in R.ARMS:
        for s in R.SEEDS:
            S[nm(x, s)] = []
            for i in range(n): z = list(rng.random(3) * .3); S[nm(x, s)].append((float(np.mean(z) + lift[x] + rng.normal(0, .05)), float(np.mean(z)), z))
    J, out = R.lines(L, S, dict(test=n)); Jt, ot = tags(L, S); print('\n'.join(out + ot)); print('MADE-UP SCORES, NOT A RESULT')
if __name__ == '__main__':
    if sys.argv[1] == 'seal': seal(*sys.argv[2:6]); sys.exit()
    if sys.argv[1] == 'test': test(); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'avg', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True)
    p.add_argument('--device', default='mps', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--integrity', default='all', choices=['all', 'one']); a = p.parse_args(); read(a)
