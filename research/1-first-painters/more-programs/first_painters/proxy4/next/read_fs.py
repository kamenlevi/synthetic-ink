"""THE FS (FLATS) READING (PF0_FSREAD, filed before any FS weight exists; the test rulesab466a under (176) REAL TESTS FIRST). read_h1.py a6ddab2d (the checker CHECKED) with the arm FS in place of H1
(train3arms7 in the seal's record check) and its single MR2 reference generalised to ANY candidates read before today ((176)(e) / (f)): each --ref ARM,SEAL,SEAL_MD5,SCORES,SCORES_MD5
(M2 from MR2READ, H1 from H1READ) enters as a REFERENCE arm: its weights re-scored, equal to that reading's saved scores exactly (SINGLE and AVG4), else STOP; 'FS - ARM' (i) / (ii) printed beside with NO word.
A reference arm is never in R.ARMS, so read_mix.lines, every word, the decider and the tags are untouched. A candidate not given prints '<ARM> not read'. FS - MR is one of read_mix.lines' own pairings (MR is in R.ARMS).
Every other rule as read_mr2: read_mix cd485b4b unchanged; SINGLE decides, AVG4 beside; integrity of MB / MX / MR against AVGREAD_scores b897bae2; decider 'FS - MX (ii) -> AHEAD'; SPLIT / SEED-SENSITIVE / BARE-FIRING tags.
  read_fs seal  ROOT[,ROOT..] MR_SEAL TRAIN_MD5 OUT.json
  read_fs read  PACK SPLIT3 SHARES ROOTS FS_SEAL AVG_SCORES OUT --test rules F --test rules-md5 M --device D [--go F] [--integrity all|one] --read-today N --read-names A,B,.. [--ref ARM,SEAL,SEAL_MD5,SCORES,SCORES_MD5 ..]
  read_fs test  (made-up scores through the lines and tags; not a result)"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b'); R.md5(RA.__file__) == '36ad022f73c659faab41b2c9f6cc1e96' or R.stop('read_avg.py is not 36ad022f')
MRSEAL, MIXSEAL, AVGSC = 'ad364454215175d9d1b622f1299731ac', 'd7b9dcc6999603ca6de99b123da1f530', 'b897bae26e296e3239eb8a64600f9df6'
src = inspect.getsource(R.lines); old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; src.count(old) == 1 or R.stop('lines() differs')
exec(src.replace(old, "[(x, 'MX') for x in ('MR', 'FS') if x in arms] + [(x, 'MR') for x in ('FS',) if x in arms and 'MR' in arms]"), R.__dict__)
R.ARMS = ('MB', 'MX', 'MR', 'FS'); RA.OFFS = {k: RA.OFFS[k] for k in ('SINGLE', 'AVG4')}
nm = lambda x, s: f'T3__{x}__{R.CELL}__s{s}'
def seal(roots, mrseal, train_md5, out):
    os.path.exists(out) and R.stop('a seal exists'); R.md5(mrseal) == MRSEAL or R.stop('not the MR reading seal'); Z = json.load(open(mrseal)); W = dict(Z['weights'])
    for s in R.SEEDS:
        n = nm('FS', s); r = R.find(roots, n); r is None and R.stop(f'{n} missing: FS needs all four seeds')
        J = json.load(open(f'{r}/{n}.json')); c = ast.literal_eval(J['code']) if isinstance(J['code'], str) else J['code']
        (J['arm'], J['cell'], J['seed'], J['net']) == ('FS', R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms7.py') == train_md5 and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, code, split, length or dry differ')
        W[n] = J['weights']
    json.dump(dict(arms={a: sum(n.split('__')[1] == a for n in W) for a in R.ARMS}, weights=W, split=Z['split'], steps=Z['steps'], dry=False, mr_seal=MRSEAL, mix_seal=MIXSEAL, train3arms7=train_md5, when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('LIST_ec5', len(W), 'weights', R.md5(out))
def tags(L, S):
    pl, sc = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]); dec = np.isin(sc, R.DEC); out, J = [], {}
    G = lambda x, f, seeds=R.SEEDS: np.array([[f(S[nm(x, s)][i]) for i in range(len(L))] for s in seeds])
    ah = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
    def line(tag, val, sel):
        k = sel & np.isfinite(val).all(0)
        if k.sum() == 0 or len(set(pl[k])) < 3: out.append(f'{tag}: too few'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = ah(lo, hi); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places -> {w}'); return w
    it = lambda q: q[0] - q[1]; d = G('FS', it) - G('MX', it); w0 = line('DECIDER again: FS - MX (ii) all faint letters', d, dec)
    ws = {s_: line(f'SPLIT: FS - MX (ii), {s_} alone', d, sc == s_) for s_ in R.DEC}; opp = {'AHEAD': 'BEHIND', 'BEHIND': 'AHEAD'}
    split = any(w == opp.get(w0) for w in ws.values()) or set(ws.values()) >= {'AHEAD', 'BEHIND'}      # a scroll reads the opposite of the pooled word, or the two scrolls read opposite words
    for j, s in enumerate(R.SEEDS): line(f'SEED {s} alone: FS - MX (ii)', d[j:j + 1], dec)
    loo = {s: line(f'LEAVE OUT seed {s}: FS - MX (ii)', np.delete(d, j, 0), dec) for j, s in enumerate(R.SEEDS)}; seed_sens = any(w != w0 for w in loo.values())
    bare = G('FS', lambda q: q[1]) - G('MX', lambda q: q[1]); bw = line('BARE-FIRING: FS - MX mean score on bare NEAR sites, (ii) letters', bare, dec); bf = bw == 'AHEAD'
    out.append(f'TAGS: SPLIT {split}; SEED-SENSITIVE {seed_sens}; BARE-FIRING {bf}' + ('; a TAGGED AHEAD goes to the judge before (112)' if w0 == 'AHEAD' and (split or seed_sens) else ''))
    J.update(SPLIT=bool(split), SEED_SENSITIVE=bool(seed_sens), BARE_FIRING=bool(bf)); return J, out
def vs_ref(L, S, x):
    """'FS - x' (i) non-bright / (ii) all faint letters, read_mix.est at 95 %, NO word; '<x> not read' when x's four seeds are absent"""
    if not all(nm(x, s) in S for s in R.SEEDS): return None, [f'{x} not read']
    pl, sc, b = (np.array([e[k] for e in L]) for k in ('place', 'scroll', 'b')); dec = np.isin(sc, R.DEC); out, J = [], {}
    d = np.array([[S[nm('FS', s)][i][0] - S[nm('FS', s)][i][1] - S[nm(x, s)][i][0] + S[nm(x, s)][i][1] for i in range(len(L))] for s in R.SEEDS])
    for tag, sel in ((f'FS - {x} (i) non-bright letters, no word', dec & (b <= 0)), (f'FS - {x} (ii) all faint letters, no word', dec)):
        k = sel & np.isfinite(d).all(0)
        if k.sum() == 0 or len(set(pl[k])) < 3: out.append(f'{tag}: too few'); J[tag] = None; continue
        v, lo, hi, n = R.est(d[:, k], pl[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.3f} [{lo:+.3f}, {hi:+.3f}], {int(k.sum())} letters on {n} places')
    return J, out
REFS = ('M2', 'H1')
def read(a):
    (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or R.stop('no gpuq grant')
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('mr_seal') == MRSEAL and not Z['dry'] and Z['arms'].get('FS') == 4 or R.stop('not an FS seal of the MR reading seal'); R.md5(a.split) == Z['split'] or R.stop('other split'); R.md5(a.avg) == AVGSC or R.stop('not AVGREAD scores')
    F = json.loads(str(np.load(a.avg)['S'])); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True)
    re_ = [n for n in Z['weights'] if n.split('__')[1] != 'FS' and (a.integrity == 'all' or n.endswith('__s511'))]; new = [n for n in Z['weights'] if n.split('__')[1] == 'FS']
    rw, FR = {}, {}
    for spec in a.ref or []:
        x, sl, slm, sc_, scm = spec.split(','); x in REFS or R.stop(f'unknown reference arm {x}'); R.md5(sl) == slm and R.md5(sc_) == scm or R.stop(f'{x}: seal / scores not at the md5s given')
        Z2 = json.load(open(sl)); Z2.get('mr_seal') == MRSEAL and Z2['arms'].get(x) == 4 and not Z2['dry'] and Z2['split'] == Z['split'] or R.stop(f'not a {x} seal of the MR reading seal')
        FR[x] = json.loads(str(np.load(sc_)['S'])); rw |= {n: v for n, v in Z2['weights'].items() if n.split('__')[1] == x and (a.integrity == 'all' or n.endswith('__s511'))}
    Zs = dict(Z, weights={**{n: Z['weights'][n] for n in re_ + new}, **rw}); S = RA.score3(a, P, L, Zs)
    for x in FR:
        nx = [n for n in rw if n.split('__')[1] == x]; d2 = max(abs(u - v) for k in ('SINGLE', 'AVG4') for n in nx for p, q in zip(FR[x][k][n], S[k][n]) for u, v in zip([p[0], p[1]] + p[2], [q[0], q[1]] + q[2]))
        print(f'INTEGRITY {x}: LARGEST DIFFERENCE FROM ITS READING (SINGLE and AVG4, {len(nx)} re-scored weights): {d2:.3g}', flush=True); d2 == 0 and len(nx) == (4 if a.integrity == 'all' else 1) or R.stop(f'{x} differs from its reading')
        for k in ('SINGLE', 'AVG4'):
            for s in R.SEEDS:
                if nm(x, s) not in S[k]: S[k][nm(x, s)] = FR[x][k][nm(x, s)]
    dd = max(abs(x - y) for k in ('SINGLE', 'AVG4') for n in re_ for p, q in zip(F[k][n], S[k][n]) for x, y in zip([p[0], p[1]] + p[2], [q[0], q[1]] + q[2]))
    print(f'INTEGRITY: LARGEST DIFFERENCE FROM AVGREAD (SINGLE and AVG4, {len(re_)} re-scored weights, --integrity {a.integrity}): {dd:.3g}', flush=True); dd == 0 and len(re_) == (12 if a.integrity == 'all' else 3) or R.stop('MB / MX / MR differ from AVGREAD')
    for k in ('SINGLE', 'AVG4'):
        for n in Z['weights']:
            if n not in S[k]: S[k][n] = F[k][n]      # --integrity one: the 9 weights not re-scored come from AVGREAD's saved, integrity-checked scores
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), integrity=a.integrity, first_diff=dd)
    J, out = R.lines(L, S['SINGLE'], C); dec = J['lines'].get('FS - MX (ii) all faint letters', {}); beats = dec.get('word') == 'AHEAD'
    Jt, ot = tags(L, S['SINGLE']); Ja, oa = R.lines(L, S['AVG4'], C); VR = {x: vs_ref(L, S['SINGLE'], x) for x in REFS}; Jm = {x: v[0] for x, v in VR.items()}; om = sum((v[1] for v in VR.values()), [])
    out.append(f"(112) DECIDER: FS (FLATS) - MX (ii) all faint letters -> {dec.get('word') or 'no word'}: FLATS {'BEATS' if beats else 'DOES NOT BEAT'} MX" + (" (TAGGED: to the judge before (112))" if beats and (Jt['SPLIT'] or Jt['SEED_SENSITIVE']) else f"; (112)'s bar {'is run' if beats else 'is not run'} for FLATS"))
    out.append(f'(176)(g): paint candidates read against this bench today, this one included: {a.read_today} ({a.read_names}); an AHEAD is a (112) CANDIDATE, not a result')
    out += ['BESIDE, NO WORD ((176)(f)): FS against the candidates read before it today:'] + om
    out += ['TAGS (SINGLE, 95 %):'] + ot + ['BESIDE, NO WORD: the same lines on AVG4 scores (words there are not words):'] + oa
    J |= dict(tags=Jt, avg4=Ja, vs_ref=Jm, seal=R.md5(a.seal), code=R.md5(os.path.abspath(__file__)), read_mix=R.md5(R.__file__), read_avg=R.md5(RA.__file__), filed=a.filed_md5, integrity=a.integrity, read_today=a.read_today, read_names=a.read_names, first_diff=dd, fs_beats_mx=beats)
    print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
def test():
    rng = np.random.default_rng(1); n = 300; pls = [f'p{i % 30}' for i in range(n)]; scs = ['PHerc0139' if i % 30 < 20 else 'PHerc0500P2' if i % 30 < 26 else 'PHerc0814' for i in range(n)]
    L = [dict(place=p, scroll=s, b=float(rng.normal()), bright=list(rng.random(3)), w=0) for p, s in zip(pls, scs)]; S = {}
    lift = dict(MB=.07, MX=.075, MR=.067, FS=.09)
    for x in R.ARMS:
        for s in R.SEEDS:
            S[nm(x, s)] = []
            for i in range(n): z = list(rng.random(3) * .3); S[nm(x, s)].append((float(np.mean(z) + lift[x] + rng.normal(0, .05)), float(np.mean(z)), z))
    J, out = R.lines(L, S, dict(test=n)); Jt, ot = tags(L, S); _, o0 = vs_ref(L, S, 'M2')
    for s in R.SEEDS: S[nm('M2', s)] = [(q[0] - .01, q[1], q[2]) for q in S[nm('FS', s)]]; S[nm('H1', s)] = [(q[0] - .02, q[1], q[2]) for q in S[nm('FS', s)]]
    _, o1 = vs_ref(L, S, 'M2'); o1 += vs_ref(L, S, 'H1')[1]; print('\n'.join(out + ot + o0 + o1)); print('MADE-UP SCORES, NOT A RESULT')
if __name__ == '__main__':
    if sys.argv[1] == 'seal': seal(*sys.argv[2:6]); sys.exit()
    if sys.argv[1] == 'test': test(); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'avg', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True)
    p.add_argument('--device', default='mps', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--integrity', default='all', choices=['all', 'one']); p.add_argument('--read-today', type=int, required=True); p.add_argument('--read-names', required=True); p.add_argument('--ref', action='append'); a = p.parse_args(); read(a)
