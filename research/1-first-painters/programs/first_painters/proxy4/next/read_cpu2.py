"""THE JOINT CPU READING of the candidates H1 (HUG1s), FS (FLATS) and FM (FS-m), under (182) 15a08467 (one device, one run) and their pre-filed readings PF0_H1READ 19c35d52, PF0_FSREAD 49d1ef6f, PF0_FMREAD 1d2e8920.
read_cpu.py 7150371c's parts and integrity, made general over the candidates; read_mix.py cd485b4b's letters, statistics, lines and words and read_avg.py 36ad022f's score3, UNCHANGED (md5-checked).
  seal : JOINT_SEAL = MR_SEAL ad364454's 12 weights + each candidate's 4 seeds. Every candidate record must name its trainer (H1 train3arms6 20b2bc0d, FS train3arms7 532b5fff, FM train3arms8 86498d19),
         cell 0B, net HS, MIX_SEAL's split / steps, not dry, its weight md5, and every other code entry EQUAL to MX s511's record ((182) /255 lesson: same trainer stack and input-scaling dials).
  score: one part (sorted names i::n) on CPU, read once.   repro: one named weight scored again in its own process (CPU reproducibility, PF0_FMREAD); must be bitwise equal to its part's scores.
  read : merge (code / seal / device / exact cover, else STOP); repro equal, else STOP; (182)(b) integrity: MB / MX / MR alone INTACT (ii) and MX - MB (ii), value and both ends, SINGLE and AVG4,
         within 1e-3 of the same statistics from AVGREAD b897bae2, else STOP before any candidate line. Then read_mix.lines once on all arms (pairings: x - MB, x - MX, x - MR for each candidate;
         MR - MX), and for EACH candidate x: (112) DECIDER 'x - MX (ii) all faint letters -> AHEAD'; tags SPLIT / SEED-SENSITIVE / BARE-FIRING on x - MX (ii); AVG4 beside (no word).
         BESIDE, NO WORD: FM - FS (i) / (ii) ((183)); 'x - M2' (i) / (ii) from MR2's CPU reading scores if given (md5-pinned, device cpu); the (176)(g) count line.
         Rotation line ((182) 2): printed 'rotation line not computed' (a later separate step if CPU allows).

  read_cpu2 seal  CAND_ROOTS MR_SEAL MIX_ROOT_MX OUT_SEAL --cands H1,FS,FM
  read_cpu2 score PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --part I --of N --test rules F --test rules-md5 M
  read_cpu2 repro PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --name NAME --of N --test rules F --test rules-md5 M
  read_cpu2 read  PACK SPLIT3 SHARES SEAL AVG_SCORES PARTDIR OUT --of N --repro NAME --read-today K --read-names A,B --test rules F --test rules-md5 M [--m2 SCORES,MD5]"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b'); R.md5(RA.__file__) == '36ad022f73c659faab41b2c9f6cc1e96' or R.stop('read_avg.py is not 36ad022f')
MRSEAL, MIXSEAL, AVGSC, TOL = 'ad364454215175d9d1b622f1299731ac', 'd7b9dcc6999603ca6de99b123da1f530', 'b897bae26e296e3239eb8a64600f9df6', 1e-3
TRAIN = {'H1': ('train3arms6.py', '20b2bc0da5064f43452936724876a5cc'), 'FS': ('train3arms7.py', '532b5fffb1969b5448b290776d38bbfb'), 'FM': ('train3arms8.py', '86498d196a2d9889dc2c54204fdcf5eb')}
CANDS, REFS = tuple(TRAIN), ('MB', 'MX', 'MR')
src = inspect.getsource(R.lines); old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; src.count(old) == 1 or R.stop('lines() differs')
exec(src.replace(old, "[(x, 'MX') for x in ('MR', 'H1', 'FS', 'FM') if x in arms] + [(x, 'MR') for x in ('H1', 'FS', 'FM') if x in arms and 'MR' in arms]"), R.__dict__)
R.ARMS = REFS + CANDS; RA.OFFS = {k: RA.OFFS[k] for k in ('SINGLE', 'AVG4')}
ME = lambda: R.md5(os.path.abspath(__file__)); nm = lambda x, s: f'T3__{x}__{R.CELL}__s{s}'
# every train3arms5-8 copy records its OWN md5 under the fixed label 'train3arms5.py' (its code() line); the md5 names the file (H1 20b2bc0d = train3arms6, FS 532b5fff = train3arms7, FM 86498d19 = train3arms8)
rec = lambda r, n: (lambda J: (J, ast.literal_eval(J['code']) if isinstance(J['code'], str) else J['code']))(json.load(open(f'{r}/{n}.json')))
def seal(a):
    os.path.exists(a.out_seal) and R.stop('a seal exists'); R.md5(a.mrseal) == MRSEAL or R.stop('not the MR reading seal'); Z = json.load(open(a.mrseal)); W = dict(Z['weights'])
    cands = a.cands.split(','); set(cands) <= set(CANDS) and len(set(cands)) == len(cands) or R.stop('unknown candidates')
    JX, cx = rec(a.mixroot, nm('MX', 511)); base = {k: v for k, v in cx.items() if not k.startswith('train3arms')}
    for x in cands:
        for s in R.SEEDS:
            n = nm(x, s); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing: {x} needs all four seeds'); J, c = rec(r, n)
            (J['arm'], J['cell'], J['seed'], J['net']) == (x, R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms5.py') == TRAIN[x][1] and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, trainer, split, length or dry differ')
            all(c.get(k) == v for k, v in base.items()) or R.stop(f'{n}: a shared code / dial md5 differs from MX s511 ((182) /255)'); W[n] = J['weights']
    json.dump(dict(arms={q: sum(n.split('__')[1] == q for n in W) for q in R.ARMS}, weights=W, split=Z['split'], steps=Z['steps'], dry=False, mr_seal=MRSEAL, mix_seal=MIXSEAL, cands=cands, train={x: TRAIN[x] for x in cands}, shared=base, when=time.strftime('%F %T')), open(a.out_seal, 'w'), indent=1)
    print('LIST_ec5', len(W), 'weights', R.md5(a.out_seal))
def common(a):
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('mr_seal') == MRSEAL and not Z['dry'] and all(Z['arms'].get(x) == 4 for x in REFS + tuple(Z['cands'])) and len(Z['weights']) == 12 + 4 * len(Z['cands']) or R.stop('not a joint seal of the MR reading seal')
    R.md5(a.split) == Z['split'] or R.stop('other split'); 1 <= a.of <= 8 or R.stop('1..8 parts'); return Z
def score(a, mine, f):
    os.path.exists(f) and R.stop('scored once already'); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, '|', os.path.basename(f), ':', mine, flush=True); a.device = 'cpu'; Z = json.load(open(a.seal))
    S = RA.score3(a, P, L, dict(Z, weights={n: Z['weights'][n] for n in mine})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps(mine), seal=R.md5(a.seal), code=ME(), device='cpu', threads=torch.get_num_threads(), when=time.strftime('%F %T')); print('PART WRITTEN', f, flush=True)
def tags(L, S, x):
    pl, sc = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]); dec = np.isin(sc, R.DEC); out, J = [], {}
    G = lambda y, f, seeds=R.SEEDS: np.array([[f(S[nm(y, s)][i]) for i in range(len(L))] for s in seeds])
    ah = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
    def line(tag, val, sel):
        k = sel & np.isfinite(val).all(0)
        if k.sum() == 0 or len(set(pl[k])) < 3: out.append(f'{tag}: too few'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = ah(lo, hi); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places -> {w}'); return w
    it = lambda q: q[0] - q[1]; d = G(x, it) - G('MX', it); w0 = line(f'DECIDER again: {x} - MX (ii) all faint letters', d, dec)
    ws = {s_: line(f'SPLIT: {x} - MX (ii), {s_} alone', d, sc == s_) for s_ in R.DEC}; opp = {'AHEAD': 'BEHIND', 'BEHIND': 'AHEAD'}
    split = any(w == opp.get(w0) for w in ws.values()) or set(ws.values()) >= {'AHEAD', 'BEHIND'}
    for j, s in enumerate(R.SEEDS): line(f'SEED {s} alone: {x} - MX (ii)', d[j:j + 1], dec)
    loo = {s: line(f'LEAVE OUT seed {s}: {x} - MX (ii)', np.delete(d, j, 0), dec) for j, s in enumerate(R.SEEDS)}; seed_sens = any(w != w0 for w in loo.values())
    bare = G(x, lambda q: q[1]) - G('MX', lambda q: q[1]); bw = line(f'BARE-FIRING: {x} - MX mean score on bare NEAR sites, (ii) letters', bare, dec); bf = bw == 'AHEAD'
    out.append(f'TAGS {x}: SPLIT {split}; SEED-SENSITIVE {seed_sens}; BARE-FIRING {bf}' + ('; a TAGGED AHEAD goes to the judge before (112)' if w0 == 'AHEAD' and (split or seed_sens) else ''))
    J.update(SPLIT=bool(split), SEED_SENSITIVE=bool(seed_sens), BARE_FIRING=bool(bf)); return J, out
def beside(L, S, x, y, tag):
    pl, sc, b = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]), np.array([e['b'] for e in L]); dec = np.isin(sc, R.DEC); it = lambda q: q[0] - q[1]; out, J = [], {}
    d = np.array([[it(S[nm(x, s)][i]) - it(S[nm(y, s)][i]) for i in range(len(L))] for s in R.SEEDS])
    for t, sel in ((f'{x} - {y} (i) non-bright letters, no word', dec & (b <= 0)), (f'{x} - {y} (ii) all faint letters, no word', dec)):
        k = sel & np.isfinite(d).all(0); v, lo, hi, n = R.est(d[:, k], pl[k]); J[t] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'BESIDE {tag}: {t}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places')
    return J, out
def read(a):
    Z = common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); R.md5(a.avg) == AVGSC or R.stop('not AVGREAD scores')
    S, seen, parts = {k: {} for k in RA.OFFS}, [], []
    for i in range(a.of):
        f = f'{a.partdir}/part_{i}of{a.of}.npz'; os.path.exists(f) or R.stop(f'part {i} missing'); Q = np.load(f)
        str(Q['code']) == ME() and str(Q['seal']) == R.md5(a.seal) and str(Q['device']) == 'cpu' or R.stop(f'part {i}: code, seal or device differ')
        nm_ = json.loads(str(Q['names'])); nm_ == sorted(Z['weights'])[i::a.of] or R.stop(f'part {i}: not its share'); seen += nm_; Sq = json.loads(str(Q['S'])); parts.append((f, R.md5(f)))
        for k in S: S[k] |= {n: Sq[k][n] for n in nm_}
    sorted(seen) == sorted(Z['weights']) or R.stop('parts do not cover the weights exactly once')
    fr = f'{a.partdir}/repro_{a.repro}.npz'; os.path.exists(fr) or R.stop('the CPU reproducibility file is missing'); Q = np.load(fr); str(Q['code']) == ME() and str(Q['device']) == 'cpu' and json.loads(str(Q['names'])) == [a.repro] or R.stop('repro: code, device or name differ')
    Sr = json.loads(str(Q['S'])); rep = all(Sr[k][a.repro] == S[k][a.repro] for k in S); print(f'CPU REPRODUCIBILITY: {a.repro} scored twice in separate processes: ' + ('BITWISE EQUAL' if rep else 'DIFFERENT'), flush=True); rep or R.stop('CPU scores do not reproduce')
    F = json.loads(str(np.load(a.avg)['S'])); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); print('PARTS:', parts, flush=True)
    ref = [n for n in Z['weights'] if n.split('__')[1] in REFS]; worst, out_i = 0.0, []; keys = [f'{x} alone INTACT (ii)' for x in REFS] + ['MX - MB (ii) all faint letters']
    for k in ('SINGLE', 'AVG4'):
        sc, sf = (R.lines(L, {n: Q_[k][n] for n in ref}, C)[0]['lines'] for Q_ in (S, F))
        for t in keys:
            c, f_ = sc.get(t), sf.get(t); (c and f_) or R.stop(f'{k} {t}: no statistic'); d = max(abs(c[q] - f_[q]) for q in ('value', 'lo', 'hi')); worst = max(worst, d)
            out_i.append(f'INTEGRITY {k} {t}: CPU {c["value"]:+.4f} [{c["lo"]:+.4f}, {c["hi"]:+.4f}] | AVGREAD (MPS) {f_["value"]:+.4f} [{f_["lo"]:+.4f}, {f_["hi"]:+.4f}] | largest difference {d:.2g}')
        for n in ref:
            pl_ = [abs((p[0] - p[1]) - (q[0] - q[1])) for p, q in zip(S[k][n], F[k][n]) if p is not None and q is not None]
            out_i.append(f'  beside, no gate: {k} {n}: largest per-letter INTACT difference CPU vs AVGREAD {max(pl_):.3g} ({sum(x > TOL for x in pl_)} of {len(pl_)} letters above {TOL:g})')
    print('\n'.join(out_i), flush=True); ok = worst <= TOL
    print(f'INTEGRITY (182)(b): LARGEST STATISTIC DIFFERENCE CPU vs AVGREAD (SINGLE and AVG4; MB / MX / MR alone INTACT (ii), MX - MB (ii); value and interval ends): {worst:.3g}; tolerance {TOL:g} -> ' + ('WITHIN' if ok else 'OUTSIDE'), flush=True)
    ok or R.stop('(182)(c): CPU statistics are outside 1e-3 of AVGREAD; MRREAD / AVGREAD are re-read on CPU before their words are quoted again')
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=R.md5(a.seal), code=ME(), device='cpu', parts=json.dumps(parts), integrity_worst=worst)
    J, out = R.lines(L, S['SINGLE'], C); Ja, oa = R.lines(L, S['AVG4'], C); JT, dec_ = {}, {}
    for x in Z['cands']:
        dl = J['lines'].get(f'{x} - MX (ii) all faint letters', {}); bt = dl.get('word') == 'AHEAD'; Jt, ot = tags(L, S['SINGLE'], x); JT[x] = Jt; dec_[x] = bt
        out.append(f"(112) DECIDER {x}: {x} - MX (ii) all faint letters -> {dl.get('word') or 'no word'}: {x} {'BEATS' if bt else 'DOES NOT BEAT'} MX" + (" (TAGGED: to the judge before (112))" if bt and (Jt['SPLIT'] or Jt['SEED_SENSITIVE']) else f"; (112)'s bar {'is run' if bt else 'is not run'} for {x}"))
        out += [f'TAGS {x} (SINGLE, 95 %):'] + ot
    JB = {}
    if 'FM' in Z['cands'] and 'FS' in Z['cands']: jb, ob = beside(L, S['SINGLE'], 'FM', 'FS', '(183) partial texture'); JB['FM - FS'] = jb; out += ob
    if a.m2:
        f2, m2 = a.m2.split(','); R.md5(f2) == m2 or R.stop('MR2 CPU scores not at the md5 given'); Q2 = np.load(f2); str(Q2['device']) == 'cpu' or R.stop('MR2 scores are not CPU scores'); S2 = json.loads(str(Q2['S']))['SINGLE']
        for x in Z['cands']: jb, ob = beside(L, S['SINGLE'] | {nm('M2', s): S2[nm('M2', s)] for s in R.SEEDS}, x, 'M2', 'candidate read before (from MR2 CPU reading ' + m2[:8] + ')'); JB[f'{x} - M2'] = jb; out += ob
    else: out.append('BESIDE: M2 not given')
    out.append('ROTATION ((182) 2): rotation line not computed'); out.append(f'(176)(g): paint candidates read against this bench today: {a.read_today} ({a.read_names}); an AHEAD here is a (112) candidate, not a result')
    out += ['BESIDE, NO WORD: the same lines on AVG4 scores (words there are not words):'] + oa
    J |= dict(tags=JT, avg4=Ja, beside=JB, seal=R.md5(a.seal), code=ME(), read_mix=R.md5(R.__file__), read_avg=R.md5(RA.__file__), filed=a.filed_md5, device='cpu', parts=parts, repro=a.repro, integrity_worst=worst, integrity_lines=out_i, beats_mx=dec_, read_today=a.read_today, read_names=a.read_names)
    print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd')
    if c == 'seal': [p.add_argument(x) for x in ('roots', 'mrseal', 'mixroot', 'out_seal')]; p.add_argument('--cands', required=True); seal(p.parse_args()); sys.exit()
    [p.add_argument(x) for x in (('pack', 'split', 'shares', 'roots', 'seal', 'partdir') if c in ('score', 'repro') else ('pack', 'split', 'shares', 'seal', 'avg', 'partdir', 'out'))]
    p.add_argument('--part', type=int, default=-1); p.add_argument('--of', type=int, required=True); p.add_argument('--name'); p.add_argument('--repro'); p.add_argument('--m2')
    p.add_argument('--read-today', type=int); p.add_argument('--read-names'); p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); a = p.parse_args()
    if c == 'score': Z = common(a); 0 <= a.part < a.of or R.stop('part out of range'); score(a, sorted(Z['weights'])[a.part::a.of], f'{a.partdir}/part_{a.part}of{a.of}.npz')
    elif c == 'repro': Z = common(a); a.name in Z['weights'] or R.stop('not a sealed weight'); score(a, [a.name], f'{a.partdir}/repro_{a.name}.npz')
    elif c == 'read': a.repro and a.read_today and a.read_names or R.stop('--repro, --read-today and --read-names are required'); read(a)
    else: R.stop('seal | score | repro | read')
