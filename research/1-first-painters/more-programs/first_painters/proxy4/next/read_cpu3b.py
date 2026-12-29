"""read_cpu3b = read_cpu3 328da235 with the EARLY SEAL of (187)(a): the seal pins JOINT_SEAL 8bbb0865 only; the JOINTCPU scores md5 is checked at the READ step (--joint-md5). Nothing else changes.
THE FE READING, FAST FORM (PF0_FEREAD 241a1482 + PF0_FEREAD_BPRIME cb656999; the test rulesfa35, (186) 1fb64ed0, (182) / (184)). Used ONLY if post_joint's (184)(b) line printed exactly 0;
otherwise the FULL form runs (read_cpu2 with FE). read_mix cd485b4b / read_avg 36ad022f unchanged (md5-asserted); read_cpu2 f68e1e7c's score / tags / beside reused unchanged (md5-asserted).
  seal : FE_SEAL = FE's 4 seeds (records: arm FE / 0B / HS / weight md5 / MIX_SEAL split + steps / not dry; train3arms11 d4d7d2b9 under the 'train3arms5.py' label; every other code / dial entry
         EQUAL to MX s511's) + MX s511 (from JOINT_SEAL, md5-pinned), with JOINT_SEAL's and JOINTCPU_scores' md5s.
  score: one part of FE_SEAL's 5 weights on CPU (read once); repro: FE s511 again in its own process.
  read : merge (code / seal / cpu / exact cover); repro BITWISE EQUAL else STOP; MX s511 CPU scores BITWISE EQUAL to JOINTCPU's (SINGLE and AVG4) else STOP ('run the FULL form');
         then the scores are JOINTCPU's MB / MX / MR (+ H1 / FS / FM for beside lines) with FE's added; (182)(b)'s statistics are printed for the record (they are JOINTCPU's).
         Lines: read_mix.lines on MB / MX / MR / FE (pairings FE - MB, FE - MX, FE - MR, MR - MX); (112) DECIDER 'FE - MX (ii) all faint letters -> AHEAD'; tags on FE - MX (ii); AVG4 beside.
         BESIDE, NO WORD: FE - FM (REAL's fall-off from K at REAL's level vs MX's wide flat band at the same deep level: edge AND ~60 % less total), FE - FS, FE - H1 (JOINTCPU), FE - M2 (MR2CPU,
         only if (184)(b) allowed it); (176)(g) count 6; 'rotation line not computed'; (185) 2's one-candidate pick printed across the joint run and FE.

  read_cpu3b seal  FE_ROOTS MIX_ROOT_MX JOINT_SEAL OUT_SEAL
  read_cpu3 score PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --part I --of N --test rules F --test rules-md5 M
  read_cpu3 repro PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --name NAME --of N --test rules F --test rules-md5 M
  read_cpu3 read  PACK SPLIT3 SHARES SEAL PARTDIR OUT --of N --repro NAME --joint-json JOINTCPU.json --joint-md5 MD5 --m2 SCORES,MD5|- --test rules F --test rules-md5 M"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b'); SRC = inspect.getsource(R.lines)
import read_cpu2 as C2; R.md5(os.path.join(H, 'read_cpu2.py')) == 'f68e1e7c633fc3a24e16cba7a87b28f7' or R.stop('read_cpu2.py is not f68e1e7c')
old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; SRC.count(old) == 1 or R.stop('lines() differs')
exec(SRC.replace(old, "[(x, 'MX') for x in ('MR', 'FE') if x in arms] + [(x, 'MR') for x in ('FE',) if x in arms and 'MR' in arms]"), R.__dict__)
R.ARMS = ('MB', 'MX', 'MR', 'FE'); TRAIN_FE = 'd4d7d2b9e2077f847cca05e7dde03d25'; JSEAL = '8bbb08658d05f557a4ade696775b9b8c'; MXN = 'T3__MX__0B__s511'
ME = lambda: R.md5(os.path.abspath(__file__)); nm = C2.nm
def seal(a):
    os.path.exists(a.out_seal) and R.stop('a seal exists'); R.md5(a.jseal) == JSEAL or R.stop('not JOINT_SEAL 8bbb0865')
    Z = json.load(open(a.jseal)); JX, cx = C2.rec(a.mixroot, MXN); base = {k: v for k, v in cx.items() if not k.startswith('train3arms')}; W = {MXN: Z['weights'][MXN]}
    for s in R.SEEDS:
        n = nm('FE', s); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing: FE needs all four seeds'); J, c = C2.rec(r, n)
        (J['arm'], J['cell'], J['seed'], J['net']) == ('FE', R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms5.py') == TRAIN_FE and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, trainer, split, length or dry differ')
        all(c.get(k) == v for k, v in base.items()) or R.stop(f'{n}: a shared code / dial md5 differs from MX s511 ((182) /255)'); W[n] = J['weights']
    json.dump(dict(arms={'MX': 1, 'FE': 4}, weights=W, split=Z['split'], steps=Z['steps'], dry=False, mr_seal=C2.MRSEAL, mix_seal=C2.MIXSEAL, cands=['FE'], train={'FE': ('train3arms11.py', TRAIN_FE)}, joint_seal=JSEAL, joint_scores='checked at read', shared=base, when=time.strftime('%F %T')), open(a.out_seal, 'w'), indent=1)
    print('LIST_ec5', len(W), 'weights', R.md5(a.out_seal))
def common(a):
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('joint_seal') == JSEAL and Z['arms'] == {'MX': 1, 'FE': 4} and len(Z['weights']) == 5 and not Z['dry'] or R.stop('not an FE fast-form seal'); R.md5(a.split) == Z['split'] or R.stop('other split'); 1 <= a.of <= 5 or R.stop('1..5 parts'); return Z
def read(a):
    Z = common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already')
    Sf, seen, parts = {k: {} for k in RA.OFFS}, [], []
    for i in range(a.of):
        f = f'{a.partdir}/part_{i}of{a.of}.npz'; os.path.exists(f) or R.stop(f'part {i} missing'); Q = np.load(f)
        str(Q['code']) == ME() and str(Q['seal']) == R.md5(a.seal) and str(Q['device']) == 'cpu' or R.stop(f'part {i}: code, seal or device differ')
        nm_ = json.loads(str(Q['names'])); nm_ == sorted(Z['weights'])[i::a.of] or R.stop(f'part {i}: not its share'); seen += nm_; Sq = json.loads(str(Q['S'])); parts.append((f, R.md5(f)))
        for k in Sf: Sf[k] |= {n: Sq[k][n] for n in nm_}
    sorted(seen) == sorted(Z['weights']) or R.stop('parts do not cover the 5 weights exactly once')
    fr = f'{a.partdir}/repro_{a.repro}.npz'; os.path.exists(fr) or R.stop('the CPU reproducibility file is missing'); Q = np.load(fr); str(Q['code']) == ME() and str(Q['device']) == 'cpu' and json.loads(str(Q['names'])) == [a.repro] or R.stop('repro: code, device or name differ')
    Sr = json.loads(str(Q['S'])); rep = all(Sr[k][a.repro] == Sf[k][a.repro] for k in Sf); print(f'CPU REPRODUCIBILITY: {a.repro} scored twice in separate processes: ' + ('BITWISE EQUAL' if rep else 'DIFFERENT'), flush=True); rep or R.stop('CPU scores do not reproduce')
    jf = os.path.join(os.path.dirname(os.path.abspath(a.seal)), 'JOINTCPU_scores.npz'); R.md5(jf) == a.joint_md5 or R.stop('JOINTCPU scores not at the md5 given'); QJ = np.load(jf); str(QJ['device']) == 'cpu' or R.stop('JOINTCPU not CPU'); SJ = json.loads(str(QJ['S']))
    mxe = all(Sf[k][MXN] == SJ[k][MXN] for k in Sf); print(f'FAST-FORM ANCHOR: {MXN} scored now vs JOINTCPU: ' + ('BITWISE EQUAL' if mxe else 'DIFFERENT'), flush=True); mxe or R.stop('MX s511 differs from JOINTCPU: run the FULL form')
    S = {k: {n: v for n, v in SJ[k].items()} | {n: Sf[k][n] for n in Sf[k] if n.split('__')[1] == 'FE'} for k in Sf}; P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); print('PARTS:', parts, flush=True)
    JJ = json.load(open(a.joint_json)); print(f"(182)(b) INTEGRITY, for the record (the reference scores are JOINTCPU's): largest statistic difference vs AVGREAD {JJ['integrity_worst']:.3g}", flush=True)
    np.savez(a.out + '_scores.npz', S=json.dumps({k: {n: S[k][n] for n in S[k] if n.split('__')[1] in ('MB', 'MX', 'MR', 'FE')} for k in S}), seal=R.md5(a.seal), code=ME(), device='cpu', parts=json.dumps(parts), joint_scores=a.joint_md5)
    core = lambda k: {n: S[k][n] for n in S[k] if n.split('__')[1] in R.ARMS}
    J, out = R.lines(L, core('SINGLE'), C); Ja, oa = R.lines(L, core('AVG4'), C); dl = J['lines'].get('FE - MX (ii) all faint letters', {}); bt = dl.get('word') == 'AHEAD'; Jt, ot = C2.tags(L, S['SINGLE'], 'FE')
    out.append(f"(112) DECIDER FE: FE - MX (ii) all faint letters -> {dl.get('word') or 'no word'}: FE {'BEATS' if bt else 'DOES NOT BEAT'} MX" + (" (TAGGED: to the judge before (112))" if bt and (Jt['SPLIT'] or Jt['SEED_SENSITIVE']) else ''))
    out += ['TAGS FE (SINGLE, 95 %):'] + ot; JB = {}
    for y, tg in (('FM', "REAL's fall-off from K at REAL's level vs MX's wide flat band at the same deep level (edge AND ~60 % less total)"), ('FS', 'candidate read before (JOINTCPU)'), ('H1', 'candidate read before (JOINTCPU)')):
        jb, ob = C2.beside(L, S['SINGLE'], 'FE', y, tg); JB[f'FE - {y}'] = jb; out += ob
    if a.m2 != '-':
        f2, m2 = a.m2.split(','); R.md5(f2) == m2 or R.stop('MR2 CPU scores not at the md5 given'); Q2 = np.load(f2); str(Q2['device']) == 'cpu' or R.stop('MR2 scores are not CPU scores'); S2 = json.loads(str(Q2['S']))['SINGLE']
        jb, ob = C2.beside(L, S['SINGLE'] | {nm('M2', s): S2[nm('M2', s)] for s in R.SEEDS}, 'FE', 'M2', 'candidate read before (MR2CPU ' + m2[:8] + ')'); JB['FE - M2'] = jb; out += ob
    else: out.append('BESIDE: FE - M2 not quoted ((184)(b) cross-run)')
    pick = {x: (JJ['lines'].get(f'{x} - MX (ii) all faint letters') or {}) for x in JJ.get('beats_mx', {})} | {'FE': dl}; tg_ = {x: JJ['tags'][x] for x in JJ.get('tags', {})} | {'FE': Jt}
    ok_ = {x: v for x, v in pick.items() if v.get('word') == 'AHEAD' and not (tg_[x]['SPLIT'] or tg_[x]['SEED_SENSITIVE'])}; best = max(ok_, key=lambda x: (ok_[x]['lo'], ok_[x]['value'])) if ok_ else None
    out.append(f"(185) 2 ONE-CANDIDATE PICK across the joint run and FE (untagged AHEAD, largest lower end on x - MX (ii)): {best or 'none'}")
    out.append('ROTATION ((182) 2): rotation line not computed'); out.append('(176)(g): paint candidates read against this bench today: 6 (MR, MR2, H1, FS, FM, FE); an AHEAD here is a (112) candidate, not a result')
    out += ['BESIDE, NO WORD: the same lines on AVG4 scores (words there are not words):'] + oa
    J |= dict(tags={'FE': Jt}, avg4=Ja, beside=JB, pick=best, seal=R.md5(a.seal), code=ME(), read_mix=R.md5(R.__file__), read_cpu2=R.md5(C2.__file__), filed=a.filed_md5, device='cpu', parts=parts, repro=a.repro, fe_beats_mx=bt, form='FAST')
    print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd')
    if c == 'seal': [p.add_argument(x) for x in ('roots', 'mixroot', 'jseal', 'out_seal')]; seal(p.parse_args()); sys.exit()
    [p.add_argument(x) for x in (('pack', 'split', 'shares', 'roots', 'seal', 'partdir') if c in ('score', 'repro') else ('pack', 'split', 'shares', 'seal', 'partdir', 'out'))]
    p.add_argument('--part', type=int, default=-1); p.add_argument('--of', type=int, required=True); p.add_argument('--name'); p.add_argument('--repro'); p.add_argument('--joint-json'); p.add_argument('--joint-md5'); p.add_argument('--m2', default='-')
    p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); a = p.parse_args()
    if c in ('score', 'repro'):
        Z = common(a); C2.ME = ME
        if c == 'score': 0 <= a.part < a.of or R.stop('part out of range'); C2.score(a, sorted(Z['weights'])[a.part::a.of], f'{a.partdir}/part_{a.part}of{a.of}.npz')
        else: a.name in Z['weights'] or R.stop('not a sealed weight'); C2.score(a, [a.name], f'{a.partdir}/repro_{a.name}.npz')
    elif c == 'read': a.repro and a.joint_json and a.joint_md5 or R.stop('--repro, --joint-json and --joint-md5 are required'); read(a)
    else: R.stop('seal | score | repro | read')
