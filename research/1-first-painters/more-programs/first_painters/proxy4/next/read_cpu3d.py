"""read_cpu3d = read_cpu3c 840e9d49 fitted to the test rules aa4e1acc: 5 processes (FE x4 + the anchor MX s511), one read-once file per weight (--of 5), no separate repro (the anchor is the reproducibility check);
each part stamps threads and the letters (as read_cpu 7150371c's parts do); the read checks threads == 3 and letters == MR2CPU's part stamp; FE - MB / FE - MR marked descriptive ((184)(d)); (176)(g) as (188) words it.
read_cpu3c = read_cpu3b 6b2d2710 with the references of the lead's (188) request: FE is read against MR2CPU's 12 CPU reference weights (MR2CPU_scores 30f3bff4, MR2CPU.json 4b20c25a, MR2_SEAL 0be634d1),
not JOINTCPU's. The anchor is MX s511 scored now BITWISE equal to MR2CPU's (SINGLE and AVG4), else STOP. FE - M2 comes from the same file (no cross-run). FE - FM / FS / H1 and (185) 2's pick are NOT computed here:
they wait for H1 / FS / FM to be scored against the same references. Seal, parts, repro, lines, decider and tags as in read_cpu3b.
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

  read_cpu3c seal  FE_ROOTS MIX_ROOT_MX JOINT_SEAL OUT_SEAL
  read_cpu3 score PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --part I --of N --test rules F --test rules-md5 M
  read_cpu3 read  PACK SPLIT3 SHARES SEAL PARTDIR OUT --of 5 --test rules F --test rules-md5 M"""
import argparse, ast, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b'); SRC = inspect.getsource(R.lines)
import read_cpu2 as C2; R.md5(os.path.join(H, 'read_cpu2.py')) == 'f68e1e7c633fc3a24e16cba7a87b28f7' or R.stop('read_cpu2.py is not f68e1e7c')
old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; SRC.count(old) == 1 or R.stop('lines() differs')
exec(SRC.replace(old, "[(x, 'MX') for x in ('MR', 'FE') if x in arms] + [(x, 'MR') for x in ('FE',) if x in arms and 'MR' in arms]"), R.__dict__)
R.ARMS = ('MB', 'MX', 'MR', 'FE'); TRAIN_FE = 'd4d7d2b9e2077f847cca05e7dde03d25'; M2S, M2J, M2SEAL = '30f3bff40ca86d4fdcf75c5863535829', '4b20c25a4f37b7a114e4be67397bbfff', '0be634d1a1464431a29457dfbf6fe174'; JSEAL = '8bbb08658d05f557a4ade696775b9b8c'; MXN = 'T3__MX__0B__s511'
ME = lambda: R.md5(os.path.abspath(__file__)); nm = C2.nm; M2P0 = ('cpuread_parts/part_0of4.npz', '67914a2c9ab4d5bb19404438694946e8')
def score(a, mine, f):
    os.path.exists(f) and R.stop('scored once already'); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, '|', os.path.basename(f), ':', mine, flush=True); a.device = 'cpu'; Z = json.load(open(a.seal))
    S = RA.score3(a, P, L, dict(Z, weights={n: Z['weights'][n] for n in mine})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps(mine), seal=R.md5(a.seal), code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, flush=True)
def seal(a):
    os.path.exists(a.out_seal) and R.stop('a seal exists'); R.md5(a.jseal) == JSEAL or R.stop('not JOINT_SEAL 8bbb0865')
    Z = json.load(open(a.jseal)); m2s = os.path.join(os.path.dirname(os.path.abspath(a.jseal)), 'MR2_SEAL.json'); R.md5(m2s) == M2SEAL and json.load(open(m2s))['weights'][MXN] == Z['weights'][MXN] or R.stop('MX s511 differs between JOINT_SEAL and MR2_SEAL'); JX, cx = C2.rec(a.mixroot, MXN); base = {k: v for k, v in cx.items() if not k.startswith('train3arms')}; W = {MXN: Z['weights'][MXN]}
    for s in R.SEEDS:
        n = nm('FE', s); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing: FE needs all four seeds'); J, c = C2.rec(r, n)
        (J['arm'], J['cell'], J['seed'], J['net']) == ('FE', R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms5.py') == TRAIN_FE and (J['split'], J['steps'], J['dry']) == (Z['split'], Z['steps'], False) or R.stop(f'{n}: record, weights, trainer, split, length or dry differ')
        all(c.get(k) == v for k, v in base.items()) or R.stop(f'{n}: a shared code / dial md5 differs from MX s511 ((182) /255)'); W[n] = J['weights']
    json.dump(dict(arms={'MX': 1, 'FE': 4}, weights=W, split=Z['split'], steps=Z['steps'], dry=False, mr_seal=C2.MRSEAL, mix_seal=C2.MIXSEAL, cands=['FE'], train={'FE': ('train3arms11.py', TRAIN_FE)}, joint_seal=JSEAL, joint_scores='not used', mr2_scores=M2S, mr2_json=M2J, mr2_seal=M2SEAL, shared=base, when=time.strftime('%F %T')), open(a.out_seal, 'w'), indent=1)
    print('LIST_ec5', len(W), 'weights', R.md5(a.out_seal))
def common(a):
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('joint_seal') == JSEAL and Z['arms'] == {'MX': 1, 'FE': 4} and len(Z['weights']) == 5 and not Z['dry'] or R.stop('not an FE fast-form seal'); R.md5(a.split) == Z['split'] or R.stop('other split'); 1 <= a.of <= 5 or R.stop('1..5 parts'); return Z
def read(a):
    Z = common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already')
    Sf, seen, parts = {k: {} for k in RA.OFFS}, [], []; a.of == 5 or R.stop('(188): 5 processes, one weight each'); d_ = os.path.dirname(os.path.abspath(a.seal)); R.md5(f'{d_}/{M2P0[0]}') == M2P0[1] or R.stop('MR2CPU part 0 changed'); LET = str(np.load(f'{d_}/{M2P0[0]}')['letters'])
    for i in range(a.of):
        f = f'{a.partdir}/part_{i}of{a.of}.npz'; os.path.exists(f) or R.stop(f'part {i} missing'); Q = np.load(f)
        str(Q['code']) == ME() and str(Q['seal']) == R.md5(a.seal) and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and str(Q['letters']) == LET or R.stop(f'part {i}: code, seal, device, threads or letters stamp differ from MR2CPU')
        nm_ = json.loads(str(Q['names'])); nm_ == sorted(Z['weights'])[i::a.of] or R.stop(f'part {i}: not its share'); seen += nm_; Sq = json.loads(str(Q['S'])); parts.append((f, R.md5(f)))
        for k in Sf: Sf[k] |= {n: Sq[k][n] for n in nm_}
    sorted(seen) == sorted(Z['weights']) or R.stop('parts do not cover the 5 weights exactly once')
    print('PARTS: 5 processes, threads 3, letters stamp = MR2CPU part 0\'s; CPU reproducibility is checked by the anchor below ((188))', flush=True)
    d_ = os.path.dirname(os.path.abspath(a.seal)); jf = f'{d_}/MR2CPU_scores.npz'; R.md5(jf) == M2S == Z['mr2_scores'] or R.stop('MR2CPU scores not 30f3bff4'); QJ = np.load(jf); str(QJ['device']) == 'cpu' or R.stop('MR2CPU not CPU'); SJ = json.loads(str(QJ['S']))
    mxe = all(Sf[k][MXN] == SJ[k][MXN] for k in Sf); print(f'ANCHOR: {MXN} scored now vs MR2CPU: ' + ('BITWISE EQUAL' if mxe else 'DIFFERENT'), flush=True); mxe or R.stop('MX s511 differs from MR2CPU: no FE line')
    S = {k: {n: v for n, v in SJ[k].items()} | {n: Sf[k][n] for n in Sf[k] if n.split('__')[1] == 'FE'} for k in Sf}; P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); print('PARTS:', parts, flush=True)
    R.md5(f'{d_}/MR2CPU.json') == M2J or R.stop('MR2CPU.json not 4b20c25a'); JJ = json.load(open(f'{d_}/MR2CPU.json')); print(f"(182)(b) INTEGRITY, for the record (the reference scores are MR2CPU's): largest statistic difference vs AVGREAD {JJ['integrity_worst']:.3g}", flush=True)
    np.savez(a.out + '_scores.npz', S=json.dumps({k: {n: S[k][n] for n in S[k] if n.split('__')[1] in ('MB', 'MX', 'MR', 'FE')} for k in S}), seal=R.md5(a.seal), code=ME(), device='cpu', parts=json.dumps(parts), mr2_scores=M2S)
    core = lambda k: {n: S[k][n] for n in S[k] if n.split('__')[1] in R.ARMS}
    J, out = R.lines(L, core('SINGLE'), C); Ja, oa = R.lines(L, core('AVG4'), C); dl = J['lines'].get('FE - MX (ii) all faint letters', {}); bt = dl.get('word') == 'AHEAD'; Jt, ot = C2.tags(L, S['SINGLE'], 'FE')
    out = [l + ('  (descriptive, (184)(d))' if l.startswith(('FE - MB', 'FE - MR')) else '') for l in out]; out.append(f"(112) DECIDER FE: FE - MX (ii) all faint letters -> {dl.get('word') or 'no word'}: FE {'BEATS' if bt else 'DOES NOT BEAT'} MX" + (" (TAGGED: to the judge before (112))" if bt and (Jt['SPLIT'] or Jt['SEED_SENSITIVE']) else ''))
    out += ['TAGS FE (SINGLE, 95 %):'] + ot; JB = {}
    jb, ob = C2.beside(L, S['SINGLE'], 'FE', 'M2', 'candidate read before (MR2CPU 30f3bff4, same references)'); JB['FE - M2'] = jb; out += ob
    out.append('BESIDE: FE - FM / FS / H1 not computed here: they wait for H1 / FS / FM scored against the same references ((188))'); best = 'not computed here (waits for H1 / FS / FM)'
    out.append(f"(185) 2 ONE-CANDIDATE PICK: {best}")
    out.append('ROTATION ((182) 2): rotation line not computed'); out.append("(176)(g): today's series: MR, MR2, FE read; H1, FS, FM to be read (6); an AHEAD here is a (112) candidate, not a result")
    out += ['BESIDE, NO WORD: the same lines on AVG4 scores (words there are not words):'] + oa
    J |= dict(tags={'FE': Jt}, avg4=Ja, beside=JB, pick=None, seal=R.md5(a.seal), code=ME(), read_mix=R.md5(R.__file__), read_cpu2=R.md5(C2.__file__), filed=a.filed_md5, device='cpu', parts=parts, repro='by the anchor', fe_beats_mx=bt, form='FAST vs MR2CPU (188)', mr2_scores=M2S)
    print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd')
    if c == 'seal': [p.add_argument(x) for x in ('roots', 'mixroot', 'jseal', 'out_seal')]; seal(p.parse_args()); sys.exit()
    [p.add_argument(x) for x in (('pack', 'split', 'shares', 'roots', 'seal', 'partdir') if c == 'score' else ('pack', 'split', 'shares', 'seal', 'partdir', 'out'))]
    p.add_argument('--part', type=int, default=-1); p.add_argument('--of', type=int, required=True); p.add_argument('--name'); p.add_argument('--repro');     p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); a = p.parse_args()
    if c == 'score':
        Z = common(a); 0 <= a.part < a.of or R.stop('part out of range'); score(a, sorted(Z['weights'])[a.part::a.of], f'{a.partdir}/part_{a.part}of{a.of}.npz')
    elif c == 'read': read(a)
    else: R.stop('seal | score | read')
