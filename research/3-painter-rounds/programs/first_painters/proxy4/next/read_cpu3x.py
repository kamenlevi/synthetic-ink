"""THE (194) CASE READING (the test rulese4eb, (195) e64e8f3a, (196) 0c63f5dd (C); PF0_NIGHTCASES ac9c2f51; PF0_FE2READ for case 1): read_cpu3r 6ece1826's (188) form
(5 / 9 detached processes, one weight each, threads 3, letters stamp = MR2CPU part 0's, anchor BITWISE vs MR2CPU), with the case's arms:
  CASE 1: FE2 511-514 (train3arms12 8ad0b2f6); anchor MX s511. DECIDER FE2 - MX (ii): AHEAD = FE2 BEATS MX. (196)(C) on FE2 - MB (ii): TRAINABLE if lower end > -.02; HELPS if AHEAD.
          Beside, no word: FE2 - FE (FECPU_scores 0cc8db39), FE2 - M2, FE2 - MR, FE2 - RH (RHCPU_scores).
  CASE 2: XH 511-514 (train3arms14 ad45f354); anchor MB s511. DECIDER XH - RH (ii): AHEAD = PAINT ADDS AT EQUAL REAL EXPOSURE, BEHIND = PAINT HURTS AT EQUAL REAL EXPOSURE, else NO DIFFERENCE SHOWN;
          (196)(C) on the same line. Beside, no word: XH - MB (ii); the fraction recovered (XH - RH) / (MB - RH) with its interval (the same place / seed draws for both); XH - RH (i).
  CASE 3 (the test rulescb2811b + the lead 00:42: RQ FIRST): RQ 511-514 (train3arms14 ad45f354); anchor MB s511. DOSE CHECK MB - RQ (ii): DOSE SEEN if lower end > 0, else DOSE NOT SEEN
          (paint grading on this bench stops). Tags printed; beside, no word: MB - RQ (i), RQ - RH, MB - RH; per scroll / seed. Saves RQ's scores for case 4.
  CASE 4 ((209): XQ3 ONLY, XQ ended 0 / 4 seeds) (only after case 3 says DOSE SEEN): XQ 511-514 (train3arms14 ad45f354, FE2's paint) + XQ3 511-514 (train3arms15 ebc6a6be, FE3 p = 0 per (202), FE3's paint); anchor MB s511; RQ from CASE 3's scores (RQS).
          DECIDERS XQ - RQ (ii) and XQ3 - RQ (ii): words as case 2's + (196)(C), tags. FIX LINE XQ3 - XQ (ii) with AHEAD / BEHIND / NO DIFFERENCE SHOWN, tags.
          (206) 52c73065: BESIDE each case-4 decider, no word: S_X = (X - RQ) / (MB - RQ) with ratio_est's joint place bootstrap (4000 draws, rng 59), and MDS80 = 2.80 x SE(X - RQ) / (MB - RQ), SE = sd of the same draws of the numerator; for XQ3 - XQ the same with (XQ3 - XQ) / (MB - RQ).
          Beside, no word: XQ - MB, XQ3 - MB; the quarter-data loss recovered (x - RQ) / (MB - RQ) for XQ and for XQ3.
  Every decider: tags SPLIT (scrolls apart), SEED-SENSITIVE (leave one seed out), BARE-FIRING (x - ref on bare NEAR sites, (ii) letters); per scroll and per seed beside; AVG4 beside (words there are not words).
  Diagnostics, not (112) candidates, not in (176)(g).

  read_cpu3x seal  CASE ROOTS MIX_ROOT MR2_SEAL JOINT_SEAL OUT_SEAL
  read_cpu3x score CASE PACK SPLIT3 SHARES ROOTS SEAL PARTDIR --part I --of N --test rules F --test rules-md5 M
  read_cpu3x read  CASE PACK SPLIT3 SHARES SEAL PARTDIR OUT --of N --test rules F --test rules-md5 M"""
import argparse, inspect, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix as R, read_avg as RA
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b'); SRC = inspect.getsource(R.lines)
import read_cpu2 as C2; R.md5(os.path.join(H, 'read_cpu2.py')) == 'f68e1e7c633fc3a24e16cba7a87b28f7' or R.stop('read_cpu2.py is not f68e1e7c')
old = "[(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]"; SRC.count(old) == 1 or R.stop('lines() differs'); exec(SRC.replace(old, "[]"), R.__dict__)
M2S, M2J, M2SEAL, JSEAL, FES = '30f3bff40ca86d4fdcf75c5863535829', '4b20c25a4f37b7a114e4be67397bbfff', '0be634d1a1464431a29457dfbf6fe174', '8bbb08658d05f557a4ade696775b9b8c', '0cc8db393eea68147d6ccc221418e67c'
RQS = '906be021c7c264b572b552a0dbcb41b4'      # CASE3CPU_scores.npz (case 3's RQ scores), RESULT RQ posted 19 Dec 02:0x (CASE3CPU.json d0a136e6), DOSE SEEN
RHS = '884737542f4100bbd9a96e27332cddd8'      # RHCPU_scores.npz, RESULT RH posted 19 Dec 00:4x (RHCPU.json 09007d9c)
CASES = {1: dict(new=('FE2',), anchor='MX', train={'FE2': ('train3arms12.py', '8ad0b2f66cb35df23414d65e950b3c7f')}),
         2: dict(new=('XH',), anchor='MB', train={'XH': ('train3arms14.py', 'ad45f354370af78dffeb6cef6012b374')}),
         3: dict(new=('RQ',), anchor='MB', train={'RQ': ('train3arms14.py', 'ad45f354370af78dffeb6cef6012b374')}),
         4: dict(new=('XQ3',), anchor='MB', train={'XQ3': ('train3arms15.py', 'ebc6a6be7d5ffe8c0af8f39e4d5925c3')})}      # (209) 916ab455: XQ ended 0 / 4 seeds, so case 4 = XQ3 only
ME = lambda: R.md5(os.path.abspath(__file__)); nm = C2.nm; M2P0 = ('cpuread_parts/part_0of4.npz', '67914a2c9ab4d5bb19404438694946e8')
def cfg(c): c in CASES or R.stop('case 1, 2, 3 or 4'); K = CASES[c]; return K, nm(K['anchor'], 511)
def seal(a):
    K, AN = cfg(a.case); os.path.exists(a.out_seal) and R.stop('a seal exists'); R.md5(a.m2seal) == M2SEAL or R.stop('not MR2_SEAL 0be634d1'); R.md5(a.jseal) == JSEAL or R.stop('not JOINT_SEAL 8bbb0865')
    Z2, ZJ = json.load(open(a.m2seal)), json.load(open(a.jseal)); JB, cb = C2.rec(a.mixroot, AN); JB['weights'] == Z2['weights'][AN] or R.stop('anchor record differs from MR2_SEAL'); W = {AN: Z2['weights'][AN]}
    SS = seeds_of(a)
    for x in K['new']:
        for s in SS:
            n = nm(x, s); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing: a named seed has no weight'); J, c = C2.rec(r, n)
            (J['arm'], J['cell'], J['seed'], J['net']) == (x, R.CELL, s, 'HS') and R.md5(f'{r}/{n}.pt') == J['weights'] and c.get('train3arms5.py') == K['train'][x][1] and (J['split'], J['steps'], J['dry']) == (ZJ['split'], ZJ['steps'], False) or R.stop(f'{n}: record, weights, trainer, split, length or dry differ')
            all(c.get(k) == v for k, v in cb.items()) or R.stop(f'{n}: a code / dial md5 differs from the anchor ((182) /255)'); W[n] = J['weights']
    json.dump(dict(case=a.case, arms={K['anchor']: 1} | {x: len(SS) for x in K['new']}, seeds=list(SS), weights=W, split=ZJ['split'], steps=ZJ['steps'], dry=False, mr2_scores=M2S, mr2_json=M2J, mr2_seal=M2SEAL, joint_seal=JSEAL, train=K['train'], shared=cb, when=time.strftime('%F %T')), open(a.out_seal, 'w'), indent=1)
    print('LIST_ec5', len(W), 'weights', R.md5(a.out_seal))
def seeds_of(a):
    """"""
    if not getattr(a, 'seeds', None): return tuple(R.SEEDS)
    a.case == 4 or R.stop('--seeds is for case 4 only ((212))'); SS = tuple(sorted(int(q) for q in a.seeds.split(',')))
    len(SS) >= 1 and len(set(SS)) == len(SS) and set(SS) <= set(R.SEEDS) or R.stop('--seeds: a subset of 511-514'); return SS
def common(a):
    K, AN = cfg(a.case); a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('case') == a.case and Z.get('mr2_scores') == M2S and Z['arms'] == {K['anchor']: 1} | {x: len(Z.get('seeds', R.SEEDS)) for x in K['new']} and (a.case == 4 or 'seeds' not in Z or len(Z['seeds']) == 4) and len(Z['weights']) == a.of and not Z['dry'] or R.stop('not this case\'s seal, or --of is not its weight count')
    R.md5(a.split) == Z['split'] or R.stop('other split'); return Z
def score(a, mine, f):
    os.path.exists(f) and R.stop('scored once already'); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, '|', os.path.basename(f), ':', mine, flush=True); a.device = 'cpu'; Z = json.load(open(a.seal))
    S = RA.score3(a, P, L, dict(Z, weights={n: Z['weights'][n] for n in mine})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps(mine), seal=R.md5(a.seal), code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, flush=True)
def ratio_est(num, den, place, nb=4000, more=False):
    """read_mix.est's draws (rng 59: seeds resampled, then places by counts) applied to the numerator and the denominator TOGETHER; -> ratio of the point values, 2.5 / 97.5 % of the drawn ratios"""
    pl, g = np.unique(place, return_inverse=True); rng = np.random.default_rng(59); nl = np.bincount(g, minlength=len(pl))
    f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(pl)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
    v = f(np.nanmean(num, 0), np.ones(len(pl))) / f(np.nanmean(den, 0), np.ones(len(pl))); B, BN = [], []
    for _ in range(nb):
        si = rng.integers(0, len(num), len(num)); wp = np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl)); N_ = f(np.nanmean(num[si], 0), wp); B.append(N_ / f(np.nanmean(den[si], 0), wp)); BN.append(N_)
    lo, hi = np.percentile(B, [2.5, 97.5]); return (float(v), float(lo), float(hi), len(pl)) + ((float(np.std(BN, ddof=1)), float(f(np.nanmean(den, 0), np.ones(len(pl))))) if more else ())
def read(a):
    K, AN = cfg(a.case); Z = common(a); RHS is not None or R.stop('RHCPU_scores md5 not written in'); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); d_ = os.path.dirname(os.path.abspath(a.seal))
    R.md5(f'{d_}/{M2P0[0]}') == M2P0[1] or R.stop('MR2CPU part 0 changed'); LET = str(np.load(f'{d_}/{M2P0[0]}')['letters']); Sf, seen, parts = {k: {} for k in RA.OFFS}, [], []
    for i in range(a.of):
        f = f'{a.partdir}/part_{i}of{a.of}.npz'; os.path.exists(f) or R.stop(f'part {i} missing'); Q = np.load(f)
        str(Q['code']) == ME() and str(Q['seal']) == R.md5(a.seal) and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and str(Q['letters']) == LET or R.stop(f'part {i}: code, seal, device, threads or letters stamp differ from MR2CPU')
        nm_ = json.loads(str(Q['names'])); nm_ == sorted(Z['weights'])[i::a.of] or R.stop(f'part {i}: not its share'); seen += nm_; Sq = json.loads(str(Q['S'])); parts.append((f, R.md5(f)))
        for k in Sf: Sf[k] |= {n: Sq[k][n] for n in nm_}
    sorted(seen) == sorted(Z['weights']) or R.stop('parts do not cover the weights exactly once')
    jf = f'{d_}/MR2CPU_scores.npz'; R.md5(jf) == M2S or R.stop('MR2CPU scores not 30f3bff4'); QJ = np.load(jf); str(QJ['device']) == 'cpu' or R.stop('MR2CPU not CPU'); SJ = json.loads(str(QJ['S']))
    ae = all(Sf[k][AN] == SJ[k][AN] for k in Sf); print(f'ANCHOR: {AN} scored now vs MR2CPU: ' + ('BITWISE EQUAL' if ae else 'DIFFERENT'), flush=True); ae or R.stop('the anchor differs from MR2CPU: no line')
    rf = f'{d_}/RHCPU_scores.npz'; R.md5(rf) == RHS or R.stop('RHCPU scores changed'); SR = json.loads(str(np.load(rf)['S'])); ff = f'{d_}/FECPU_scores.npz'; R.md5(ff) == FES or R.stop('FECPU scores changed'); SF = json.loads(str(np.load(ff)['S']))
    SQ = {k: {} for k in Sf}
    if a.case == 4:
        RQS is not None or R.stop('RQ scores md5 not written in'); qf = f'{d_}/case3/CASE3CPU_scores.npz'; R.md5(qf) == RQS or R.stop('case 3 RQ scores changed'); SQ = json.loads(str(np.load(qf)['S']))
    S = {k: dict(SJ[k]) | {n: SR[k][n] for n in SR[k] if '__RH__' in n} | {n: SF[k][n] for n in SF[k] if '__FE__' in n} | {n: SQ[k][n] for n in SQ[k] if '__RQ__' in n} | {n: Sf[k][n] for n in Sf[k] if n.split('__')[1] in K['new']} for k in Sf}
    P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); print('PARTS:', parts, flush=True)
    SS = tuple(Z.get('seeds', R.SEEDS)); NS = len(SS); MISS = [q for q in R.SEEDS if q not in SS]; R.SEEDS = SS      # (212): every line below is paired by these seeds (MB / MX / RQ / RH on the same seeds)
    hdr = [f'SEED COUNT ((212) 34781a79): {"/".join(K["new"])} on {NS} of 4 seeds {list(SS)}' + (f'; missing {MISS}: infrastructure faults (host / transfer / time limit; posted in BOARD), not training results' if MISS else '') + '; all lines paired by these seeds' + {4: '', 3: ' (3 seeds: read as filed)', 2: '; 2-SEED READING: words kept, SEED-SENSITIVE is fragile, a TAGGED result goes to the judge before it is quoted', 1: '; 1 SEED: DESCRIPTIVE ONLY, NO WORD'}[NS]]
    R.ARMS = ('MB', 'MX') + (('RQ',) if a.case == 4 else ()) + tuple(K['new']) + (('RH',) if a.case != 1 else ()); core = lambda k: {n: S[k][n] for n in S[k] if n.split('__')[1] in R.ARMS}
    J, out = R.lines(L, core('SINGLE'), C); Ja, oa = R.lines(L, core('AVG4'), C)
    out = [l.replace('  -> ', '  (read_mix word, descriptive only: ') + ')' if ' - MB ' in l and '  -> ' in l and not l.startswith('CONTROL') else l for l in out]
    ok_ctl = 'CONTROLS PASS' in out; pl, sc, b = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]), np.array([e['b'] for e in L]); dec = np.isin(sc, R.DEC)
    G = lambda y, fn, seeds=R.SEEDS: np.array([[fn(S['SINGLE'][nm(y, s)][i]) for i in range(len(L))] for s in seeds]); it = lambda q: q[0] - q[1]; bare = lambda q: q[1]
    ah = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'; JX = {}
    def line(tag, val, sel, word=True):
        k = sel & np.isfinite(val).all(0)
        if k.sum() == 0 or len(set(pl[k])) < 3: out.append(f'{tag}: too few'); JX[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = ah(lo, hi) if word and ok_ctl else ''; JX[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w)
        out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places' + (f' -> {w}' if w else '')); return (v, lo, hi, w)
    def decider(x, ref, words, trainable=True):
        d = G(x, it) - G(ref, it); q = line(f'DECIDER: {x} - {ref} (ii) all faint letters', d, dec, words is not None)
        if q and words and q[3]: out.append(f'  WORD: {words[q[3]]}' + (f'; (196)(C): {"TRAINABLE" if q[1] > -.02 else "NOT SHOWN TRAINABLE"}{"; HELPS" if q[3] == "AHEAD" else ""}' if trainable else ''))
        ws = {s_: line(f'SPLIT: {x} - {ref} (ii), {s_} alone', d, dec & (sc == s_), words is not None) for s_ in R.DEC}; w0 = q[3] if q else None; opp = {'AHEAD': 'BEHIND', 'BEHIND': 'AHEAD'}
        split = any(w and w[3] == opp.get(w0) for w in ws.values()) or {w[3] for w in ws.values() if w} >= {'AHEAD', 'BEHIND'}
        for j, s in enumerate(R.SEEDS): line(f'SEED {s} alone: {x} - {ref} (ii)', d[j:j + 1], dec, False)
        loo = [line(f'LEAVE OUT seed {s}: {x} - {ref} (ii)', np.delete(d, j, 0), dec, words is not None) for j, s in enumerate(R.SEEDS)] if len(R.SEEDS) > 1 else []; ss = any(w and w[3] != w0 for w in loo)
        bw = line(f'BARE-FIRING: {x} - {ref} mean score on bare NEAR sites, (ii) letters', G(x, bare) - G(ref, bare), dec, words is not None); bf = bool(bw and bw[3] == 'AHEAD')
        out.append(f'TAGS {x} - {ref}: SPLIT {bool(split)}; SEED-SENSITIVE {bool(ss)}; BARE-FIRING {bf}' + ('; a TAGGED AHEAD goes to the judge' if w0 == 'AHEAD' and (split or ss or bf) else '')); return d, q
    def beside(x, y, sel=dec, tag='(ii) all faint letters'): line(f'BESIDE, no word: {x} - {y} {tag}', G(x, it) - G(y, it), sel, False)
    def frac(x, base, top, key='fraction', mds=False):
        num, den = G(x, it) - G(base, it), G(top, it) - G(base, it); k = dec & np.isfinite(num).all(0) & np.isfinite(den).all(0); v, lo, hi, n, *m = ratio_est(num[:, k], den[:, k], pl[k], more=mds)
        out.append(f'BESIDE, no word: {"(206) S_" + x + " = RECOVERED SHARE" if mds else "FRACTION RECOVERED"} ({x} - {base}) / ({top} - {base}), (ii): {v:+.3f} [{lo:+.3f}, {hi:+.3f}], {int(k.sum())} letters on {n} places, joint place bootstrap 4000 draws (rng 59)'); JX[key] = dict(value=v, lo=lo, hi=hi)
        if mds: out.append(f'BESIDE, no word: (206) MDS80 for {x} - {base} = 2.80 x SE({x} - {base}) / ({top} - {base}) = 2.80 x {m[0]:.4f} / {m[1]:+.4f} = {2.8 * m[0] / m[1]:.2f} (SE = sd of the same bootstrap draws of the numerator)'); JX[key] |= dict(se=m[0], den=m[1], mds80=2.8 * m[0] / m[1])
    W2 = {'AHEAD': 'PAINT ADDS AT EQUAL REAL EXPOSURE', 'BEHIND': 'PAINT HURTS AT EQUAL REAL EXPOSURE', 'NO DIFFERENCE SHOWN': 'NO DIFFERENCE SHOWN'}
    if a.case == 1:
        decider('FE2', 'MX', {'AHEAD': 'FE2 BEATS MX', 'BEHIND': 'FE2 DOES NOT BEAT MX', 'NO DIFFERENCE SHOWN': 'FE2 DOES NOT BEAT MX'}, trainable=False)
        q = line('(196)(C): FE2 - MB (ii) all faint letters', G('FE2', it) - G('MB', it), dec); q and out.append(f'  (196)(C): {"TRAINABLE" if q[1] > -.02 else "NOT SHOWN TRAINABLE"}{"; HELPS" if q[3] == "AHEAD" else ""}')
        [beside('FE2', y) for y in ('FE', 'M2', 'MR', 'RH')]; beside('FE2', 'MX', dec & (b <= 0), '(i) non-bright letters')
    elif a.case == 2:
        decider('XH', 'RH', W2); beside('XH', 'MB'); beside('XH', 'RH', dec & (b <= 0), '(i) non-bright letters'); frac('XH', 'RH', 'MB')
    elif a.case == 3:
        decider('MB', 'RQ', {'AHEAD': 'DOSE SEEN', 'BEHIND': 'DOSE NOT SEEN (RQ above MB: reported to the judge)', 'NO DIFFERENCE SHOWN': 'DOSE NOT SEEN: paint grading on this bench STOPS'}, trainable=False)
        beside('MB', 'RQ', dec & (b <= 0), '(i) non-bright letters'); beside('RQ', 'RH'); beside('MB', 'RH')
    else:
        decider('XQ3', 'RQ', W2 if NS >= 2 else None); frac('XQ3', 'RQ', 'MB', 'S_XQ3', True); beside('XQ3', 'MB')
        NS == 1 and out.append('(212): 1 seed: the XQ3 - RQ line above is DESCRIPTIVE ONLY; no word, no (196)(C) grade, no tag check'); JX['seeds'] = dict(n=NS, seeds=list(SS), missing=MISS)
        out.append('NOT RUN ((209) 916ab455): XQ - RQ and the fix line XQ3 - XQ do not exist tonight: XQ (train3arms14 ad45f354, FE2 frozen) ended 0 / 4 seeds: 511 / 512 / 514 died on FE2\'s guard in its NEIGHBOUR step (a neighbour painted at a shifted spot off papyrus; a code fault, train3arms14 L162), 513 on two host faults. FE2 is not re-run.'); JX['XQ'] = 'not run: FE2 neighbour-step code fault (511 / 512 / 514) + host faults (513)'
    out.append('diagnostic / candidate status: ' + ('FE2 is a (112) candidate only if AHEAD and untagged' if a.case == 1 else 'RQ / MIX arms are diagnostics, not (112) candidates, not in (176)(g); full-bench paint verdicts are UNGRADABLE ((200))'))
    np.savez(a.out + '_scores.npz', S=json.dumps({k: {n: S[k][n] for n in S[k] if n.split('__')[1] in K['new']} for k in S}), seal=R.md5(a.seal), code=ME(), device='cpu', parts=json.dumps(parts), mr2_scores=M2S, rh_scores=RHS, rq_scores=RQS)
    out = (hdr if a.case == 4 else []) + out; out += ['BESIDE, NO WORD: the read_mix block on AVG4 scores (words there are not words):'] + oa; print('\n'.join(out)); J |= dict(case=a.case, x=JX, avg4=Ja, seal=R.md5(a.seal), code=ME(), device='cpu', parts=parts, mr2_scores=M2S, rh_scores=RHS)
    json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('case', type=int)
    if c == 'seal': [p.add_argument(x) for x in ('roots', 'mixroot', 'm2seal', 'jseal', 'out_seal')]; p.add_argument('--seeds', default=''); seal(p.parse_args()); sys.exit()
    [p.add_argument(x) for x in (('pack', 'split', 'shares', 'roots', 'seal', 'partdir') if c == 'score' else ('pack', 'split', 'shares', 'seal', 'partdir', 'out'))]
    p.add_argument('--part', type=int, default=-1); p.add_argument('--of', type=int, required=True); p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); a = p.parse_args()
    if c == 'score': Z = common(a); 0 <= a.part < a.of or R.stop('part out of range'); score(a, sorted(Z['weights'])[a.part::a.of], f'{a.partdir}/part_{a.part}of{a.of}.npz')
    elif c == 'read': read(a)
    else: R.stop('seal | score | read')
