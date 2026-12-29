"""lab labelfree: label-free faint-ink brightness (G8 core dose) vs the ALL-letter reference, Paris4, per half. Bar: the test rules the test rules 1f848115 (the judge 00:20).
REFERENCE  ref HALF   : on ALL rows of the VC-teacher targets file (methodB bcf84ffc 'targets VC HALF'): P4B = p4mirror/big/T_P4_VC_P4B.json cd2ef462, P4A = fe3host/out/T_P4_VC_P4A.json 9dc74c58.
   REF  (for E1) = meas_targets.py a041169f targets() G8 (tratio.est: place means, sqrt(n) weights, 4000 place draws, seed 59; 95 %);
   REF2 (for E2) = agg2() on the teacher rows ((270) 1: each estimator's reference uses its own aggregation).
ESTIMATORS est HALF   : on methodB bcf84ffc 'targets B HALF' (MB s511 0B reader map t' replaces the teacher everywhere; no teacher, no hand label read):
   E1 = targets() G8 of the B rows, unchanged;   E2 = agg2() of the B rows.
   agg2 = median over places of the place-mean dose (rows with finite dose); 95 %: 4000 place draws (seed 59), the median of each draw's place means (places with multiplicity).
GUARD guard HALF      : (270) 3 / (255d): per window, share of papyrus px (P4_INDEX 'pap', not dropped windows of the half) with t' >= 128 (B's threshold, E1 and E2); mean over windows. Saturated iff > 0.50.
SCORE score           : per half and estimator: UNRESOLVED if the half's guard is saturated; else PASS iff (point inside the reference 95 % interval) AND |est - ref| < |0.110 - ref| (M0.G8 = 0.11015919997499535,
                        a_p4b.py's value); else FAIL. Overall: PASS iff PASS on both halves. If both pass, E1 is named (filed order).
P4A guard: ref / est / guard on P4A refuse unless --after-launch (Round 2 launched, (265) 7). Outputs refuse to overwrite.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, hashlib
LB = 'LABS/'; sys.path[:0] = [f'{LB}/fe3host']
import numpy as np
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
OUTB = f'{LB}/labelfree/out'; MAPS = f'{LB}/fe3host/out/p4maps'; IDX = f'{LB}/p4build/P4_INDEX.json'
SRC = {('VC', 'P4B'): (f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'cd2ef46231bf393febfba976e37e91d3'),
       ('VC', 'P4A'): (f'{LB}/fe3host/out/T_P4_VC_P4A.json', '9dc74c58b5737a9f1761fca1f20881a4'),
       ('B', 'P4B'): (f'{OUTB}/T_P4_B_P4B.json', None), ('B', 'P4A'): (f'{LB}/fe3host/out/T_P4_B_P4A.json', '6bac70d05907914f480e6da29d0d779c')}     # B P4B: made by this lab, md5 recorded at run; B P4A: lab p4method 17:12, same code
MT_MD5 = 'a041169f267119a30e0a7c1dbb9e1fe3'; IDX_MD5 = 'a06690308c52b2755722f2bf3a5814db'
BAR = dict(filed='(270) the test rules 1f8481157b4149908e74450294ed93b1', ci='95 % place bootstrap, 4000, seed 59', closer_than_M0=0.11015919997499535, guard_threshold=128, guard_max_share=0.50)
NB, SEED = 4000, 59
def load(src, half):
    f, m = SRC[(src, half)]; h = md5f(f); m is None or h == m or sys.exit(f'REFUSED: {f} is {h}, not {m}')
    J = json.load(open(f)); J.get('half') == half and J.get('src') == src and J.get('code') == 'bcf84ffc2c3a05ca441e41df45c4304d' or sys.exit(f'REFUSED: {f} header {J.get("src")} {J.get("half")} {J.get("code")}')
    return J, f, h
def agg2(rows):
    v = np.array([o['dose'] if o.get('dose') is not None else np.nan for o in rows], float); pl = np.array([o['place'] for o in rows]); ok = np.isfinite(v); v, pl = v[ok], pl[ok]
    P, g = np.unique(pl, return_inverse=True); pm = np.bincount(g, v, len(P)) / np.bincount(g, minlength=len(P)); rng = np.random.default_rng(SEED)
    B = [float(np.median(pm[rng.integers(0, len(P), len(P))])) for _ in range(NB)]
    return dict(v=float(np.median(pm)), ci95=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))], places=int(len(P)), letters=int(ok.sum()))
def guard(half):
    md5f(IDX) == IDX_MD5 or sys.exit('REFUSED: P4_INDEX changed'); W = [w for w in json.load(open(IDX))['windows'] if w['half'] == half and not w['dropped']]; S = {}
    for w in W:
        pap = np.unpackbits(np.load(w['pap']), axis=-1).astype(bool); t = np.load(f'{MAPS}/{w["win"]}_tprime.npy'); t.shape == pap.shape or sys.exit(f'REFUSED: {w["win"]} shape')
        S[w['win']] = float((t[pap] >= BAR['guard_threshold']).mean()) if pap.any() else None
    s = [x for x in S.values() if x is not None]; m = float(np.mean(s))
    return dict(windows=len(W), windows_with_papyrus=len(s), mean_share=m, min_share=float(min(s)), max_share=float(max(s)), saturated=bool(m > BAR['guard_max_share']), per_window=S)
def word(est, ref, sat):
    if sat: return 'UNRESOLVED'
    lo, hi = ref['ci95']; return 'PASS' if (lo <= est <= hi and abs(est - ref['v']) < abs(BAR['closer_than_M0'] - ref['v'])) else 'FAIL'
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15')
    import meas_targets as MT
    cmd = sys.argv[1]; code = {'lf.py': md5f(os.path.abspath(__file__)), 'meas_targets.py': md5f(f'{LB}/fe3host/meas_targets.py'), 'tratio.py': md5f(f'{LB}/tratio/tratio.py')}
    code['meas_targets.py'] == MT_MD5 or sys.exit('REFUSED: meas_targets.py changed')
    if cmd in ('ref', 'est', 'guard'):
        half, out = sys.argv[2], sys.argv[3]; half in ('P4A', 'P4B') or sys.exit('HALF is P4A or P4B'); os.path.exists(out) and sys.exit('REFUSED: output exists')
        half == 'P4A' and '--after-launch' not in sys.argv and sys.exit('REFUSED: P4A only after Round 2 launch ((265) 7): pass --after-launch')
        if cmd == 'guard': R = dict(kind='guard', half=half, code=code, **guard(half))
        else:
            J, f, h = load('VC' if cmd == 'ref' else 'B', half); T = MT.targets(J)
            R = dict(kind=cmd, half=half, input=f, input_md5=h, selection=J.get('selection'), n_letters=T['n_letters'], n_places=T['n_places'], code=code)
            if cmd == 'ref': R['REF'] = T['G8']; R['REF2'] = agg2(J['basics'])
            else: R['E1'] = T['G8']; R['E2'] = agg2(J['basics'])
        json.dump(R, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out)
        print(cmd, half, {k: R[k] for k in ('REF', 'REF2', 'E1', 'E2', 'mean_share', 'saturated') if k in R}, out, md5f(out), flush=True); sys.exit(0)
    if cmd == 'score':
        out = sys.argv[2]; os.path.exists(out) and sys.exit('REFUSED: output exists'); a = sys.argv[3:9]; len(a) == 6 or sys.exit(__doc__)
        F = dict(P4B=a[0:3], P4A=a[3:6]); S = dict(bar=BAR, code=code, inputs={}, halves={})
        for hf, (rf, ef, gf) in F.items():
            r, e, g = (json.load(open(x)) for x in (rf, ef, gf)); (r['kind'], e['kind'], g['kind']) == ('ref', 'est', 'guard') and r['half'] == e['half'] == g['half'] == hf or sys.exit('REFUSED: input mismatch')
            S['inputs'][hf] = {x: md5f(x) for x in (rf, ef, gf)}; H = dict(guard_mean_share=g['mean_share'], saturated=g['saturated'])
            for k, rk in (('E1', 'REF'), ('E2', 'REF2')): H[k] = dict(est=e[k], ref=r[rk], ratio=e[k]['v'] / r[rk]['v'], word=word(e[k]['v'], r[rk], g['saturated']))
            S['halves'][hf] = H
        S['overall'] = {k: 'PASS' if all(S['halves'][hf][k]['word'] == 'PASS' for hf in F) else ('UNRESOLVED' if any(S['halves'][hf][k]['word'] == 'UNRESOLVED' for hf in F) else 'FAIL') for k in ('E1', 'E2')}
        json.dump(S, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out); print(json.dumps(S['overall']), out, md5f(out), flush=True); sys.exit(0)
    sys.exit(__doc__)
