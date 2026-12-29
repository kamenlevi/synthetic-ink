"""lab sim: the one judgement of C1 against CALIB.tsv, exactly as PASS_RULE.md 53f1211b (+ amendment 1: R5; + amendment 2: unpaired where crops differ, SWAP set) says. Report-only.

  --set base = the 12 cells of amendment 1; swap = those + XL-1B, XL-0B, XH-1B (amendment 2: only with CALIB rows from the checker's replay of SWAP_READ)"""
import json, glob, os, sys, hashlib, argparse
import numpy as np
from scipy import stats
LAB = os.environ.get('SIM_LAB', 'LABS/LAB_SIM_0211')          # SIM_LAB: tests only
# cal_id -> (family, arm, cells); the published numbers come from CALIB.tsv
CELLS = {'G4-W': ('gate4', 'W', ('0B', '1B')), 'G4-S': ('gate4', 'S', ('0B', '1B')), 'G4-B': ('gate4', 'B', ('0B', '1B')),
         'L-0B': ('dose', 'L', ('0B',)), 'H-0B': ('dose', 'H', ('0B',)), 'L-1B': ('dose', 'L', ('1B',)), 'H-1B': ('dose', 'H', ('1B',)),
         'PL-0B': ('dose', 'PL', ('0B',)), 'PL-1B': ('dose', 'PL', ('1B',)), 'PH-1B': ('dose', 'PH', ('1B',)), 'M-0B': ('dose', 'M', ('0B',)), 'M-1B': ('dose', 'M', ('1B',))}
EXPER = {'GATE4': ['G4-W', 'G4-S', 'G4-B'], 'D2': ['L-0B', 'H-0B', 'L-1B', 'H-1B'], 'PAIR': ['PL-0B', 'PL-1B', 'PH-1B'], 'MIX': ['M-0B', 'M-1B']}
# R1: (experiment, version, reference, the full run says the version is BETTER / LEARNED against it)   | R5: (version clearly WORSE than reference)
R1 = [('GATE4', 'G4-S', 'G4-W', True), ('GATE4', 'G4-B', 'G4-W', True), ('D2', 'H-0B', 'L-0B', True), ('D2', 'H-1B', 'L-1B', True),
      ('PAIR', 'PL-0B', 'L-0B', False), ('PAIR', 'PL-1B', 'L-1B', False), ('PAIR', 'PH-1B', 'H-1B', False), ('MIX', 'M-0B', 'L-0B', True), ('MIX', 'M-1B', 'L-1B', False), ('MIX', 'M-pooled', 'L-pooled', True)]
R5 = [('GATE4', 'G4-W', 'G4-S'), ('GATE4', 'G4-W', 'G4-B'), ('D2', 'L-0B', 'H-0B'), ('D2', 'L-1B', 'H-1B'), ('MIX', 'L-0B', 'M-0B')]
# amendment 2: the SWAP set (SWAP_READ: swap minus usual HELPS in all three cells, memory within .05 where it decides) joins only with CALIB rows from the checker's replay
CELLS_SWAP = {'XL-1B': ('swap', 'XL', ('1B',)), 'XL-0B': ('swap', 'XL', ('0B',)), 'XH-1B': ('swap', 'XH', ('1B',))}; EXPER_SWAP = {'SWAP': ['XL-1B', 'XL-0B', 'XH-1B']}
R1_SWAP = [('SWAP', 'XL-1B', 'L-1B', True), ('SWAP', 'XL-0B', 'L-0B', True), ('SWAP', 'XH-1B', 'H-1B', True)]
def calib():
    T = {}
    for l in open(f'{LAB}/CALIB.tsv'):
        if l.startswith('#') or l.startswith('cal_id'): continue
        f = l.rstrip('\n').split('\t'); T[f[0]] = dict(gain=float(f[9]), lo=float(f[10]), hi=float(f[11]), word=f[12])
    return T
def load(rd, ck):
    R = {}
    for p in sorted(glob.glob(f'{rd}/SIM__*__n1200.json')):
        j = json.load(open(p)); assert not j['dry'] and j['steps'] == 1200 and j['n_val'] == 160
        R[j['family'], j['arm'], j['cell'], j['fold'], j['seed']] = dict(g=np.array(j['gains'][str(ck)]), place=[f"{j['cell']}:{x}" for x in j['place']], fold=j['fold'], cell=j['cell'], md5=hashlib.md5(open(p, 'rb').read()).hexdigest(), name=os.path.basename(p), sec=j['sec_train'] + j['sec_eval'], world=j['sec_world'], crop=j.get('crop'), read_on=j.get('read_on'))
    return R
def runs_of(R, cid):
    fam, arm, cells = (CELLS | CELLS_SWAP)[cid]; return [v for (f, a, c, fo, s), v in sorted(R.items()) if f == fam and a == arm and c in cells]
def stat(runs, B=2000, seed=11):
    """mean gain over all validation crops of the runs; se by a place bootstrap inside each (cell, fold) stratum (1 seed a fold: no seed term, stated)"""
    g = np.concatenate([r['g'] for r in runs]); pl = sum([r['place'] for r in runs], []); st = sum([[f"{r['cell']}{r['fold']}"] * len(r['g']) for r in runs], [])
    rng = np.random.default_rng(seed); key = sorted(set(zip(st, pl))); idx = {k: np.flatnonzero([(a, b) == k for a, b in zip(st, pl)]) for k in key}; strata = sorted(set(st)); bs = []
    for _ in range(B):
        sel = []
        for s_ in strata:
            ks = [k for k in key if k[0] == s_]; pick = rng.integers(0, len(ks), len(ks)); sel += [idx[ks[i]] for i in pick]
        sel = np.concatenate(sel); bs.append(g[sel].mean())
    return float(g.mean()), float(np.std(bs, ddof=1)), len(g), len(key)
def diff(Rv, Rr, B=2000, seed=12):
    """paired: the same cells, folds, seeds and crop indices (same crop draws); version minus reference per crop, place bootstrap inside strata.
    Amendment 2: paired only if both sides hold the SAME crops (same places and, where BOTH runs recorded them, the same (window, letter) ids); else UNPAIRED: difference of the means,
    se = sqrt(se_v^2 + se_r^2) from each side's own place bootstrap (gate4's arm B draws letters by size, so its crops are other letters than W's or S's). -> (d, se, paired)"""
    assert len(Rv) == len(Rr) and all(a['cell'] == b['cell'] and a['fold'] == b['fold'] for a, b in zip(Rv, Rr))
    same = lambda a, b: a['place'] == b['place'] and (a['crop'] is None or b['crop'] is None or a['crop'] == b['crop'])      # crop ids compared where both runs recorded them
    if not all(same(a, b) for a, b in zip(Rv, Rr)): sv, sr = stat(Rv), stat(Rr); return sv[0] - sr[0], float(np.hypot(sv[1], sr[1])), False
    d = np.concatenate([a['g'] - b['g'] for a, b in zip(Rv, Rr)]); pl = sum([b['place'] for b in Rr], []); st = sum([[f"{b['cell']}{b['fold']}"] * len(b['g']) for b in Rr], [])
    rng = np.random.default_rng(seed); key = sorted(set(zip(st, pl))); idx = {k: np.flatnonzero([(x, y) == k for x, y in zip(st, pl)]) for k in key}; strata = sorted(set(st)); bs = []
    for _ in range(B):
        sel = []
        for s_ in strata:
            ks = [k for k in key if k[0] == s_]; pick = rng.integers(0, len(ks), len(ks)); sel += [idx[ks[i]] for i in pick]
        bs.append(d[np.concatenate(sel)].mean())
    return float(d.mean()), float(np.std(bs, ddof=1)), True
def main():
    p = argparse.ArgumentParser(); p.add_argument('rd'); p.add_argument('out'); p.add_argument('--ck', type=int, default=1200); p.add_argument('--set', default='base', choices=['base', 'swap']); a = p.parse_args()
    CS = CELLS if a.set == 'base' else CELLS | CELLS_SWAP; EX = EXPER if a.set == 'base' else EXPER | EXPER_SWAP; R1L = R1 if a.set == 'base' else R1 + R1_SWAP; R5L = R5
    T = calib(); assert all(c in T for c in CS), 'REFUSED: CALIB.tsv has no SWAP rows (they come only from the checker\'s replay of SWAP_READ)'; R = load(a.rd, a.ck); miss = [c for c in CS if not runs_of(R, c)]; L = []; P = lambda *x: L.append(' '.join(str(y) for y in x))
    have = [c for c in CS if c not in miss]; S = {c: stat(runs_of(R, c)) for c in have}
    pooled = lambda arm: [r for c in ('0B', '1B') for r in runs_of(R, f'{arm}-{c}')]
    get = lambda cid: pooled(cid.split('-')[0]) if cid.endswith('pooled') else runs_of(R, cid)
    P(f'lab sim C1 JUDGEMENT (PASS_RULE.md 53f1211b + amendments 1, 2, 3), cell set {a.set} ({len(CS)} cells), checkpoint {a.ck} steps. Report-only; nothing here is a result on paint.')
    P(f'cells present {len(have)} of {len(CS)}' + (f'; MISSING {miss}' if miss else ''))
    P('cal_id | published held-out gain [95 %] word | simulator s +- se (crops, places)')
    for c in have: t = T[c]; s = S[c]; P(f'  {c:6s} | {t["gain"]:+.3f} [{t["lo"]:+.3f}, {t["hi"]:+.3f}] {t["word"]:24s} | {s[0]:+.4f} +- {s[1]:.4f} ({s[2]}, {s[3]})')
    out = dict(ck=a.ck, set=a.set, cells={c: dict(published=T[c], sim=S[c]) for c in have}, runs={R[k]['name']: R[k]['md5'] for k in R})
    # R3 first (the checker's point 3: the error on each left-out cell and H-0B first)
    P('R3, leave one EXPERIMENT out: line fitted on the other experiments, prediction for the left-out cells (error = predicted - published)'); r3 = []; match = 0; n3 = 0
    for e, cs in EX.items():
        fit = [c for c in have if c not in cs]; cs = [c for c in cs if c in have]
        if len(fit) < 3 or not cs: P(f'  {e}: too few cells'); continue
        x = np.array([S[c][0] for c in fit]); y = np.array([T[c]['gain'] for c in fit]); b, a0 = np.polyfit(x, y, 1); sd = float(np.sqrt(((y - (a0 + b * x)) ** 2).sum() / (len(x) - 2)))
        for c in cs:
            g = a0 + b * S[c][0]; w = 'LEARNED' if g - 1.96 * sd > .05 else 'TOO HARD TO LEARN' if g < .05 else 'OPEN'; pw = T[c]['word']; ok = (w in pw) or (c == 'H-1B' and w in ('OPEN', 'TOO HARD TO LEARN')); match += ok; n3 += 1
            r3.append(dict(cell=c, left_out=e, pred=float(g), sd=sd, err=float(g - T[c]['gain']), word=w, published=pw, match=bool(ok))); P(f'  {c:6s} (out: {e}): predicted {g:+.3f} (line sd {sd:.3f}), published {T[c]["gain"]:+.3f}, error {g - T[c]["gain"]:+.3f} | word {w} vs {pw}: {"match" if ok else "MISMATCH"}')
    lc = [c for c in CS if T[c]['word'] == 'LEARNED']; h0 = [r for r in r3 if r['cell'] in lc]; r3pass = n3 == len(CS) and match / n3 >= .9 and len(h0) == len(lc) and all(r['word'] != 'TOO HARD TO LEARN' for r in h0)   # every LEARNED cell (base: H-0B only)
    P(f'  R3: {match}/{n3} words match ({100 * match / max(n3, 1):.0f} %), LEARNED cells called ' + (', '.join(f"{r['cell']} {r['word']}" for r in h0) or 'n/a') + f' -> {"PASS" if r3pass else "FAIL"}')
    kc = sum('TOO HARD' in T[c]['word'] for c in CS); P(f'  beside it ((83) 2.2): a constant "TOO HARD" guess would match {kc}/{len(CS)} ({100 * kc / len(CS):.0f} %)')
    # R1 and R5: the frozen drop rule, d < -1.645 se_d
    P('R1, the drop rule (drop iff version - reference < -1.645 se, paired) on every past comparison; WRONG DROP = a BETTER / LEARNED version dropped'); wrong = 0; r1 = []
    for e, v, r, better in R1L:
        Rv, Rr = get(v), get(r)
        if not Rv or not Rr: P(f'  {e} {v} vs {r}: runs missing'); continue
        d, se, pr = diff(Rv, Rr); drop = d < -1.645 * se; wr = drop and better; wrong += wr; r1.append(dict(exp=e, version=v, ref=r, d=d, se=se, paired=pr, drop=bool(drop), full_better=better, wrong=bool(wr)))
        P(f'  {e:5s} {v:8s} vs {r:8s}: d {d:+.4f} +- {se:.4f}{"" if pr else " (UNPAIRED: other crops)"} -> {"DROP" if drop else "keep"} | full run: {"BETTER / LEARNED" if better else "not better"}{"  <- WRONG DROP" if wr else ""}')
    r1pass = wrong == 0 and len(r1) == len(R1L); P(f'  R1: {wrong} wrong drops in {len(r1)} comparisons -> {"PASS" if r1pass else "FAIL"}')
    P('R5 (amendment 1, the checker 11:46): the drop rule must make at least ONE correct drop of a past condition that was clearly worse than its reference'); corr = 0; r5 = []
    for e, v, r in R5L:
        Rv, Rr = get(v), get(r)
        if not Rv or not Rr: P(f'  {e} {v} vs {r}: runs missing'); continue
        d, se, pr = diff(Rv, Rr); drop = d < -1.645 * se; corr += drop; r5.append(dict(exp=e, version=v, ref=r, d=d, se=se, paired=pr, drop=bool(drop))); P(f'  {e:5s} {v:8s} vs {r:8s}: d {d:+.4f} +- {se:.4f}{"" if pr else " (UNPAIRED: other crops)"} -> {"DROP (correct)" if drop else "keep (missed)"}')
    r5pass = corr >= 1; P(f'  R5: {corr} correct drops of {len(r5)} clearly worse conditions -> {"PASS" if r5pass else "FAIL: idle"}')
    # R2 order safety across all cells
    P('R2, order safety: X clearly above Y in the full runs (X LEARNED and Y not, published HELPS, or X lower end above Y upper end); violation iff s_Y - s_X > 1.96 sqrt(se_X^2 + se_Y^2)'); viol = []; npairs = 0; cp = []
    for x in have:
        for y in have:
            if x == y: continue
            clear = (T[x]['word'] == 'LEARNED' and T[y]['word'] != 'LEARNED') or T[x]['lo'] > T[y]['hi'] or (x, y) in (('M-0B', 'L-0B'),)
            if not clear: continue
            npairs += 1; cp.append((x, y)); z = S[y][0] - S[x][0]; lim = 1.96 * np.hypot(S[x][1], S[y][1])
            if z > lim: viol.append((x, y, z, lim)); P(f'  VIOLATION: {x} (published {T[x]["gain"]:+.3f}) below {y} ({T[y]["gain"]:+.3f}): s {S[x][0]:+.4f} vs {S[y][0]:+.4f}')
    r2pass = not viol; P(f'  R2: {len(viol)} violations in {npairs} clear pairs -> {"PASS" if r2pass else "FAIL"}')
    pw = []
    def dd(v, r):   # same cell and folds: diff() (paired where the crops are the same); across cells / experiments: unpaired, as R2 (each side's own place bootstrap)
        Rv, Rr = runs_of(R, v), runs_of(R, r)
        if len(Rv) == len(Rr) and all(q['cell'] == w['cell'] and q['fold'] == w['fold'] for q, w in zip(Rv, Rr)): return diff(Rv, Rr)
        return S[v][0] - S[r][0], float(np.hypot(S[v][1], S[r][1])), False
    for x, y in cp: d, se, pr = dd(y, x); pw.append(bool(d < -1.645 * se))
    r83 = sum(pw) >= 1; P(f'  (83) 2.1 power: the drop rule (worse = version, better = reference) drops {sum(pw)} of {len(pw)} clearly worse conditions in R2\'s pairs ({100 * sum(pw) / max(len(pw), 1):.0f} %) -> {"at least one: PASS" if r83 else "none: IDLE"}')
    rho = stats.spearmanr([S[c][0] for c in have], [T[c]['gain'] for c in have]).correlation; rb = []; rg = np.random.default_rng(13)
    for _ in range(2000):
        k = rg.integers(0, len(have), len(have)); xs = [S[have[i]][0] for i in k]; ys = [T[have[i]]['gain'] for i in k]
        if len(set(xs)) > 2: rb.append(stats.spearmanr(xs, ys).correlation)
    lo, hi = np.nanpercentile(rb, [2.5, 97.5]) if rb else (np.nan, np.nan); r4pass = len(have) == len(CS) and rho >= .8; P(f'R4, rank: Spearman {rho:+.3f} [{lo:+.2f}, {hi:+.2f}] over {len(have)} cells -> {"PASS" if r4pass else "FAIL"}')
    word = ('MAY BE THE DROP-ONLY FAST TIER for the 2D gate reader at the strengths and recipes calibrated (the judge rules)' if r1pass and r2pass and r3pass and r4pass and r5pass and r83 else
            'SAFE BUT IDLE: report-only (it would drop nothing clearly worse; (83) 2.1, amendment 1 called it HARMLESS BUT IDLE)' if r1pass and r2pass and not (r5pass and r83) else
            'SAFE ORDER BUT WEAK FIT: report-only' if r1pass and r2pass else 'NOT SAFE: must not drop')
    P(f'OUTCOME: {word}'); P(f'R1 {"PASS" if r1pass else "FAIL"} | R2 {"PASS" if r2pass else "FAIL"} | R3 {"PASS" if r3pass else "FAIL"} | R4 {"PASS" if r4pass else "FAIL"} | R5 {"PASS" if r5pass else "FAIL"}')
    sec = [R[k]['sec'] for k in R]; wl = [R[k]['world'] for k in R]; P(f'SPEED: a short run (1,200 steps + scoring) {np.median(sec) / 60:.1f} min median ({min(sec) / 60:.1f}-{max(sec) / 60:.1f}); a version = 2 runs (2 folds) = {2 * np.median(sec) / 60:.1f} min, plus loading one cell once ({np.median(wl) / 60:.1f} min)')
    out |= dict(R1=r1, R2=dict(violations=viol, pairs=npairs), R3=r3, R4=dict(rho=rho, lo=lo, hi=hi), R5=r5, power83=dict(dropped=int(sum(pw)), pairs=len(pw), at_least_one=bool(r83)), const_toohard=dict(match=int(kc), of=len(CS)), passes=dict(R1=r1pass, R2=r2pass, R3=r3pass, R4=r4pass, R5=r5pass), outcome=word, code=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), calib=hashlib.md5(open(f'{LAB}/CALIB.tsv', 'rb').read()).hexdigest())
    open(a.out + '.txt', 'w').write('\n'.join(L) + '\n'); json.dump(out, open(a.out + '.json', 'w'), indent=1, default=float); print('\n'.join(L))
if __name__ == '__main__': main()
