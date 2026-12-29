"""lab sim C4: the prediction model (no training), PASS_RULE.md 53f1211b §0 + amendment 1. Features named by lab sim2 before any real output (FEATURES_NAMED.md db46636a: F1 obs_gain, F2 letter_dprime_q).
Model: full-run held-out gain = a + b1 F1 (+ b2 F2), least squares, fitted LEAVE ONE EXPERIMENT OUT; every cell's number is a prediction from a fit that never saw its experiment.
Judged with analyze.py's rule: R3 words / errors on unfitted cells, R4 Spearman of the out-of-experiment predictions, R1 / R5 the drop rule on predictions (se = the fit's residual sd,
unpaired: conservative), R2 order safety. 'What to improve' = the fitted coefficients, printed as hypotheses only.
"""
import sys, json, argparse, hashlib, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analyze as AN
def read_features(p):
    rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip() and not l.startswith('#')]; h = rows[0]; return {r[0]: {k: float(v) for k, v in zip(h[1:], r[1:]) if v not in ('', 'nan')} for r in rows[1:]}
def main():
    p = argparse.ArgumentParser(); p.add_argument('feat'); p.add_argument('out'); p.add_argument('--features', default='F1,F2'); a = p.parse_args(); fs = a.features.split(',')
    T = AN.calib(); F = read_features(a.feat); have = [c for c in AN.CELLS if c in F and all(k in F[c] for k in fs)]; L = []; P = lambda *x: L.append(' '.join(str(y) for y in x))
    P(f'lab sim C4 PREDICTION MODEL (no training), features {fs} from {a.feat} md5 {hashlib.md5(open(a.feat, "rb").read()).hexdigest()}; cells {len(have)} of {len(AN.CELLS)}. Report-only.')
    X = lambda cs: np.column_stack([np.ones(len(cs))] + [[F[c][k] for c in cs] for k in fs]); pred = {}; sd = {}; coef = {}
    for e, cs in AN.EXPER.items():
        fit = [c for c in have if c not in cs]; out = [c for c in cs if c in have]
        if len(fit) < len(fs) + 2 or not out: continue
        y = np.array([T[c]['gain'] for c in fit]); B, *_ = np.linalg.lstsq(X(fit), y, rcond=None); r = y - X(fit) @ B; s = float(np.sqrt((r ** 2).sum() / (len(fit) - len(fs) - 1))); coef[e] = B.tolist()
        for c, g in zip(out, X(out) @ B): pred[c] = float(g); sd[c] = s
    cs = [c for c in have if c in pred]; match = 0
    P('R3, each cell predicted by a fit that left its experiment out (error = predicted - published):')
    for c in cs:
        g, s = pred[c], sd[c]; w = 'LEARNED' if g - 1.96 * s > .05 else 'TOO HARD TO LEARN' if g < .05 else 'OPEN'; ok = (w in T[c]['word']) or (c == 'H-1B' and w in ('OPEN', 'TOO HARD TO LEARN')); match += ok
        P(f'  {c:6s}: predicted {g:+.3f} (fit sd {s:.3f}), published {T[c]["gain"]:+.3f}, error {g - T[c]["gain"]:+.3f} | {w} vs {T[c]["word"]}: {"match" if ok else "MISMATCH"}')
    h0 = pred.get('H-0B'); r3 = len(cs) == len(AN.CELLS) and match / max(len(cs), 1) >= .9 and h0 is not None and h0 >= .05; P(f'  R3: {match}/{len(cs)} words, H-0B predicted {h0} -> {"PASS" if r3 else "FAIL"}')
    rho = stats.spearmanr([pred[c] for c in cs], [T[c]['gain'] for c in cs]).correlation if len(cs) > 3 else float('nan'); r4 = len(cs) == len(AN.CELLS) and rho >= .8; P(f'R4, Spearman of out-of-experiment predictions {rho:+.3f} -> {"PASS" if r4 else "FAIL"}')
    get = lambda cid: (np.mean([pred[c] for c in (cid.replace('pooled', '0B'), cid.replace('pooled', '1B'))]), np.mean([sd[c] for c in (cid.replace('pooled', '0B'), cid.replace('pooled', '1B'))])) if cid.endswith('pooled') else (pred[cid], sd[cid])
    wrong = 0; P('R1, drop rule on predictions (drop iff pred_V - pred_R < -1.645 sqrt(sd_V^2 + sd_R^2), unpaired):')
    for e, v, r, better in AN.R1:
        try: (gv, sv), (gr, sr) = get(v), get(r)
        except KeyError: P(f'  {v} vs {r}: missing'); continue
        d = gv - gr; drop = d < -1.645 * np.hypot(sv, sr); wrong += drop and better; P(f'  {e:5s} {v:8s} vs {r:8s}: d {d:+.4f} -> {"DROP" if drop else "keep"}{"  <- WRONG DROP" if drop and better else ""}')
    corr = 0; P('R5, correct drops of clearly worse conditions:')
    for e, v, r in AN.R5:
        try: (gv, sv), (gr, sr) = get(v), get(r)
        except KeyError: continue
        d = gv - gr; drop = d < -1.645 * np.hypot(sv, sr); corr += drop; P(f'  {e:5s} {v:8s} vs {r:8s}: d {d:+.4f} -> {"DROP (correct)" if drop else "keep (missed)"}')
    viol = 0
    for x in cs:
        for y in cs:
            if x != y and ((T[x]['word'] == 'LEARNED' and T[y]['word'] != 'LEARNED') or T[x]['lo'] > T[y]['hi'] or (x, y) == ('M-0B', 'L-0B')) and pred[y] - pred[x] > 1.96 * np.hypot(sd[x], sd[y]): viol += 1; P(f'  R2 VIOLATION {x} below {y}')
    r1, r2, r5 = wrong == 0, viol == 0, corr >= 1
    word = ('MAY BE THE DROP-ONLY FAST TIER (the judge rules)' if r1 and r2 and r3 and r4 and r5 else 'HARMLESS BUT IDLE: report-only' if r1 and r2 and not r5 else 'SAFE ORDER BUT WEAK FIT: report-only' if r1 and r2 else 'NOT SAFE: must not drop')
    P(f'R1 {"PASS" if r1 else "FAIL"} ({wrong} wrong drops) | R2 {"PASS" if r2 else "FAIL"} ({viol}) | R3 {"PASS" if r3 else "FAIL"} | R4 {"PASS" if r4 else "FAIL"} | R5 {"PASS" if r5 else "FAIL"} ({corr} correct drops)'); P(f'OUTCOME C4: {word}')
    P('WHAT TO IMPROVE (hypotheses only, never a claim): coefficients [intercept, ' + ', '.join(fs) + '] per left-out experiment: ' + '; '.join(f'{e}: ' + ', '.join(f'{b:+.3f}' for b in B) for e, B in coef.items()))
    open(a.out + '.txt', 'w').write('\n'.join(L) + '\n'); json.dump(dict(features=fs, pred=pred, sd=sd, coef=coef, rho=rho, passes=dict(R1=r1, R2=r2, R3=r3, R4=r4, R5=r5), outcome=word, code=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()), open(a.out + '.json', 'w'), indent=1, default=float); print('\n'.join(L))
if __name__ == '__main__': main()
