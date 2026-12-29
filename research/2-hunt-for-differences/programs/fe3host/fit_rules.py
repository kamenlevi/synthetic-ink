"""lab fe3host (the test rulesf952b17, item 6): the PRE-FILED rules. Fit on fold 0 only, frozen, predict fold 1; then (only after the checker's check) judge.
TARGETS (7 numbers): G5 K area; G6 context share; G8 core dose; G9 the E4-aligned profile at o = -1, 0, +1, +2 (each offset its own number, its own band).
HOST STATISTICS (host.py, label- and teacher-free, CT + papyrus mask): HG host grey at r+1..r+2; SC surface step (log); TX fine texture. Per cell = mean over places of the cell's TRAIN half.
RULES, each with ONE free parameter per target number, fitted on fold 0 = the two cells 0A, 0B (pooled only as the mean of the two cell values, (237) 3):
  R1 CONST    t = k                          k = mean(t_0A, t_0B)                              (host-blind baseline: are fold 1's targets simply fold 0's?)
  R2 INVGREY  G8, G9: t = a / HG             a = mean(t_0A * HG_0A, t_0B * HG_0B)              (a fixed added ink density gives a log ratio ~ density / host grey)
              G5, G6: as R1 (no teacher-free host statistic is tied to letter size or crowding a priori)
  R3 STEP     G8, G9: t = b * |SC|           b = mean(t_0A / |SC_0A|, t_0B / |SC_0B|)          (ink contrast scales with the papyrus' own surface step)
              G5, G6: as R1
SUCCESS, per fold-1 cell (1A from 1A's train half, 1B from 1B's) and per target number: PASS if the frozen prediction lies inside the measured 95 % interval (4000 place draws, seed 59)
  OR within the gate band's half-width of the measured value. Half-widths: G5 238; G6 .05; G8 .048; G9 .028 / .030 / .0405 / .0435 (o = -1 / 0 / +1 / +2).
WORDS, per rule, on the PRIMARY (0139), both cells: RULE FAILS if any target number in either cell fails both tests; else UNRESOLVED if any measured 95 % interval is wider than
  its gate band (G5 476; G6 .10; G8 .096; G9 .056 / .060 / .081 / .087); else RULE TRANSFERS. Beside lines (00P2, 0814) get the same computation, no word.

       fit_rules.py judge OUT.json T_1A.json T_1B.json             (ONLY after the checker's check of the prefile: fold-1 measured targets -> PASS / words)"""
import os, sys, json
import numpy as np
TG = ['G5', 'G6', 'G8', 'G9-1', 'G9+0', 'G9+1', 'G9+2']; HOSTED = ['G8', 'G9-1', 'G9+0', 'G9+1', 'G9+2']
HALF = {'G5': 238., 'G6': .05, 'G8': .048, 'G9-1': .028, 'G9+0': .030, 'G9+1': .0405, 'G9+2': .0435}; BAND = {k: 2 * v for k, v in HALF.items()}
SCROLLS = {'0139': 'PHerc0139', '0814': 'PHerc0814', '00P2': 'PHerc0500P2'}
def flat(T):
    """meas_targets.targets() output -> {target: (value, ci95)}"""
    if 'G5' not in T: return {}
    o = {'G5': (T['G5']['v'], T['G5']['ci95']), 'G6': (T['G6']['v'], T['G6']['ci95']), 'G8': (T['G8']['v'], T['G8']['ci95'])}
    for k in ('-1', '+0', '+1', '+2'): o[f'G9{k}'] = (T['G9'][k]['v'], T['G9'][k]['ci95'])
    return o
def fit(t0, h0):
    """t0[cell][target] values for 0A, 0B; h0[cell] = dict(HG, SC) -> parameters per rule and target"""
    P = {'R1': {}, 'R2': {}, 'R3': {}}
    for k in TG:
        v = [t0[c][k] for c in ('0A', '0B')]; P['R1'][k] = float(np.mean(v))
        P['R2'][k] = float(np.mean([t0[c][k] * h0[c]['HG'] for c in ('0A', '0B')])) if k in HOSTED else P['R1'][k]
        P['R3'][k] = float(np.mean([t0[c][k] / abs(h0[c]['SC']) for c in ('0A', '0B')])) if k in HOSTED else P['R1'][k]
    return P
def predict(P, h):
    out = {}
    for r in P:
        out[r] = {}
        for k in TG:
            if r == 'R1' or k not in HOSTED: out[r][k] = P[r][k]
            elif r == 'R2': out[r][k] = P[r][k] / h['HG']
            else: out[r][k] = P[r][k] * abs(h['SC'])
    return out
def judge_cell(pred, meas):
    res = {}
    for k in TG:
        v, ci = meas[k]; p = pred[k]; inci = bool(ci[0] <= p <= ci[1]); inh = bool(abs(p - v) <= HALF[k]); wide = bool(ci[1] - ci[0] > BAND[k])
        res[k] = dict(pred=p, meas=v, ci95=ci, in_ci=inci, in_half=inh, passed=inci or inh, ci_wider_than_band=wide)
    return res
def word(cells):
    if any(not r['passed'] for c in cells for r in c.values()): return 'RULE FAILS'
    if any(r['ci_wider_than_band'] for c in cells for r in c.values()): return 'UNRESOLVED'
    return 'RULE TRANSFERS'
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'fit':
        F0 = json.load(open(sys.argv[2])); H = json.load(open(sys.argv[3])); R = dict(code=__import__('hashlib').md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), inputs=dict(fold0=sys.argv[2], host=sys.argv[3]), lines={})
        for ln, sc in SCROLLS.items():
            t0 = {c: {k: v[0] for k, v in flat(F0[f'{c} {ln}']).items()} for c in ('0A', '0B') if flat(F0.get(f'{c} {ln}', {}))}
            h = {c: H['cells'][c]['scroll'].get(sc) for c in ('0A', '0B', '1A', '1B')}
            if ln == '0139':
                P = fit(t0, h)
            # beside lines: the FROZEN 0139 parameters applied to the line's own fold-1 host statistics (fold 0 is too small to fit 0814 / 00P2: 1-9 places)
            pr = {c: (predict(P, h[c]) if h[c] else None) for c in ('1A', '1B')}
            R['lines'][ln] = dict(fold0_targets=t0, host={c: ({k: h[c][k] for k in ('HG', 'SC', 'TX', 'places', 'windows')} if h[c] else None) for c in h}, pred=pr)
        R['params'] = P; json.dump(R, open(sys.argv[4], 'w'), indent=1)
        for ln, L in R['lines'].items():
            for c in ('1A', '1B'):
                if L['pred'][c]: print(f'{ln} {c} host HG {L["host"][c]["HG"]:.2f} SC {L["host"][c]["SC"]:+.4f} ({L["host"][c]["places"]} places): ' + ' | '.join(f'{r}: ' + ' '.join(f'{k} {L["pred"][c][r][k]:.4g}' for k in TG) for r in ('R1', 'R2', 'R3')))
        print('params', json.dumps(P)); print(sys.argv[4], __import__('hashlib').md5(open(sys.argv[4], 'rb').read()).hexdigest())
    elif mode == 'judge':
        R = json.load(open(sys.argv[2])); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import meas_targets as M; T1 = {'1A': json.load(open(sys.argv[3])), '1B': json.load(open(sys.argv[4]))}; OUT = {}
        for ln, sc in SCROLLS.items():
            meas = {c: flat(M.targets(T1[c], [sc])) for c in ('1A', '1B')}; L = R['lines'][ln]; OUT[ln] = {}
            for r in ('R1', 'R2', 'R3'):
                cells = {c: judge_cell(L['pred'][c][r], meas[c]) for c in ('1A', '1B') if meas[c] and L['pred'][c]}
                OUT[ln][r] = dict(cells=cells, word=(word(list(cells.values())) if len(cells) == 2 else 'UNRESOLVED (a cell has no letters)') + ('' if ln == '0139' else ' [beside, no word]'))
                print(f'{ln} {r}: {OUT[ln][r]["word"]}; ' + ' || '.join(f'{c}: ' + ' '.join(f'{k} {"P" if x["passed"] else "F"}{"w" if x["ci_wider_than_band"] else ""}' for k, x in cl.items()) for c, cl in cells.items()))
        json.dump(OUT, open(sys.argv[2].replace('.json', '_JUDGED.json'), 'w'), indent=1)
