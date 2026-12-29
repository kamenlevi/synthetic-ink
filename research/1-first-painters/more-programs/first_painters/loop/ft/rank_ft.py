"""loop/ft/rank_ft.py: the test page, the nine candidate painters of rounds 1 and 2 against today's painter (DVA4) with the CALIBRATED short fine-tune. P4A even letters, dose 4, three starts. Read once.
  rank GO CALIB.json PINS.txt OUT S511 S512 S513 R511 R512 R513     S = the calibration's P4A score files (hold DVA4), R = the candidates' (score_ft.py, tags START and <CAND>_p<s>_b<s>)
  selftest"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import read_ft2 as F, numpy as np; from scipy import stats
Q = F.Q; ME = os.path.abspath(__file__); BBS = F.BBS; Q.md5f(F.__file__) == 'b9f53bdf8b40a349e053a2725279a878' or Q.stop('read_ft2.py')
CAND = {'v4ro1': 'r1', 'v6apart': 'r1', 'v7new': 'r1', 'v7wt': 'r1', 'v7turn': 'r1', 'r2deep2': 'r2', 'r2deep1': 'r2', 'r2jit': 'r2', 'r2even': 'r2'}; TEACH = 'DVA4'
def rank(S, pl, slope, miss):
    """S[name] = starts x letters. Gap = candidate - DVA4, mean over the starts, x the calibration's scale. Start spread pooled over the nine gaps (18 df); the t factor is shared over the nine comparisons (Bonferroni)."""
    slope > 0 or Q.stop('the scale is not above 0'); Z = Q.Places(pl); E = {c: np.array([Z.f(v) for v in S[c] - S[TEACH]]) for c in CAND}; vb = float(np.mean([np.var(e, ddof=1) for e in E.values()])); n = len(BBS); df = len(CAND) * (n - 1); t = float(stats.t.ppf(1 - .05 / (2 * len(CAND)), df)); R = {}
    for c, e in E.items():
        se = float(np.sqrt(Z.sd((S[c] - S[TEACH]).mean(0)) ** 2 + vb / n)); g, h = float(e.mean()) * slope, t * se * slope; R[c] = dict(round=CAND[c], gap=g, lo=g - h, hi=g + h, hw=h, each=[float(x) * slope for x in e], word='BETTER' if g - h > 0 else 'WORSE' if g + h < 0 else 'NO DIFFERENCE SHOWN', one_way=bool(len({np.sign(x) for x in e}) == 1))
    o = sorted(R, key=lambda c: -R[c]['gap']); top = o[0]; p = R[top]; hp = float(np.hypot(1.96 * p['hw'] / t, 1.96 * miss)); return dict(order=o, rows=R, t=t, slope=slope, pick=top if p['gap'] > 0 else None, prediction=dict(what=f'{top} - {TEACH} in the full test', value=p['gap'], lo=p['gap'] - hp, hi=p['gap'] + hp, miss=miss))
def show(J):
    L = [f"{i + 1}. {c} ({J['rows'][c]['round']}): {J['rows'][c]['gap']:+.4f} [{J['rows'][c]['lo']:+.4f}, {J['rows'][c]['hi']:+.4f}] {J['rows'][c]['word']}; starts {' / '.join(f'{x:+.4f}' for x in J['rows'][c]['each'])}" for i, c in enumerate(J['order'])]; p = J['prediction']
    L += [f"PICK: {J['pick']} (largest gap; a pick is a candidate for the paid test, never an adoption)" if J['pick'] else "PICK: none; no candidate is above today's painter", f"PREDICTION filed: {p['what']} {p['value']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]"]; return L
def main(go, cal, pins, out, *fs):
    F.ME = ME; F.lock(go, 'FT RANKING MAY BE READ'); os.path.exists(out + '.json') and Q.stop('read once already'); C = json.load(open(cal)); C['code'] == Q.md5f(F.__file__) or Q.stop('the calibration was not read by read_ft2.py b9f53bdf'); C['word'] == 'CALIBRATED' or Q.stop('NOT CALIBRATED: these readers are never scored'); pin = open(pins).read()
    X, Y = [F.load(f, 'P4A') for f in fs[:3]], [F.load(f, 'P4A') for f in fs[3:]]; [x[2] for x in X] == list(BBS) == [y[2] for y in Y] or Q.stop('the three starts'); pl = X[0][1]
    for x, y, f in zip(X, Y, fs[3:]):
        (x[1] == pl).all() and (y[1] == pl).all() or Q.stop('other letters'); np.abs(x[0]['START'] - y[0]['START']).max() <= 1e-4 or Q.stop('CONTROL: the untouched start reader does not score the same in both files'); z = np.load(f, allow_pickle=False); all(n == 'START' or str(w) in pin for n, w in zip(z['names'].tolist(), z['weight'].tolist())) or Q.stop('a candidate\'s weights are not the pinned ones')
    S = {c: np.stack([y[0][f'{c}_p{s}_b{s}'] for y, s in zip(Y, BBS)]) for c in CAND}; S[TEACH] = np.stack([x[0][f'{TEACH}_p{s}_b{s}'] for x, s in zip(X, BBS)]); J = rank(S, pl, float(C['slope']), float(C['loo'])); L = show(J); print('\n'.join(L)); open(out + '.log', 'w').write('\n'.join(L) + '\n'); json.dump(dict(J, code=Q.md5f(ME), calib=Q.md5f(cal)), open(out + '.json', 'x'), indent=1)
def selftest():
    pl = np.array([f'p{i // 10}' for i in range(800)]); b = np.random.default_rng(1).normal(0, .05, 800); N = list(CAND); ok = []
    def world(r, tr, noise=.002): return {c: np.stack([b + tr.get(c, 0.) + r.normal(0, noise) + r.normal(0, .02, 800) for _ in BBS]) for c in N + [TEACH]}
    J = rank(world(np.random.default_rng(0), {N[3]: .03, N[5]: -.03}), pl, 2., .01); ok += [J['pick'] == N[3], J['rows'][N[3]]['word'] == 'BETTER', J['rows'][N[5]]['word'] == 'WORSE', J['order'][-1] == N[5], abs(J['rows'][N[3]]['gap'] - .06) < .02]; print('\n'.join(show(J)[:3]))
    k = sum(any(v['word'] != 'NO DIFFERENCE SHOWN' for v in rank(world(np.random.default_rng([7, i]), {}), pl, 2., .01)['rows'].values()) for i in range(200)); ok.append(k <= 20); print('nine equal painters: a false word in', k, 'of 200 made-up worlds (aim 10)')
    J = rank(world(np.random.default_rng(3), {c: -.03 for c in N}), pl, 2., .01); ok.append(J['pick'] is None); print('RANK SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
if __name__ == '__main__': sys.exit(0 if selftest() else 1) if sys.argv[1] == 'selftest' else main(*sys.argv[2:])
