"""read_ftr.py: the test page, one reading. Three gaps on the same P4A even letters, raw screen units, three starts; error from places and starts (start spread pooled over the three gaps, 6 degrees of freedom). TWIN - BASE decides, at its own 95 %; the two beside share another 95 %.
  read GO OUT S511 S512 S513 | selftest"""
import sys, os, json; sys.path.insert(0, 'LABS/first_painters/loop/ft'); import read_ft2 as F, numpy as np; from scipy import stats
Q = F.Q; Q.md5f(F.__file__) == 'b9f53bdf8b40a349e053a2725279a878' or Q.stop('read_ft2.py'); ME = os.path.abspath(__file__); F.ME = ME
GAPS = (('TWIN', 'BASE', 'balancing the twins'), ('NONE', 'PUB', 'seeing Paris 4 papyrus and paint without labels'), ('BASE', 'PUB', "today's paint as trained today"))
def gaps(S, pl):
    Z = Q.Places(pl); D = {(a, b): S[a] - S[b] for a, b, _ in GAPS}; E = {k: np.array([Z.f(v) for v in d]) for k, d in D.items()}; vb = float(np.mean([np.var(e, ddof=1) for e in E.values()])); o = {}
    for k, e in E.items(): h = float(stats.t.ppf(1 - (.05 / 2 if k == ('TWIN', 'BASE') else .05 / 4), 6)) * float(np.sqrt(Z.sd(D[k].mean(0)) ** 2 + vb / 3)); g = float(e.mean()); o['%s - %s' % k] = dict(gap=g, lo=g - h, hi=g + h, each=[float(x) for x in e], word='ABOVE' if g - h > 0 else 'BELOW' if g + h < 0 else 'NO DIFFERENCE SHOWN')
    return o
def read(go, out, *fs):
    F.lock(go, 'LOSS TEST MAY BE READ'); os.path.exists(out + '.json') and Q.stop('read once already'); X = [F.load(f, 'P4A') for f in fs]; [x[2] for x in X] == list(F.BBS) or Q.stop('the three starts'); all((x[1] == X[0][1]).all() for x in X) or Q.stop('other letters')
    J = gaps({a: np.stack([x[0][f'DVA4.{a}_p{s}_b{s}'] for x, s in zip(X, F.BBS)]) for a in ('BASE', 'TWIN', 'NONE', 'PUB')}, X[0][1]); L = [f"{k} ({w}): {J[k]['gap']:+.4f} [{J[k]['lo']:+.4f}, {J[k]['hi']:+.4f}], starts {' / '.join(f'{x:+.4f}' for x in J[k]['each'])} -> {J[k]['word']}" for (a, b, w) in GAPS for k in [f'{a} - {b}']]
    print('\n'.join(L)); open(out + '.log', 'w').write('\n'.join(L) + '\n'); json.dump(dict(J, code=Q.md5f(ME)), open(out + '.json', 'x'), indent=1)
def selftest():
    g = np.arange(800) // 10; pl = np.array([f'p{i}' for i in g]); ok = []; A = ('BASE', 'TWIN', 'NONE', 'PUB'); R = np.random.default_rng
    def w(r, tr, sp=.004, st=.0064): return {a: np.stack([tr.get(a, 0.) + p + r.normal(0, st / 2 ** .5) + r.normal(0, .02, 800) for _ in range(3)]) for a in A for p in [r.normal(0, sp * (80 / 2) ** .5, 80)[g]]}          # sp = places error of a gap, st = spread of a gap from start to start (the control: .0090 and .0064 for AR - PUB, .0011 and .0029 for PUB - START)
    J = gaps(w(R(0), dict(TWIN=.08, BASE=.02)), pl); ok += [J['TWIN - BASE']['word'] == 'ABOVE', abs(J['TWIN - BASE']['gap'] - .06) < .02]; ok.append(gaps(w(R(1), dict(TWIN=-.06)), pl)['TWIN - BASE']['word'] == 'BELOW')
    X = [gaps(w(R([4, i]), {}), pl) for i in range(400)]; k = [sum(x['TWIN - BASE']['word'] != 'NO DIFFERENCE SHOWN' for x in X), sum(any(x[q]['word'] != 'NO DIFFERENCE SHOWN' for q in ('NONE - PUB', 'BASE - PUB')) for x in X)]; ok += [k[0] <= 32, k[1] <= 32]; print('four equal arms, 400 made-up worlds, false words (aim 20 each): deciding', k[0], '| beside', k[1])
    for sp, st in ((.002, .003), (.004, .0064), (.009, .0064)): print(f'places {sp}, starts {st}: a true gain is seen (raw units):', {t: sum(gaps(w(R([5, i]), dict(TWIN=t), sp, st), pl)['TWIN - BASE']['word'] == 'ABOVE' for i in range(200)) / 200 for t in (.01, .0175, .035)})
    print('FTR SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
if __name__ == '__main__': sys.exit(0 if selftest() else 1) if sys.argv[1] == 'selftest' else read(*sys.argv[2:])
