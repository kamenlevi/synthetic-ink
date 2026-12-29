"""lab fasteval rank.py: rank new painters against today's (DVA4) with the CALIBRATED screen (the test page section 6). It only ranks; adopting a painter needs the deciding test.
Fixed before any score. P4A even letters. Each painter: 200 batches at seeds 511 AND 512, the same real crops and host spots as DVA4's; its screen value is the mean over the two seeds.
Gap = painter - DVA4, times the calibration's slope, in full-test units. Interval: places + readers + left-out batch blocks (probe.table), at 95 % shared over all gaps printed (Bonferroni).
WORD: BETTER / WORSE only if that interval leaves 0, else NO DIFFERENCE SHOWN. PREDICTION for the deciding test: the gap, with the calibration's leave-one-arm-out miss added.
CONTROL (must pass or nothing prints): DVA4's own dv.py and dials sent down the NEW path (stream NEW=DVA4new:DIR:DIALS 511) give the trained DVA4's batch sums to 1 part in 100 000 (the cached crops are stored in float32).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe as Q, numpy as np, json, glob, itertools, statistics
Q.md5f(Q.__file__) == 'cbdbe6de73e5f8797881f7a268527358' or Q.stop('probe.py is not the checked cbdbe6de'); H = 'P4A'; SEEDS = (511, 512); ME = os.path.abspath(__file__)
def same(a, b, tol=1e-5): return all(np.abs(a[k] - b[k]).max() <= tol * np.abs(b[k]).max() for k in 'AB')
def word(v, hw): return 'BETTER' if v > hw else 'WORSE' if v < -hw else 'NO DIFFERENCE SHOWN'
def ranking(S, BL, pl, names, J):
    """S[arm] (3 readers, letters), BL[arm] (blocks, 3, letters); S also holds the calibration's painted arms, for the reader spread"""
    gap, _ = Q.table({H: S}, {H: pl}, {H: BL}); k = J['slope']; P = [(n, 'DVA4') for n in names] + list(itertools.combinations(names, 2)); z = statistics.NormalDist().inv_cdf(1 - .025 / len(P)) / 1.959964; o, R = [], []
    for a, b in P: g = gap(a, b, H); v, h = g['value'] * k, g['hw'] * abs(k) * z; p = float(np.hypot(h, 1.96 * J['loo'])); R.append(dict(a=a, b=b, gap=v, hw=h, word=word(v, h), predicted_hw=p)); o.append(f'{a} - {b}: {v:+.4f} [{v - h:+.4f}, {v + h:+.4f}] (each reader {", ".join(f"{x * k:+.4f}" for x in g["each"])}) -> {word(v, h)}' + (f'; predicted for the full test {v:+.4f} +- {p:.4f}' if b == 'DVA4' else ''))
    return o, R
def rank(go, cal, out, *names):
    t = open(go).read() if os.path.exists(go) else ''; J = json.load(open(cal + '.json')); all(x in t for x in ('[the judge]', 'FASTEVAL RANKING MAY RUN', Q.md5f(ME), Q.md5f(cal + '.json'))) or Q.stop("no GO file with the judge's line and both md5s"); J['word'] == 'CALIBRATED' or Q.stop('the screen is not calibrated'); os.path.exists(out + '.json') and Q.stop('read once already')
    M = {(a, s): np.load(Q.pinned(f'{Q.BIG}/M_{a}_{s}.npz')) for a in ('DVA4',) + names for s in SEEDS}; all(int(m['n']) == Q.N for m in M.values()) or Q.stop('not 200 batches'); c = np.load(Q.pinned(f'{Q.BIG}/M_DVA4new_511.npz')); same(c, M['DVA4', 511]) or Q.stop('CONTROL: DVA4 down the new path is not the trained DVA4'); print('CONTROL PASS: DVA4 down the new path = the trained DVA4')
    P, K, C = Q.letters(H); pl = np.array([e['place'] for e in K]); all(map(Q.even, pl)) or Q.stop('odd place'); L = np.load(cal + '_letters.npz'); S = {a: L[f'{H}__{a}'] for a, h in Q.HALF.items() if h == H and a not in Q.REALINK and a != 'DVA4'}; M0 = np.load(Q.pinned(f'{Q.BIG}/M_PUB_511.npz'))['A']; T = {a: [] for a in ('DVA4',) + names}; B = {a: [[] for _ in range(2 * Q.NBL)] for a in T}
    for bi, bb in enumerate(Q.BBS):
        ff = sorted(glob.glob(f'{Q.BIG}/F_{H}_{bb}_*.npz')); len(ff) == C['windows'] or Q.stop('feature files'); [Q.pinned(f) for f in ff]; mu, sd = Q.scale(M0[bi].sum(0)); W = []
        for m in M.values(): a, b = m['A'][bi], m['B'][bi]; W += [Q.solve(a.sum(0), b.sum(0), mu, sd)] + [Q.solve(a.sum(0) - a[j], b.sum(0) - b[j], mu, sd) for j in range(Q.NBL)]
        X = Q.letter_scores(ff, np.array(W), len(K)).reshape(len(T), 2, Q.NBL + 1, -1); np.isfinite(X).all() or Q.stop('a letter without a score')
        for i, a in enumerate(T): T[a].append(X[i, :, 0].mean(0)); [B[a][s * Q.NBL + j].append((X[i, s, 1 + j] + X[i, 1 - s, 0]) / 2) for s in (0, 1) for j in range(Q.NBL)]
    S |= {a: np.array(v) for a, v in T.items()}; o, R = ranking(S, {a: np.array(v) for a, v in B.items()}, pl, names, J); print('\n'.join(o)); open(out + '.log', 'w').write('\n'.join(o) + '\n'); json.dump(dict(rows=R, slope=J['slope'], calib=Q.md5f(cal + '.json'), code=Q.md5f(ME)), open(out + '.json', 'w'), indent=1)
def selftest():
    r = np.random.default_rng(5); pl = np.array([f'p{i // 10}' for i in range(800)]); J = dict(slope=.5, loo=.008); n = [0, 0, 0, 0]
    for _ in range(100):
        b = r.normal(0, .05, 800); S = {f'x{i}': np.stack([b + r.normal(0, .002) + r.normal(0, .02, 800) for _ in range(3)]) for i in range(6)}
        for a, v in dict(DVA4=0, up=.06, tie=0, down=-.06).items(): S[a] = np.stack([b + v + r.normal(0, .002) + r.normal(0, .02, 800) for _ in range(3)])
        R = {(q['a'], q['b']): q['word'] for q in ranking(S, {a: np.stack([S[a] + r.normal(0, .0005) for _ in range(8)]) for a in S}, pl, ('up', 'tie', 'down'), J)[1]}; n[0] += R['up', 'DVA4'] == 'BETTER'; n[1] += R['down', 'DVA4'] == 'WORSE'; n[2] += R['tie', 'DVA4'] == 'NO DIFFERENCE SHOWN'; n[3] += R['up', 'down'] == 'BETTER'
    x = dict(A=np.ones((2, 2)), B=np.ones(2)); y = dict(A=np.ones((2, 2)) * 1.001, B=np.ones(2)); ok = [n[0] == 100, n[1] == 100, n[2] >= 95, n[3] == 100, same(x, x), not same(y, x)]; print('made-up worlds: better, worse, tie, pair right in', n, 'of 100'); print('RANK SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; sys.exit(0 if selftest() else 1) if c == 'selftest' else rank(*a) if c == 'rank' else sys.exit('?')
