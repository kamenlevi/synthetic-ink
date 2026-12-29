"""lab fasteval score_v3.py: the calibration read under the test page. probe.py cbdbe6de is imported UNCHANGED (solve, letter scores, noise, ties, leave-one-out); only P2's count changes (the judge 11:59:37):
P2 passes with at most ONE wrong sign among the 28 robust orders, and only on a MARGINAL one (full-test point / SE below 2.5). The 2 seed-sensitive orders must still only not be contradicted.
Only PUB, PUBR, PUBQ and PUBFC may lack a training log (their readers left none); any other arm without one stops the read. `orders` checks every order and tie against the full test's own reading: file, md5, line.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe as Q, numpy as np, inspect, re
Q.md5f(Q.__file__) == 'cbdbe6de73e5f8797881f7a268527358' or Q.stop('probe.py is not the checked cbdbe6de'); ME = os.path.abspath(__file__)
Z975 = {('DVA4', 'DVA1'), ('T1R0', 'U1R0'), ('Tp1R0', 'U1R0')}          # printed at 97.5 % (z 2.24); every other order at 95 %
se = lambda a, b, lo, hi: (hi - lo) / 2 / (2.2414 if (a, b) in Z975 else 1.96)
ROB = {(a, b): v / se(a, b, lo, hi) for a, b, v, lo, hi, t in Q.SHOWN if t == 1}; MARG = {k for k, z in ROB.items() if z < 2.5}; len(ROB) == 28 or Q.stop('robust orders')
NOLOG = {'PUB', 'PUBR', 'PUBQ', 'PUBFC'}
def logs():
    """every arm the read uses: a batch file with its training log, unless it is one of the four that never had one"""
    n = 0
    for a, s in [(a, Q.SEEDC) for a in sorted(set(Q.HALF))] + [(a, Q.REPSEED) for a, _ in Q.REPS]:
        with np.load(Q.pinned(f'{Q.BIG}/M_{a}_{s}.npz')) as m: bool(m['logged']) or a in NOLOG or Q.stop(f'{a} s{s}: no training log was found, and it must have one'); n += 1
    print(f'TRAINING LOGS: {n} batch files; without a log, as named: {", ".join(sorted(NOLOG))}')
PD = Q.P4D; READS = {'EARLY': ('read1/EARLY_READ.log', ''), 'READ1': ('read2/READ1.log', ''), 'READ2': ('read2/READ2.log', ''), 'READ3': ('read2/READ3.log', ''), 'R2-1': ('r2/READ_R2_1.log', ''), 'FU5': ('r3/fu5/READ_FU5.log', ''), 'BSL4': ('r3/bsl/READ_BSL4.log', ''), 'DVA': ('r3/dv/READ_DVA.log', ''), 'DVA8': ('r3/dv8/READ_DVA8.log', ''), 'DVB': ('r3/dv/READ_DVB.log', ''), 'C6': ('r3/c6/READ_C6.log', '')}
# order -> (reading, the gap as that reading prints it, factor from the printed numbers to a - b)
SRC = {('AR', 'PUB'): ('R2-1', '  AR - PUB:', 1), ('T2Rall', 'PUB'): ('R2-1', '  T2Rall - PUB:', 1), ('T2Rall', 'T2R0'): ('R2-1', 'T2Rall - T2R0:', 1), ('AR', 'DVA4'): ('DVA', 'DVA4 - AR:', -1), ('AR', 'DVA8'): ('DVA8', 'DVA8 - AR:', -1), ('U4R0', 'PUB'): ('R2-1', '  U4R0 - PUB:', 1), ('DVA4', 'PUB'): ('DVA', 'DVA4 - PUB:', 1),
       ('T2R40', 'PUB'): ('R2-1', '  T2R40 - PUB:', 1), ('T1R0', 'PUB'): ('R2-1', '  T1R0 - PUB:', 1), ('T2R10', 'PUB'): ('R2-1', '  T2R10 - PUB:', 1), ('DVA4', 'DVA1'): ('DVA', '(DVA4 - DVA1) / 2', 2), ('DVA4', 'A40'): ('DVA', 'DVA4 - A40:', 1), ('U4R0', 'DVA8'): ('DVA8', 'DVA8 - U4R0:', -1), ('T1R0', 'DVA1'): ('DVA', 'DVA1 - T1R0:', -1),
       ('T1R0', 'U1R0'): ('R2-1', 'TQ1: T1R0 - U1R0', 1), ('Tp1R0', 'U1R0'): ('R2-1', "T'1R0 - U1R0:", 1), ('C6T', 'U1R0'): ('C6', 'C6T - U1R0', 1), ('C6', 'U1R0'): ('C6', 'C6 - U1R0', 1), ('DVA1', 'U1R0'): ('DVA', 'DVA1 - U1R0', 1), ('PUBR', 'PUB'): ('EARLY', 'PUBR - PUB (ii)', 1), ('PUBQ', 'PUB'): ('EARLY', 'PUBQ - PUB (ii)', 1), ('PUBR', 'PUBQ'): ('EARLY', 'PUBR - PUBQ (ii)', 1),
       ('PUBFC', 'PUB'): ('READ2', 'PUBF-C - PUB (ii)', 1), ('C2', 'PUB'): ('READ3', 'C2 - PUB at paint share', 1), ('CMOST', 'PUB'): ('READ3', 'CMOST - PUB (ii)', 1), ('FU5', 'PUB'): ('FU5', 'MAIN (95 %): FU5 - PUB', 1), ('BSL4', 'PUB'): ('BSL4', 'BSL4 - PUB (', 1), ('DVB4', 'PUB'): ('DVB', 'DVB4 - PUB (', 1), ('DVA4', 'DVA8'): ('DVA8', 'QD3: does 8x', -1), ('PUBFM0', 'PUB'): ('READ1', 'PRIMARY: PUBF-M0 - PUB (ii)', 1),
       ('DVA4', 'U4R0'): ('DVA', 'QD1: does', 1), ('C6', 'T1R0'): ('C6', 'TQ2: does', 1), ('C6T', 'T1R0'): ('C6', 'TQ2T: does', 1), ('DVB4', 'FU5'): ('DVB', 'QB (95 %)', 1), ('BSL4', 'FU5'): ('BSL4', 'MAIN (95 %): BSL4 - FU5', 1), ('PUBFC', 'PUBFM0'): ('READ2', 'PRIMARY: PUBF-C - PUBF-M0 (ii)', 1), ('C2', 'PUBFC'): ('READ3', 'C2 (2 x paint) - C1 (PUBF-C) (ii)', 1)}
def orders():
    """each order's numbers against the reading they were copied from -> table; stops on the first that differs"""
    print('| Order | Tier | Gap [interval] | Reading | md5 | Line |'); print('|---|---|---|---|---|---|'); L = {k: [x.rstrip('\n') for x in open(f'{PD}/{f}')] for k, (f, _) in READS.items()}
    for a, b, v, lo, hi, t in list(Q.SHOWN) + [x + ('tie',) for x in Q.TIES]:
        r, key, k = SRC[a, b]; hit = [(i + 1, x) for i, x in enumerate(L[r]) if key in x]; hit or Q.stop(f'{a} - {b}: "{key}" is not in {READS[r][0]}'); n, x = hit[0]; m = re.search(r'([+-]\d*\.\d+) \[([+-]\d*\.\d+), ([+-]\d*\.\d+)\]', x[x.index(key):]); g = [float(q) * k for q in m.groups()]; g = [g[0], min(g[1:]), max(g[1:])]
        max(abs(p - q) for p, q in zip(g, (v, lo, hi))) < 1.5e-4 or Q.stop(f'{a} - {b}: the rule has {v} [{lo}, {hi}], the reading {g}'); print(f'| {a} - {b} | {dict([(1, "robust"), (2, "seed-sensitive")]).get(t, t)} | {v:+.4f} [{lo:+.4f}, {hi:+.4f}] | {READS[r][0]} | {Q.md5f(f"{PD}/{READS[r][0]}")} | {n} |')
    print(f'ORDERS: all {len(Q.SHOWN)} orders and {len(Q.TIES)} ties equal their readings'); return True
def p2(wrong, contradicted): return not contradicted and (len(wrong) == 0 or len(wrong) == 1 and wrong[0] in MARG)
_lines = Q.lines
def lines(S, pl, BL, full):
    """probe.lines, then P2 and the word recounted under the tolerance"""
    o, J = _lines(S, pl, BL, full); gap, _ = Q.table(S, pl, BL); wrong, con = [], []
    for a, b, v, lo, hi, t in Q.SHOWN:
        g = gap(a, b, Q.HALF[a])
        if t == 1 and not g['value'] > 0: wrong.append((a, b))
        if t == 2 and not g['value'] + g['hw'] >= 0: con.append((a, b))
    P = p2(wrong, con); i = next(i for i, x in enumerate(o) if x.startswith('P2 ')); nm = lambda q: ', '.join(f'{a} > {b}' + (' (marginal)' if (a, b) in MARG else '') for a, b in q) or 'none'
    o[i] = f'P2 SHOWN ORDERS: wrong signs among the 28 robust: {len(wrong)} ({nm(wrong)}); seed-sensitive contradicted: {nm(con)}; allowed: one wrong, on a marginal order -> ' + ('PASS' if P else 'FAIL')
    J.update(P2=P, wrong=wrong, contradicted=con, word='CALIBRATED' if J['P1'] and P and J['P3'] and J['P4'] else 'NOT CALIBRATED'); o[-1] = f"THE WORD: {J['word']}" + ('' if J['word'] == 'CALIBRATED' else ' (this screen ranks nothing)'); return o, J
def chance(n=40000):
    """(a) a perfect screen's P2 fail rate; (b) a random screen's P2 pass rate; beside: a screen that only tells real ink from the rest"""
    tr = eval('dict(' + re.search(r'tr = dict\((.*?)\)\n', inspect.getsource(Q.selftest)).group(1) + ')'); two = ('T2Rall', 'T2R40', 'T2R10', 'T2R0', 'T4R0', 'U4R0'); r = np.random.default_rng(0); out = {}
    sd = lambda a, h: (.0133 if h == 'P4A' else .009) / np.sqrt(2 if a in two else 3); arms = lambda h: [a for a in tr if a == 'PUB' or Q.HALF[a] == h]
    full = lambda e: {h: {a: tr[a] + r.normal(0, sd(a, h), n) + r.normal(0, e, n) for a in arms(h)} for h in ('P4A', 'P4B')}
    rnd = {h: {a: r.normal(0, 1, n) for a in arms(h)} for h in ('P4A', 'P4B')}; big = ('AR', 'T2Rall', 'PUBR', 'PUBQ'); real = {h: {a: r.normal(0, .02, n) + (.13 if a in big else 0) for a in arms(h)} for h in ('P4A', 'P4B')}
    for k, V, hw in (('perfect screen', full(0), 0.), ('sound screen with noise sd .0035 an arm', full(.0035), .0097), ('RANDOM screen', rnd, 0.), ('beside: a screen that only tells real ink from the rest', real, 0.)):
        W = np.stack([V[Q.HALF[a]][a] - V[Q.HALF[a]][b] <= 0 for a, b in ROB]); m = np.array([x in MARG for x in ROB]); con = np.any([V[Q.HALF[a]][a] - V[Q.HALF[a]][b] + hw < 0 for a, b, *_, t in Q.SHOWN if t == 2], 0); out[k] = float((~con & ((W.sum(0) == 0) | (W.sum(0) == 1) & (W & m[:, None]).any(0))).mean())
    print('MARGINAL ORDERS (point / SE below 2.5):', ', '.join(f'{a} > {b} ({ROB[a, b]:.3f})' for a, b in ROB if (a, b) in MARG)); [print(f'P2 pass rate, {k}: {100 * v:.2f} %; fail rate {100 * (1 - v):.2f} %') for k, v in out.items()]; ok = out['RANDOM screen'] < .01; print('RANDOM SCREEN BELOW 1 %:', 'YES' if ok else 'NO'); return ok
def selftest():
    a, b = sorted(MARG)[0]; s = next(k for k in ROB if k not in MARG); m2 = sorted(MARG)[:2]; ok = [p2([], []), p2([(a, b)], []), not p2([s], []), not p2(m2, []), not p2([], [('DVA4', 'DVA8')]), chance()]; Q.lines = lines; ok.append(Q.selftest()); print('V3 SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
def score(go, out):
    t = open(go).read() if os.path.exists(go) else ''; '[the judge]' in t and 'FASTEVAL CALIBRATION MAY RUN' in t and Q.md5f(ME) in t and Q.md5f(Q.__file__) in t or Q.stop("no GO file with the judge's line, score_v3.py's md5 and probe.py's md5"); logs(); orders(); chance() or Q.stop('a random screen passes too often'); Q.lines = lines; Q.cmd_score(go, out)
if __name__ == '__main__': c = (sys.argv + [''])[1]; sys.exit(0 if (selftest() if c == 'selftest' else chance() if c == 'chance' else orders() if c == 'orders' else (score(*sys.argv[2:4]) or True) if c == 'score' else Q.stop(__doc__)) else 1)
