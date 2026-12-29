"""Builds gate_fe3.py (FE3's seed-512 check, (197) a70dade3: FE2's gates + the depth gate) from gate_febasics.py ebeee951 by asserted text patch; and diag_fe3.py's statistic is the same depth()."""
import hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/gate_febasics.py').read(); hashlib.md5(s.encode()).hexdigest() == 'ebeee9516491ab8df0787bd4ff72850a' or exit('not gate_febasics ebeee951')
def r(a, b, c=1):
    global s; assert s.count(a) == c, (a[:70], s.count(a)); s = s.replace(a, b)
r('"""FE2\'s IMPLEMENTATION CHECK before pods', '''
 (G9) DEPTH: the E4-aligned profile (depth(): log mean over K of rendered - bare per layer, at s4 + o; view mean) peaks at o = +1 over o = -3..+8 and lies inside real's 99 % at o = -1..+2:
      [.013, .069] [.036, .096] [.038, .119] [.021, .108] (lab depth TABLES, E4).  (G7) here: train3arms15's X / FE / FE2 modes byte-identical to train3arms12 8ad0b2f6's (40 pairs); the Mix real slots vs MX.
FE2's text below, applied to FE3:
''')
r("import train3arms12 as Q, train3arms11 as Q1", "import train3arms15 as Q, train3arms12 as Q1")
r("Q1.A.md5f(Q1.__file__) == 'd4d7d2b9e2077f847cca05e7dde03d25' or sys.exit('not train3arms11 d4d7d2b9')", "Q1.A.md5f(Q1.__file__) == '8ad0b2f66cb35df23414d65e950b3c7f' or sys.exit('not train3arms12 8ad0b2f6')")
r("for md in ('X', 'FE'):", "for md in ('X', 'FE', 'FE2'):")
r("pool(Q, 'FE2')", "pool(Q, 'FE3')")
r("pl = pool(Q, 'FE2', True)", "pl = pool(Q, 'FE3', True)")
r("of train3arms12 byte-identical to train3arms11 on 40 pairs", "(X, FE, FE2) of train3arms15 byte-identical to train3arms12 on 40 pairs")
r("print('  depth o=+0..+3: FE2 '", "print('  depth o=+0..+3: FE3 (E4 frame) '")
r("print('  depth o=-3..+8: FE2 '", "print('  depth o=-3..+8: FE3 (E4 frame) '")
r("core dose: FE2 {", "core dose: FE3 {"); r("label contrast (normalised, before augmentation): FE2 {", "label contrast (normalised, before augmentation): FE3 {")
r("print('ALL GATES PASS' if all(OK.values())", '''RI = ((.013, .069), (.036, .096), (.038, .119), (.021, .108)); OI = list(OFFS); pk = int(OFFS[int(np.nanargmax(dp))]); ins = [lo <= dp[OI.index(o)] <= hi for o, (lo, hi) in zip((-1, 0, 1, 2), RI)]; OK['G9'] = bool(pk == 1 and all(ins))
print(f'(G9) DEPTH on E4: peak at o = {pk:+d} (must be +1); o -1..+2 ' + ' '.join(f'{dp[OI.index(o)]:+.3f} in [{lo:.3f}, {hi:.3f}]: {b}' for o, (lo, hi), b in zip((-1, 0, 1, 2), RI, ins)) + f'; sum -1..+2 {sum(dp[OI.index(o)] for o in (-1, 0, 1, 2)):+.3f} (REAL .256): {OK["G9"]}')
print('ALL GATES PASS' if all(OK.values())''')
open(f'{H}/gate_fe3.py', 'w').write(s); print('gate_fe3', hashlib.md5(s.encode()).hexdigest())
