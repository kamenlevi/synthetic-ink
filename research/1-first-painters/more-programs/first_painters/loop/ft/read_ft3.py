"""loop/ft/read_ft3.py (replaces 9325bcad, which recursed in read(); the checker 23:40) = read_ft2.py b9f53bdf (imported UNCHANGED) with the SEGMENT rule of the judge 23:34:39: every place error is the LARGER of two bootstraps, one over places (probe.Places, rng 59, 4 000 draws) and one over whole segments (the place name's 2nd field, lab redteam seg_ftr.py's rule; rng 60, 4 000 draws, each drawn segment brings all its places with their sqrt(letters) weights), its spread times sqrt(G / (G - 1)).
When the segment error is the larger, its 95 % factor is t(segments - 1) in place of 1.96 (applied to that part: the place part of a half-width becomes t/1.96 x the segment error; the start and batch parts keep 1.96). The SCALE must be above 0 with its 95 % over places AND over segments.
Nothing else changes: orders, ties, P1-P4, the word's rule. Only stricter.
  read GO OUT DIR    the calibration, once (lock: the judge's 'FT CALIBRATION MAY BE READ' line naming THIS file's md5 and (114))
  ratio HALF         prints the segment / place error ratio of a few made-up gaps on the half's filed places (no score)
  selftest"""
import sys, os; sys.path.insert(0, 'LABS/first_painters/loop/ft'); import read_ft2 as F, numpy as np; from scipy import stats
Q = F.Q; Q.md5f(F.__file__) == 'b9f53bdf8b40a349e053a2725279a878' or Q.stop('read_ft2.py'); ME = os.path.abspath(__file__); BASE = Q.Places; ND = 4000; _LINES2 = F.lines          # read_ft2's own lines, kept before read() points F.lines at lines3 (the checker 23:40: else lines3 calls itself)
def seg(name): return name.split('_')[1]
class Places(BASE):
    """probe.Places plus a segment bootstrap; sd() = the larger, scaled to t(G-1) when it is the segment one"""
    def __init__(s, pl):
        super().__init__(pl); g = np.unique([seg(x) for x in s.u], return_inverse=True)[1]; s.seg, s.G = g, int(g.max() + 1); s.G >= 2 or Q.stop('fewer than two segments')
        c = np.stack([np.bincount(r, minlength=s.G) for r in [np.random.default_rng(60).integers(0, s.G, (ND, s.G))][0]]); s.Ws = c[:, g]; s.tf = float(stats.t.ppf(.975, s.G - 1)) / 1.96
    def sd_places(s, v): return BASE.sd(s, v)
    def sd_segments(s, v): return float(((s.Ws @ s.pm(v)) / (s.Ws @ np.sqrt(s.n))).std(ddof=1)) * np.sqrt(s.G / (s.G - 1))          # a bootstrap over G units is too small by sqrt((G - 1) / G) (lab redteam, the lead 23:36)
    def sd(s, v): p, q = s.sd_places(v), s.sd_segments(v); return max(p, q * s.tf) if q > p else p
def lines3(S, pl, full):
    """read_ft2.lines with Places swapped (so every gap's half-width uses the larger error), then the scale checked over segments too"""
    Q.Places = Places
    try: o, J = _LINES2(S, pl, full)
    finally: Q.Places = BASE
    pts = [(a, h) for h in S for a in S[h] if a != 'PUB' and '@' not in a]; Z = {h: Places(pl[h]) for h in S}; y = np.array([full[h][a] for a, h in pts]); D = {(a, h): (S[h][a] - S[h]['PUB']).mean(0) for a, h in pts}
    b = np.stack([(Z[h].Ws @ Z[h].pm(D[a, h])) / (Z[h].Ws @ np.sqrt(Z[h].n)) for a, h in pts]); kb = (b * y[:, None]).sum(0) / (b ** 2).sum(0); lo, hi = np.percentile(kb, [2.5, 97.5]); up = bool(J['slope'] > 0 and lo > 0)
    J.update(scale_ci_segments=[float(lo), float(hi)], scale_up_segments=up, segments={h: Z[h].G for h in Z}); i = next(k for k, x in enumerate(o) if x.startswith('SCALE ABOVE 0'))
    o.insert(i + 1, f"SCALE ABOVE 0 OVER SEGMENTS ({', '.join(f'{h} {Z[h].G}' for h in Z)}): {J['slope']:.3f} [{lo:.3f}, {hi:.3f}] -> " + ('PASS' if up else 'FAIL'))
    if not up and J['word'] == 'CALIBRATED': J['word'] = 'NOT CALIBRATED'
    o[-1] = f"THE WORD: {J['word']}" + ('' if J['word'] == 'CALIBRATED' else ' (this test ranks nothing)'); o.insert(0, 'PLACE ERROR: the larger of the place and the segment bootstrap, t(segments - 1) for the segment one (the judge 23:34:39)'); return o, J
def read(go, out, d):
    F.ME = ME; F.lines = lines3; F.read(go, out, d)
def ratio(half):
    P, K, _ = Q.letters(half); pl = np.array([e['place'] for e in K]); Z = Places(pl); r = np.random.default_rng(2); x = [Z.sd_segments(v) / Z.sd_places(v) for v in r.normal(0, .03, (20, len(pl)))]; print(f'{half}: {len(Z.u)} places, {Z.G} segments, t factor {Z.tf * 1.96:.3f}; made-up independent gaps: segment / place error {np.median(x):.2f} (median of 20)')
def selftest():
    r = np.random.default_rng(4); ok = []; pl = np.array([f'w_s{(i // 10) % 8}_p{i // 10:02d}' for i in range(800)]); Z = Places(pl); B = BASE(pl); sg = np.array([int(seg(x)[1:]) for x in pl]); pi = np.unique(pl, return_inverse=True)[1]
    ok.append(Z.G == 8 and abs(Z.tf * 1.96 - stats.t.ppf(.975, 7)) < 1e-12); a = [Z.sd_segments(v) / Z.sd_places(v) for v in r.normal(0, .03, (40, 800)) + r.normal(0, .03, (40, 80))[:, pi]]; ok.append(.6 < np.median(a) < 1.5); print('independent places: segment / place error, median', round(float(np.median(a)), 2))
    b = [(Z.sd_segments(v), Z.sd_places(v), Z.sd(v)) for v in r.normal(0, .03, (40, 800)) + r.normal(0, .04, (40, 8))[:, sg]]; q = np.array(b); ok.append(np.median(q[:, 0] / q[:, 1]) > 1.5 and np.all(q[:, 2] >= q[:, 1]) and np.allclose(q[:, 2], np.maximum(q[:, 1], q[:, 0] * Z.tf))); print('shared segment luck: segment / place error, median', round(float(np.median(q[:, 0] / q[:, 1])), 2), '; sd() is the larger, t-scaled:', ok[-1])
    v = r.normal(0, .03, 800); ok.append(abs(Z.sd_places(v) - B.sd(v)) < 1e-15 and Q.Places is BASE); print('the place part is probe.Places exactly, and Places is not left swapped:', ok[-1])
    tr = eval('dict(' + F.V3.re.search(r'tr = dict\((.*?)\)\n', F.V3.inspect.getsource(Q.selftest)).group(1) + ')')
    def world(segluck):
        P = {h: np.array([f'{h}_s{(i // 10) % 8}_p{i // 10:02d}' for i in range(800)]) for h in ('P4A', 'P4B')}; S = {h: {} for h in P}; full = {h: {} for h in P}
        for a, v in tr.items():
            for h in (('P4A', 'P4B') if a == 'PUB' else (Q.HALF[a],)):
                base = np.random.default_rng(1).normal(0, .05, 800); full[h][a] = v; L = r.normal(0, segluck, 8)[(np.arange(800) // 10) % 8]
                for n in [a] + ([a + '@2'] if (a, h) in Q.REPS else []): S[h][n] = np.stack([base + .5 * v + L + r.normal(0, .0005) + r.normal(0, .02, 800) for _ in range(3)])
        world.last = (S, P, full); return lines3(S, P, full)
    W = [world(0.) for _ in range(10)]; n = sum(j['word'] == 'CALIBRATED' for _, j in W); ok.append(n >= 8); print('a sound test without segment luck still passes', n, 'of 10'); print('\n'.join(x for x in W[0][0] if x.startswith(('PLACE ERROR', 'SCALE'))))
    o, J = world(.03); ok.append(J['word'] == 'NOT CALIBRATED'); print('a test whose arms carry heavy segment luck: ', J['word'])
    F.lines = lines3
    try: o2, J2 = F.lines(*world.last); ok.append(any(x.startswith('SCALE ABOVE 0 OVER SEGMENTS') for x in o2) and sum(x.startswith('PLACE ERROR') for x in o2) == 1)
    except RecursionError: ok.append(False)
    finally: F.lines = _LINES2
    print('read()\'s own swap (F.lines = lines3), then a read: runs once, no recursion:', ok[-1]); ok.append(F.lines is _LINES2 and Q.Places is BASE); print('FT3 SELFTEST', 'PASS' if all(ok) else 'FAIL', [bool(x) for x in ok]); return all(ok)
if __name__ == '__main__': c, a = (sys.argv + [''])[1], sys.argv[2:]; sys.exit(0 if selftest() else 1) if c == 'selftest' else dict(read=read, ratio=ratio)[c](*a)
