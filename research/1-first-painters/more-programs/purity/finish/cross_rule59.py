"""lab finish cross-check: the same synthetic input scored two ways, 'places' weighting.
(A) the painter lab's way: rule59.py c0cc0fdd (ADDC bounds, classes pooled, W = sqrt(letters)) + away3d.py 7c7ba00e's power formula (copied, not imported: away3d imports the readers).
(B) finish_score.py's read() (place + reader redraw percentiles, bootstrap power).
Every reader scores every letter (as away3d requires). Synthetic, training-half structure of lab halo's 76 PHerc0814 letters (26 places). Report-only."""
import hashlib, json, sys
import numpy as np
from scipy import stats
FN = 'LABS/first_painters/code/proxy4/next'; R59_MD5, AWAY_MD5 = 'c0cc0fdd2981c57daa87efc8aa36403c', '7c7ba00edf0575d5d5d59ab866b63bcd'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
assert md5f(f'{FN}/rule59.py') == R59_MD5 and md5f(f'{FN}/away3d.py') == AWAY_MD5, 'REFUSED: rule59 / away3d changed'
sys.path.insert(0, FN); import rule59 as R59
sys.path.insert(0, 'LABS/LAB_PURITY_0211/finish/code'); import finish_score as S, finish_synth as Y
def away_power(u, B, v):                                                       #
    y, z, me, vp, s1, s2, dc = u.parts(u.X['RP'], B); q = [np.sqrt(x) for x in (vp * .04 + s2 * 1.64, vp * 1.64 + s2 * 1.64)]
    tc = [np.sqrt(stats.t.ppf(.975, me - 1) ** 2 * k * vp + stats.t.ppf(.975, dc) ** 2 * 1.64 * s2) for k in (.04, 1.64)]; return [float(stats.norm.cdf((.2 * v - c) / s)) for c, s in zip(tc, q)]
def build(LT, mu, sp, sl, sr, so, P, seed, cells=('1A', '1B'), k=3):
    r = np.random.default_rng(seed); pl = np.array([x[1] for x in LT]); up = sorted(set(pl)); u = dict(zip(up, r.normal(0, sp, len(up)))); L = len(LT)
    tau = mu + np.array([u[p] for p in pl]) + r.normal(0, sl, L); keys = [f'{c}:{s}' for c in cells for s in range(1, k + 1)]; out = {}
    for g in ('R', 'P'):
        seam = np.clip(r.normal(.5, .05, (len(keys), L)), 0, 1); f = {'same': 1., 'zero': 0., 'near': .8}[P] if g == 'P' else 1.
        paste = np.clip(seam + f * (tau + r.normal(0, so, (len(keys), 1)) + r.normal(0, sr, (len(keys), L))), 0, 1); out[g] = (paste, seam)
    return keys, out, pl, np.array([x[2] for x in LT])
def rule_way(keys, out, pl, cells=('1A', '1B'), k=3):
    up = sorted(set(pl)); g = np.array([up.index(p) for p in pl]); X = {}
    for arm, gname in (('RP', 'R'), ('XS', 'P')):
        pa, se = out[gname]; T = []
        for i in range(len(keys)): M, N = R59.table(pa[i] - se[i], g, np.zeros(len(g), int), len(up)); T.append(M)
        X[arm] = np.array(T).reshape(len(cells), k, len(up), 3)
    X['T'] = X['XS'] - .8 * X['RP']; u = R59.Rule(X, N); B = (0,)
    rR, rT = u.bound('RP', bins=B), u.bound('T', bins=B); pw = away_power(u, B, rR['v'])
    return dict(R=(rR['v'], rR['v'] - rR['addc'], rR['v'] + rR['addc']), T=(rT['v'], rT['v'] - rT['addc'], rT['v'] + rT['addc']), power=pw, places=rR['places'],
                R_add=(rR['v'], rR['v'] - rR['add'], rR['v'] + rR['add']), T_add=(rT['v'], rT['v'] - rT['add'], rT['v'] + rT['add']))
def word(yard, item1, power):
    return "YARDSTICK TOO WEAK" if not yard else 'DONE (development)' if item1 else "can't tell at this size" if power < .5 else 'not yet'
if __name__ == '__main__':
    Q = S.g33(); LT = Y.letters(); f3 = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'; res = {}
    C = {'GOOD (P = R)': (.15, .03, .08, .03, .01, 'same', 9401), 'BAD (P = 0)': (.15, .03, .08, .03, .01, 'zero', 9402), 'BAD STRONG (P = 0)': (.25, .03, .08, .03, .01, 'zero', 9403),
         'WEAK (mu .03)': (.03, .03, .08, .03, .01, 'same', 9404), 'SMALL (P = 0, places spread)': (.10, .08, .15, .03, .01, 'zero', 9405), 'NEAR (P = .8R)': (.15, .03, .08, .03, .01, 'near', 9406)}
    for nm, (mu, sp, sl, sr, so, P, sd) in C.items():
        keys, out, pl, cls = build(LT, mu, sp, sl, sr, so, P, sd); A = rule_way(keys, out, pl)
        VP, VR = out['P'][0] - out['P'][1], out['R'][0] - out['R'][1]; O = S.read(Q, np.array([str(i) for i in range(len(pl))]), cls, pl, VP, VR, keys, keys, 'places')
        ad = O['addc']; wa = word(A['R'][1] > .05, A['T'][1] > 0, min(A['power'])); wd = word(O['item2'], O['item1'], O['power']['decides']); rd = O['redraw']; wr = word(rd['R'][1] > .05, rd['P_minus_08R'][1] > 0, rd['power']['decides'])
        eq = max(max(abs(np.array(A[x]) - np.array(ad['ADDC'][y])).max() for x, y in (('R', 'R'), ('T', 'P_minus_08R'))), abs(np.array(A['power']) - [ad['ADDC']['power']['same_places'], ad['ADDC']['power']['unrelated_places']]).max(),
                 max(abs(np.array(A[x]) - np.array(ad['ADD'][y])).max() for x, y in (('R_add', 'R'), ('T_add', 'P_minus_08R'))))
        assert eq < 1e-12 and O['decided_by'].startswith('rule59 ADD (') and ad['shared_seed_numbers'] == ['1', '2', '3'], f'finish_score differs from the independent rule59 way by {eq} / {O["decided_by"]}'
        res[nm] = dict(factory_addc=dict(R=A['R'], T=A['T'], power=A['power'], places=A['places'], word=wa), finish_decides_ADD=dict(R=O['R'], T=O['P_minus_08R'], power=[O['power']['same_places'], O['power']['unrelated_places']], word=wd),
                       max_abs_diff_ADD_ADDC_to_independent=eq, redraw_report_only=dict(R=rd['R'], T=rd['P_minus_08R'], power=[rd['power']['same_places'], rd['power']['unrelated_places']], word=wr), agree=wa == wd == wr)
        print(f"{nm:28s} | ADDC (away3d way) R {f3(A['R'])} P-.8R {f3(A['T'])} pw {100 * A['power'][0]:3.0f}/{100 * A['power'][1]:3.0f} % {wa:23s} | finish ADD (decides: seeds 1-3 in both cells) R {f3(O['R'])} P-.8R {f3(O['P_minus_08R'])} pw {100 * O['power']['same_places']:3.0f}/{100 * O['power']['unrelated_places']:3.0f} % {wd:23s} | redraw P-.8R {f3(rd['P_minus_08R'])} {wr}"
              + ('' if wa == wd == wr else '   <- WORDS DIFFER') + f" | ADD+ADDC equal to independent rule59: {eq:.0e}")
    print(f"effective places: PAINTERS {A['places']:.1f}, finish {O['eff_places']:.1f}")
    json.dump(res, open('LABS/LAB_PURITY_0211/finish/dry/CROSS_RULE59.json', 'w'), indent=1)
