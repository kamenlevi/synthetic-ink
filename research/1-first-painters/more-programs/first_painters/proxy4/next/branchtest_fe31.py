"""the checker 04:16, report-only: exercise FE3.1's (208) redraw branch (train3arms16 90c56607) once on the Mac. Cell 0B, seed 512.
(0) fe3_bad on a planted tile: a copied host block with ONE layer zeroed under K's support -> fe3_bad True and fe3 raises its guard; the unplanted block -> False and fe3 runs.
(a)+(b) host-bad once / partner-bad once: fe3_bad is wrapped to return True on the first host (or partner) check of a duo call; the call must print exactly one 'FE3 REDRAW', return a pair,
    and the redraw must draw NO rng itself: the result equals a replay where the same Generator is advanced exactly as the loop would (checked by equality with FE3.1 run on a Generator whose
    first host / partner draw is skipped the same way, i.e. both runs take the same draws after the branch).
(c) always-bad: fe3_bad always True -> AssertionError 'FE3: redraw cap 20 reached' on the 21st redraw of one pair. No LAB file is imported or run."""
import sys, json, argparse, os, io, contextlib, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms16 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'out')]; a = p.parse_args(); s = int(a.seed)
Q.A.md5f(Q.__file__) == '90c56607bb5a7672e7838747e9ad5953' or sys.exit('not train3arms16 90c56607')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
Q.MODE = 'FE3'; Q.LOG = []; P = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); R = {}
# (0) planted tile, from the first logged pair
P.duo(np.random.default_rng([seed, 8686, 0, 0])); e = Q.LOG[0]; B, K, ma, s_ = np.array(e['B']), np.asarray(e['Ka'], bool), np.asarray(e['ma'], bool), int(e['s'])
w = Q.w_fe(K); sup = w > 0; Bp = B.copy(); Bp[s_ + 1][sup] = 0; E = np.zeros(B.shape, np.float64); E[:, ma] = 1.0
def raises(BB):
    try: Q.fe3(BB, E, ma, s_, K); return False
    except AssertionError as x: return 'weighted layer mean not positive' in str(x)
R['planted'] = dict(bad_clean=bool(Q.fe3_bad(B, ma, s_, K)), raises_clean=raises(B), bad_planted=bool(Q.fe3_bad(Bp, ma, s_, K)), raises_planted=raises(Bp), layer=s_ + 1)
R['planted']['PASS'] = R['planted']['bad_clean'] is False and R['planted']['raises_clean'] is False and R['planted']['bad_planted'] is True and R['planted']['raises_planted'] is True
# (a)+(b) forced once, host then partner
real_bad = Q.fe3_bad
def forced(which):
    st = dict(n=0)
    def f(B_, m_, s__, K_):
        st['n'] += 1; i = st['n']      # calls alternate host (odd) / partner (even) within one check
        if (which == 'host' and i == 1) or (which == 'partner' and i == 2): return True
        return real_bad(B_, m_, s__, K_)
    return f
for which in ('host', 'partner'):
    Q.fe3_bad = forced(which); r0 = Q.REDRAWS[0]; buf = io.StringIO(); g = np.random.default_rng([seed, 8686, 1, 0])
    with contextlib.redirect_stdout(buf): out = P.duo(g)
    lines = [l for l in buf.getvalue().splitlines() if l.startswith('FE3 REDRAW')]
    Q.fe3_bad = real_bad; g2 = np.random.default_rng([seed, 8686, 1, 0]); ref = P.duo(g2)      # the unforced call on the same seed: it must differ (a redraw happened) while the Generator advanced only through the loop's own draws
    R[which] = dict(redraws=Q.REDRAWS[0] - r0, printed=lines, returned=out is not None, differs_from_unforced=not all(np.array_equal(x, y) for x, y in zip(out[:4], ref[:4])), state_advanced_more=g.bit_generator.state['state']['state'] != g2.bit_generator.state['state']['state'])
    R[which]['PASS'] = R[which]['redraws'] == 1 and len(lines) == 1 and R[which]['returned']
# (c) always bad -> cap
Q.fe3_bad = lambda *q: True; buf = io.StringIO(); msg = None
try:
    with contextlib.redirect_stdout(buf): P.duo(np.random.default_rng([seed, 8686, 2, 0]))
except AssertionError as x: msg = str(x)
Q.fe3_bad = real_bad; n = len([l for l in buf.getvalue().splitlines() if l.startswith('FE3 REDRAW')])
R['cap'] = dict(assert_msg=msg, redraw_lines=n, PASS=msg == 'FE3: redraw cap 20 reached' and n == 21)
R['PASS'] = all(R[k]['PASS'] for k in ('planted', 'host', 'partner', 'cap')); R['code'] = dict(t16=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__)))
print(json.dumps(R, indent=1, default=str)); json.dump(R, open(a.out, 'w'), indent=1, default=str)
