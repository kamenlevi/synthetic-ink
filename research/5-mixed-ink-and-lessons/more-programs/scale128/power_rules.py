"""power_rules.py (lab scale128): how often BIG2's and LOOK1's own words come, with the spread of the starts that lab realp4 measured (.015 to .024 between two readers of one start) instead of my first guess. Made-up scores only; no table of real scores is opened.
Every place has its own quirk between two readers: of it a part is shared by the whole piece (0211's judge has 39 places on 7 pieces). Prints, for each true gain: how often the good word comes / how often 'no gain' or 'worse'."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; from read_look1 import gap
r = np.random.default_rng(20261222); P, G, N = 39, 7, 500
def one(g, n, m, ss, piece, place):
    seg = r.integers(0, G, P); seg[:G] = np.arange(G); q = r.normal(0, place, P) + r.normal(0, piece, G)[seg]; q -= q.mean() * 0; sd = ss / 2 ** .5; X = g + q + r.normal(0, sd, (n, 1)) + r.normal(0, .03, (n, P)); Y = r.normal(0, sd, (m, 1)) + r.normal(0, .03, (m, P)); seg = seg.astype(str); d, h = gap(X, Y, seg); D = X.mean(0) - Y.mean(0)
    return 'good' if d - h > 0 and min(D[seg != k].mean() for k in set(seg)) > 0 else 'worse' if d + h < 0 else 'none' if d + h < .02 else 'open'
for name, n, m in (('BIG2, 3 against 3 starts', 3, 3), ('LOOK1, 4 against 5 starts', 4, 5), ('5 against 5 starts', 5, 5)):
    print(f'\n{name}: true gain | the good word comes, for a spread of the starts of .015 / .024, with quirks by place alone and then by place and piece | with no gain: worse / no gain / open')
    for g in (0., .02, .03, .045, .06):
        o = []
        for piece, place in ((0., .045), (.02, .04)):
            for ss in (.015, .024): w = [one(g, n, m, ss, piece, place) for _ in range(N)]; o.append(w)
        print(f"   {g:+.3f} | " + ' / '.join(f"{np.mean([x == 'good' for x in w]):4.0%}" for w in o) + (' | ' + ' ; '.join(' '.join(f"{np.mean([x == k for x in w]):.0%}" for k in ('worse', 'none', 'open')) for w in o) if g == 0 else ''), flush=True)
