"""power.py (lab breakink, 24 Dec): how often the judge's section 5 says BETTER for a net with a given true gain. 37 places, change scatters sdp a place, one training scatters by sdt; (a) only and (a) or (b shape, twice the scatter, likeness .7)."""
import numpy as np
r = np.random.default_rng(1); n = 37; R = 20000
for sdp in (.02, .03):
    for sdt in (0., .005, .010, .015):
        o = []
        for g in (0., .002, .004, .010, .020):
            e = r.standard_normal((R, n, 2)); t = r.standard_normal((R, 1)) * sdt
            a = g + t + sdp * e[..., 0]; b = 1.5 * (g + t) + 2 * sdp * (.7 * e[..., 0] + .714 * e[..., 1])
            w = lambda x: 1.96 * x.std(1, ddof=1) / n ** .5
            A = (a.mean(1) >= .01) & (a.mean(1) > w(a)); B = (b.mean(1) >= .02) & (b.mean(1) > w(b)) & (a.mean(1) >= -.01)
            o.append(f'{g:+.3f}: {A.mean():.2f} / {(A | B).mean():.2f}')
        print(f'place {sdp} training {sdt}: (a) / (a or b) ', '  '.join(o))
