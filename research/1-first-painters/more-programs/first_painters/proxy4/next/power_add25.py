"""Power of option 3 (ADD25) with R25 on the same fresh seeds. power_fix.py's model and noise, unchanged; four arms. Opens no A3 run. In a made-up world the gain of ADD25 is the same over R25, R2_25 and ADDN25 (those three are equal).
"""
import sys; b = sys.argv[1:]; sys.argv = ['power_fix.py', 'x', '.5', '.052', b[0], b[2]]; import os; H = os.path.dirname(os.path.abspath(__file__)); t = open(f'{H}/power_fix.py').read(); g = {'__name__': 'x', '__file__': f'{H}/power_fix.py'}; exec(compile(t[:t.index('k, P, G, n = map')], 'power_fix.py', 'exec'), g); F, w3, LO, np = g['F'], g['w3'], g['LO'], g['np']; LO[0] = 1.25
G, n = float(b[0]), int(b[2]); AR = ('R25', 'R', 'N25', 'S25')     # stand-ins: R = R2_25, N25 = ADDN25, S25 = ADD25
for ns in map(int, b[1].split(',')):
    sd = tuple(range(1, ns + 1))
    for e in map(float, b[3].split(',')):
        H3 = []
        for i in range(n): E = F.reader(g['SP'], w3([7, i, int(e * 1000), ns], dict(R25=0., R=0., N25=0., S25=e), AR, sd, .5, .052, G), AR, sd); s = E.gain('S25', 0, F.ALL); H3.append([E.ci(s - E.gain(a, 0, F.ALL))['lo'] > 0 for a in ('R25', 'R', 'N25')])
        Q = np.array(H3); print(f"G {G} | {ns} seeds | true gain {100 * e:.0f}: one {Q[:, 0].mean():.2f}, two {Q[:, :2].all(1).mean():.2f}, three {Q.all(1).mean():.2f} ({n} worlds)", flush=True)
