"""the polarity guard: v2's dials load for A and B as before; the same dials + Pm / Pw are refused for A and B and load for side '0211' (no build)"""
import sys, os, json; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import dv_run as R
T = sys.argv[1]; n = 0
for s in 'AB':
    J = json.load(open(f'{H}/dials/DIALS_{s}_v2off.json')); D, _ = R.load_dials(f'{H}/dials/DIALS_{s}_v2off.json', False, s); assert D == dict(R.dv.OFF, **J['dials']); n += 1
    for k in (dict(Pm=0.), dict(Pw=.3), dict(Pm=-.5, Pw=.2)):
        for side in (s, '0211'):
            f = f'{T}/pg.json'; json.dump(dict(side=side, dials=dict(J['dials'], **k)), open(f, 'w'))
            try: R.load_dials(f, False, side); r = 'loaded'
            except SystemExit as e: r = str(e)
            assert (r == 'loaded') == (side == '0211'), (side, k, r); n += 1
print('PASS', n, 'cases')
