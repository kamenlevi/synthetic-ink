""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, kit3 as K
if __name__ == '__main__':
    f, C = sys.argv[1:3]; m = K.mod(f); T = K.load(C, 'DEV')
    for nm, g, P in (('true fix', f, [m.TRUTH]), ('do nothing', f, [m.OFF]), ('noise only', f'{H}/v3_noise.py', [dict(a=1.)])):
        ok = 0; bad = []; sh = []
        for k in range(40):
            J = [x | dict(id=x['id']) for x in T['J']]; out = []; os.environ['V3_NOISE'] = str(k); J = J if nm != 'true fix' else [x | dict(id=x['id'] + 1000000 * (k + 1)) for x in J]
            L = K.lines(T['J'], T['REAL'], T['BLANK'], T['BASE'], K.many(C, J, 'FIX', [g], P, 6)); ok += K.verdict(L, m.TARGET, out.append); bad += [l.split(':', 2)[1] for l in out if l.startswith(('  NEW', '  WORSE'))]; sh.append(L[m.TARGET[0]][1][0] / L[m.TARGET[0]][0][0])
        print(f'{nm}: {ok} of 40 PASS; blocking lines {len(bad)} {sorted(set(bad))[:5]}; target distance left, middle of 40: {np.median(sh):.2f}', flush=True)
