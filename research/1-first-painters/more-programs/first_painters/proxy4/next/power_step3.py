"""
"""
import os, sys, numpy as np; from multiprocessing import Pool; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/coverage2.py').read(); a = s.index("    for h in H: out"); b = s.index("    return np.array(out, float), vt"); s = s[:a] + '    return v, H[1][2], H[2][2]\n' + s[b + len("    return np.array(out, float), vt\n"):]; s = s[:s.index("if __name__ ==")]; exec(compile(s, 'coverage2', 'exec'), globals())
if __name__ == '__main__':
    n, pr = int(sys.argv[1]), int(sys.argv[2]); print(f'{n} worlds a row; found = lower 99.2 % bound above 0')
    with Pool(pr) as P:
        for G, w in ((.033, 'middle'), (.055, 'noisier, 25 % level'), (.075, 'worst, 10 % level')):
            for k in (3, 5, 8):
                o = np.array(P.map(world, [('V2', 'own', G, k, 10 ** 6 + i) for i in range(n)], chunksize=20))
                for j, name in ((1, 'ADD '), (2, 'ADDC')): f = lambda e: (o[:, 0] + e - o[:, j] > 0).mean(); print(f'{w:20s} {k} seeds {name}: half-width {100 * o[:, j].mean():4.1f} | found at a true gap of ' + ', '.join(f'{100 * e:.0f}: {f(e):.0%}' for e in (.03, .05, .08, .10, .12, .17)) + f' | truly equal: above -4 {(o[:, 0] - o[:, j] > -.04).mean():.0%}, above -1.5 {(o[:, 0] - o[:, j] > -.015).mean():.0%}', flush=True)
    for arms, w in ((3, 'RP, SO, NO'), (4, 'RP, RP25, SO, NO')): print(w + ': ' + '; '.join(f'{k} seeds {arms * 4 * k} runs ${arms * 4 * k * .245:.0f}, worst ${arms * 4 * k * .245 * 1.2:.0f}' for k in (3, 5, 8)))
