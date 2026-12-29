"""PAINTER V3 = v2 + strength fix at a FIXED s (the judge: .80), on TODAY'S SPOTS (the matched spots failed their DEV look, 22:23). kit3.py 2fe7ce9e does numbers and verdict, unchanged. Before = painter v2, after = with the fix, same spots, same ink draws, so the change is truly paired.
RULE (66) 3c as ruled in (68): 0139's 10 % and 90 % points of 'strength', v2 against v3 on the same spots, averaged over 2,000 redraws of the fix's factor; 'no farther from real', four digits; 0814 printed.
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, kit3 as K
FIX = f'{H}/v3_strength.py'; TARGET = ['spread: strength']
def points(T, s, sc, n=2000):
    i = [k for k, x in enumerate(T['J']) if x['sc'] == sc]; w = K.F.weigh([T['J'][k] for k in i]); g = lambda S: np.array([S[k]['strength'] for k in i]); r = np.random.default_rng(9); b, lev = g(T['BLANK']), g(T['BASE']) - g(T['BLANK'])
    def p(v): e = np.argsort(v); c = np.cumsum(w[e]); c = (c - w[e] / 2) / c[-1]; return np.interp([.1, .9], c, v[e])
    real, a, c = p(g(T['REAL'])), p(g(T['BASE'])), np.mean([p(b + lev * r.gamma(1 / s ** 2, s ** 2, len(i))) for _ in range(n)], 0); ok = [abs(c[j] - real[j]) <= abs(a[j] - real[j]) for j in (0, 1)]
    print(f'  {sc}, {len(i)} letters:', ' | '.join(f"{q} % point: real {real[j]:+.4f}, v2 {a[j]:+.4f}, v3 {c[j]:+.4f}, distance {abs(a[j] - real[j]):.4f} -> {abs(c[j] - real[j]):.4f} {'no farther' if ok[j] else 'FARTHER'}" for j, q in ((0, 10), (1, 90)))); return all(ok)
if __name__ == '__main__':
    d, s, part = sys.argv[1], float(sys.argv[2]), sys.argv[3]; assert part in ('TUNE', 'FIT'); me = K.md5(os.path.abspath(__file__))
    if part == 'FIT': open(f'{d}/KIT3_LOOKS.txt', 'a').write(f"{time.strftime('%F %T')} | merged | {'; '.join(TARGET)} | strength {K.md5(FIX)} s {s} today's spots merge_s {me} kit {K.md5(K.__file__)}\n")
    T = K.load(d, part); J = T['J']; A = K.many(d, J, 'FIX', [FIX], [dict(s=s)], 8); f = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'; print(f"{'PAINTER V3 = v2 + strength, MERGED RUN' if part == 'FIT' else 'REHEARSAL ON TUNE'}, s = {s}, today's spots: {len(J)} letters. Painted - real, v2 -> v3. Tuning ground, not a result."); ok = K.verdict(K.lines(J, T['REAL'], T['BLANK'], T['BASE'], A), TARGET); n = T.get('cut', 0)
    for nm, i in (('TUNE', range(n)), ('DEV', range(n, len(J)))) if part == 'FIT' else (): g = lambda a: [a[k] for k in i]; l = K.lines(*map(g, (J, T['REAL'], T['BLANK'], T['BASE'], A))); print(f"  {nm} half alone: {TARGET[0]}: {f(l[TARGET[0]][0])} -> {f(l[TARGET[0]][1])}"); near = abs(l[TARGET[0]][1][0]) < abs(l[TARGET[0]][0][0]); ok &= near or nm == 'TUNE'
    print('  RULE 3c, same spots, mean of 2,000 redraws of the factor (0139 decides, 0814 printed):'); c3 = points(T, s, 'PHerc0139'); points(T, s, 'PHerc0814'); ok &= c3; print('MERGED:' if part == 'FIT' else 'REHEARSAL:', 'PASS' if ok else 'NO PASS', '| merge_s', me, 'kit', K.md5(K.__file__))
