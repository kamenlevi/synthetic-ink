"""PAINTER V3, MERGED (the test rules sec. 3 d): matched bare spots (host3.py) + strength fix at a FIXED s, judged together against painter v2 on today's spots. kit3.py 2fe7ce9e does the numbers and the verdict, unchanged.
BEFORE = painter v2 on today's spot (the stored numbers) | AFTER = painter v2 + fix on the matched spot | 'bare' in the print = today's bare spot; the matched bare spot - real is printed beside the strength lines, because the strength line must be read against the new spots (the checker, 22:02).
HOW 'MET' IS READ HERE: open before and halved = painter v2 on today's spots against painter v3, as above; the paired change = painter v2 -> v3 ON THE SAME MATCHED SPOTS, because today's and matched spots are different papyrus and their luck would drown the fix. NEW and WORSE: today's painter v2 against painter v3.
RULE (66) 3c HERE (the checker, 22:19): 0139's 10 % and 90 % points of 'strength', painter v2 against v3 ON THE SAME MATCHED SPOTS, each point averaged over 2,000 redraws of which of the five nearest spots is taken (and of the fix's factor); 'no farther from real' as filed, four digits. Across different spots the rule fails by luck in 97 % of redraws with an unchanged painter (RULE3C_LUCK.txt).
No number is fitted here: s is filed by the judge, the spot rule was made on TUNE. So the halves need no crossing; TUNE and DEV are printed alone too. The ink is drawn with the same random numbers before and after.

       merge3.py run DIR OUTDIR s PART[,PART] HOSTDIR             PART = TUNE,DEV is the look (logged); TUNE alone is a rehearsal"""
import json, os, pickle, shutil, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import numpy as np, kit3 as K, host3 as HO; from scipy import ndimage as ndi; from multiprocessing import get_context
FIX = f'{H}/v3_strength.py'; TARGET = ['spread: strength']; PR = int(os.environ.get('PROCS', 8))
def put(a):
    x, q, d, o = a; c = x['f'][:2]; D, P = HO.get(c); z = dict(np.load(f"{d}/{x['f']}")); h = P.names[q['win']]; cut = lambda a: np.array(a[..., q['y']:q['y'] + 160, q['x']:q['x'] + 160]); t = cut(D.T(h)); sd, _ = K.Q1.region(z['K'], np.ones((160, 160), bool)); free = z['free'] & (ndi.distance_transform_edt(~((t >= 64) & (sd > 6))) >= 20); st = tuple(float(v) for v in HO._W['px'].norm_stats(D, [h])[0])
    z |= dict(B=cut(D.V(h)), free=free, Nh=z['N'] & free & ~cut(P.bad[q['win']]), st=np.array([z['st'][0], st])); n = K.nums(z['B'], z | dict(lp=0.), False); assert abs(n['strength'] - q['num']['strength']) < 1e-6, 'other numbers than host3 stored'; np.savez(f"{o}/{x['f']}", **z); return 1
def rule3c(d, hd, s, parts, n=2000):
    S = K.load(d, 'TUNE')['REAL']; sdv = np.array([np.std([r[g] for r in S]) for g in HO.G]); J, R, lev, B5 = [], [], [], []
    for part in parts.split(','):
        T = K.load(d, part); C = pickle.load(open(f'{hd}/HOST3_{part}.pkl', 'rb')); _, F5 = HO.choose(T, C, sdv, five=True)
        for k, x in enumerate(T['J']):
            if x['sc'] == 'PHerc0139': J.append(x); R.append(T['REAL'][k]['strength']); lev.append(T['BASE'][k]['strength'] - T['BLANK'][k]['strength']); B5.append([C[k][j]['num']['strength'] for j in F5[k]])
    w = K.F.weigh(J); lev = np.array(lev); r = np.random.default_rng(9)
    def pts(v): e = np.argsort(v); c = np.cumsum(w[e]); c = (c - w[e] / 2) / c[-1]; return np.interp([.1, .9], c, v[e])
    real = pts(np.array(R)); A, B = [], []
    for _ in range(n): b = np.array([x[r.integers(len(x))] for x in B5]); A.append(pts(b + lev)); B.append(pts(b + lev * r.gamma(1 / s ** 2, s ** 2, len(J))))
    a, b = np.mean(A, 0), np.mean(B, 0); ok = [abs(b[j] - real[j]) <= abs(a[j] - real[j]) for j in (0, 1)]; print(f'  RULE 3c, 0139, {len(J)} letters, same matched spots, mean of {n} redraws:', ' | '.join(f"{p} % point: real {real[j]:+.4f}, v2 {a[j]:+.4f}, v3 {b[j]:+.4f}, distance {abs(a[j] - real[j]):.4f} -> {abs(b[j] - real[j]):.4f} {'no farther' if ok[j] else 'FARTHER'}" for j, p in ((0, 10), (1, 90)))); return all(ok)
if __name__ == '__main__':
    if sys.argv[1] == 'build':
        d, pack, hd, o, part = sys.argv[2:7]; R = f'{H}/../../..'; os.makedirs(o, exist_ok=True); T = K.load(d, part); C = pickle.load(open(f'{hd}/HOST3_{part}.pkl', 'rb')); S = K.load(d, 'TUNE')['REAL']; b = HO.choose(T, C, np.array([np.std([r[g] for r in S]) for g in HO.G])); assert min(b) >= 0
        for f in ('unit.npy', 'LETTERS.json', 'HOSTS.json'): shutil.copy(f'{d}/{f}', f'{o}/{f}')
        with get_context('spawn').Pool(PR, HO.world, ((d, pack, f'{R}/data/a3speed/kit_real_v3/SPLIT3.json', ''),)) as P: print(part, sum(P.map(put, [(x, C[k][b[k]], d, o) for k, x in enumerate(T['J'])], chunksize=8)), 'letters on their matched spots')
    else:
        d, o, s, parts, hd = sys.argv[2:7]; s = float(s); look = parts == 'TUNE,DEV'; assert look or parts == 'TUNE'; T = K.load(d, 'FIT' if look else 'TUNE'); J = T['J']
        if look: open(f'{d}/KIT3_LOOKS.txt', 'a').write(f"{time.strftime('%F %T')} | merged | {'; '.join(TARGET)} | host3 {K.md5(HO.__file__)} strength {K.md5(FIX)} s {s} merge3 {K.md5(os.path.abspath(__file__))} kit {K.md5(K.__file__)}\n")
        bare = K.many(o, J, 'BLANK', procs=PR); v2 = K.many(o, J, 'BASE', procs=PR); A = K.many(o, J, 'FIX', [FIX], [dict(s=s)], PR); f = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'; print(f"{'PAINTER V3 MERGED' if look else 'REHEARSAL ON TUNE'}, s = {s}: {len(J)} letters. Painted - real: painter v2 on today's spots -> painter v3 on matched spots. Tuning ground, not a result."); L = K.lines(J, T['REAL'], T['BLANK'], T['BASE'], A); M = K.lines(J, T['REAL'], bare, v2, A); ok = K.verdict({k: (*v[:2], M[k][2], *v[3:]) if k in TARGET else v for k, v in L.items()}, TARGET); hm = all(abs(M[k][1][0]) <= .5 * abs(M[k][0][0]) for k in TARGET); ok &= hm
        for k in ('mean: strength', 'spread: strength', 'mean: halo 2-8 px', 'spread: halo 2-8 px'): print(f'  on the matched spots, {k}: bare {f(M[k][3])} | painter v2 {f(M[k][0])} | painter v3 {f(M[k][1])}')
        print('  halved on the same matched spots too (the checker, 22:18):', hm); n = T.get('cut', 0); pt = {}
        for nm, i in (('TUNE', range(n)), ('DEV', range(n, len(J)))) if look else ():
            g = lambda a: [a[k] for k in i]; l = K.lines(*map(g, (J, T['REAL'], T['BLANK'], T['BASE'], A))); [print(f'  {nm} half alone: {t}: {f(l[t][0])} -> {f(l[t][1])}') for t in TARGET + ['mean: strength']]
        sc = np.array([x['sc'] for x in J])
        for q in K.F.SC:
            i = np.flatnonzero(sc == q); w = K.F.weigh([J[k] for k in i])
            for nm, S in (('real', T['REAL']), ('painter v2 today', T['BASE']), ('painter v3', A)): v = np.array([S[k]['strength'] for k in i]); e = np.argsort(v); c = np.cumsum(w[e]); c = (c - w[e] / 2) / c[-1]; pt[q, nm] = [float(np.interp(p / 100, c, v[e])) for p in (10, 50, 90)]; print(f"  {q} {nm:17s} 'strength' points", ' '.join(f'{p}%: {y:+.4f}' for p, y in zip((10, 50, 90), pt[q, nm])))
        c3 = rule3c(d, hd, s, parts); ok &= c3
        print('MERGED:' if look else 'REHEARSAL:', 'PASS' if ok else 'NO PASS', '| merge3', K.md5(os.path.abspath(__file__)), 'kit', K.md5(K.__file__))
