"""r5_letters.py M DESIGN: round 5's power when faint marks, clear letters, or both decide. Noise from the two posted looks (FIRST_LOOK.json, CLEAR_FIRST.json), printed intervals only. Rules 'today' and 'satt' of r5_sharp.py, segment error in.
k = how much larger a gain shows on clear letters than on faint marks, in raw units. NOT KNOWN. True gain on faint marks +.0105 raw (+.030 full at .35), on clear letters k x that.
both = faint + clear x (faint noise / clear noise), a weight fixed by noise alone, before any score. rho = correlation of the two noises, not known: 0 and .5. P4B's clear letters are assumed like P4A's; the place layout is the faint marks'."""
import sys, os, json, numpy as np; from scipy import stats; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r5_sharp as S; S.RULES = ('today', 'satt'); FT = 'LABS/first_painters/loop/ft/'
def noise(f): J = json.load(open(f))['rows']; vb = np.mean([np.var(v['each'], ddof=1) for v in J.values()]); t = stats.t.ppf(1 - .05 / 12, 4); return float(np.mean([(v['hw'] / t) ** 2 - vb / 3 for v in J.values()]) ** .5), float(vb ** .5)
(Pf, sf), (Pc, sc) = noise(FT + 'first/FIRST_LOOK.json'), noise(FT + 'clear/CLEAR_FIRST.json')
if __name__ == '__main__':
    m, d = int(sys.argv[1]), sys.argv[2]; print(f'noise raw, places / start spread: faint {Pf:.4f} / {sf:.4f}, clear {Pc:.4f} / {sc:.4f}, ratio {Pc / Pf:.2f} / {sc / sf:.2f}'); a = float(np.hypot(Pf, sf / 6 ** .5) / np.hypot(Pc, sc / 6 ** .5)); print(f'weight of clear in both: {a:.2f}')
    def see(P, s, sl): r = [S.sim(d, m, P=P, s=s, sl=sl, share=x) for x in (0., .5, 1.)]; return ' '.join(f"{u} {min(q[u][0] for q in r):.2f}-{max(q[u][0] for q in r):.2f}" for u in S.RULES)
    print(f'{m} rows, {d}: faint marks decide      ', see(Pf, sf, .35))
    for k in (1., 2.2, 3., 5.):
        print(f'{m} rows, {d}: k = {k}: clear decide    ', see(Pc, sc, .35 * k), '| both, rho 0 ', see(np.hypot(Pf, a * Pc), np.hypot(sf, a * sc), .35 * (1 + a * k)), '| both, rho .5 ', see((Pf ** 2 + (a * Pc) ** 2 + a * Pf * Pc) ** .5, (sf ** 2 + (a * sc) ** 2 + a * sf * sc) ** .5, .35 * (1 + a * k)), flush=True)
