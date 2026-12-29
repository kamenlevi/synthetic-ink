"""neff.py (lab scale128): how many DIFFERENT letters does a training really see? Letters are drawn with replacement: first a strength (45 % faint, 35 % middle, 20 % strong), then a pool by its share, then a letter of that pool. If letter i is drawn with chance p_i, the lessons are worth as much as 1 / sum(p_i^2) letters that all come up equally often (Kish's effective sample size). A pool of n letters that keeps a fixed share s of the crops can never let that number rise above n / s^2, however many letters the other pools bring.
Reads the records of finished trainings only (pools and shares); no scan, no label, no score.   python neff.py"""
import json, sys
F = 'LABS/'; MIX = (.45, .35, .20); K, LET = 19200, 8
J = json.load(open(f'{F}/first_painters/data/pod_out/c1222-real1s/out/out/T3__RALLP_S__0B__s511.json'))['pools']; R = json.load(open(f'{F}/labs/realp4/pod_out/c1222-real64/out/out/T3__P16__0B__s511.json'))['pools']
now, new, p4 = (J[k]['letters'] for k in ('now', 'new', 'p4')); big = R['P16']['letters']; assert R['now']['letters'] == now
def by_number(*n): t = [sum(q) for q in zip(*n)]; return [[a / b for a, b in zip(q, t)] for q in n]
def fixed(old, q, last):          # the last pool gets q per strength, the others share the rest by their numbers
    t = [sum(c) for c in zip(*old)]; return [[a / b * (1 - s) for a, b, s in zip(n, t, q)] for n in old] + [list(q)]
def root(groups):                 # groups of pools (scrolls): shares by the square root of their number of letters, per strength
    g = [[sum(c) for c in zip(*G)] for G in groups]; w = [[c ** .5 for c in q] for q in g]; t = [sum(c) for c in zip(*w)]; o = []
    for G, q, v in zip(groups, g, w): o += [[a / b * r / s for a, b, r, s in zip(n, q, v, t)] for n in G]
    return o
def show(name, pools, shares):
    s = sum(m * m * sum(a[c] ** 2 / n[c] for n, a in zip(pools, shares) if n[c]) for c, m in enumerate(MIX)); most = max((MIX[c] * a[c] / n[c], n[c], c) for n, a in zip(pools, shares) for c in range(3) if n[c]); tot = sum(map(sum, pools)); print(f'{name:58s} {tot:7,d} letters in the lists | worth {1 / s:7,.0f} equal letters | the most used letter comes up {most[0] * K * LET:6,.0f} times ({"faint middle strong".split()[most[2]]}, one of {most[1]})'); return 1 / s
b = show('P0 (today\'s letters alone)', [now], [[1, 1, 1]]); a = show('RALL (0139 only, 3.3 x)', [now, new], by_number(now, new)); c = show('RALLP_S (our best small reader)', [now, new, p4], by_number(now, new, p4)); d = show('R64 (the 64 x test)', [now, big], fixed([now], (0, 2 / 3, 2 / 3), big))
print(f'against P0: RALL {a / b:.1f} x, RALLP_S {c / b:.1f} x, R64 {d / b:.1f} x'); s = sum(m * q for m, q in zip(MIX, (1, 1 / 3, 1 / 3))); print(f"R64: {s:.0%} of the letter crops came from today's {sum(now)} letters, all faint ones from {now[0]}; with those shares fixed, endless Paris 4 letters would be worth {1 / sum(m * m * q * q / n for m, q, n in zip(MIX, (1, 1 / 3, 1 / 3), now)):,.0f}")
print('\nwhat a next reader would be worth, with the same lists:'); old = [now, new]; q = [x[2] for x in zip(*[by_number(now, new, p4)[i] for i in range(3)])] if 0 else by_number(now, new, p4)[2]; both = [x + y for x, y in zip(p4, big)]
show("RALLP_S's shares, Paris 4 = its 1,427 + the 17,059", old + [both], fixed(old, q, both)); show('two scroll groups by the square root of their numbers', old + [both], root([old, [both]])); show('every letter equally often', old + [both], by_number(now, new, both)); nof = [p4[0], both[1], both[2]]
show("the same three without the new faint ones: RALLP_S's shares", old + [nof], fixed(old, q, nof)); show('   square root', old + [nof], root([old, [nof]])); show('   every letter equally often', old + [nof], by_number(now, new, nof))
print("shares of Paris 4 in faint / middle / strong crops: RALLP_S", [round(x, 2) for x in q], '| square root', [round(x, 2) for x in root([old, [both]])[-1]], '| equal', [round(x, 2) for x in by_number(now, new, both)[-1]])
