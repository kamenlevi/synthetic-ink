"""mixes.py (lab scale128): the shares of every arm of the test page, made from the number of letters in each pool, and what they are worth.
  python mixes.py [all]                with the counts below (from the trainers' own pools; the block = a third of REAL64's count, as its first 867 windows hold; the program on the card prints the true numbers before a step). all = the whole list
  table(ARM, letters, bare)            letters: {pool: [faint, middle, strong]}, bare: {pool: bare spots}  ->  {pool: [faint, middle, strong share]}, {pool: bare share}
Pools: now = 47 of today's windows of 0139 (0814 is the judge and teaches nobody here), new = REAL1's 213 further windows of 0139, half = half P4A of Paris 4, big = the first 867 of REAL64's 2,600 windows (another part of Paris 4, 'the block'). OWN = scanned like 0211: now and new."""
import sys, json
MIX, K, OWN, P4 = (.45, .35, .20), 19200 * 8, ('now', 'new'), ('half', 'big')
def by(n, total): s = sum(n.values()); return {k: total * v / s for k, v in n.items()} if s else {k: 0. for k in n}
def table(arm, L, B):
    pick = lambda D, ks: {k: D[k] for k in ks if k in D}; c = lambda i, ks: {k: L[k][i] for k in ks if k in L}; H = {k: [0., 0., 0.] for k in L}; three = [k for k in L if k != 'big']
    for i in range(3):
        if arm in ('OLD', 'SAME'):                                     # RALLP_S's own way: every letter of the three old pools alike
            o = by(c(i, three), 1.)
            if arm == 'SAME': o = {**pick(o, OWN), **(by(c(i, P4), o['half']) if i else {'half': o['half'] / 2, 'big': o['half'] / 2})}          # the same part for Paris 4, now spread over both of its lists; faint: half and half, as in FLOOR (the judge 13:02:38)
        elif arm == 'FLOOR':                                           # a third from 0211's own kind of scan, two thirds Paris 4 (the judge 12:50:18)
            o = {**by(c(i, OWN), 1 / 3), **(by(c(i, P4), 2 / 3) if i else {'half': 1 / 3, 'big': 1 / 3})}          # faint: half P4A's list keeps a third of its own, because the big list's pale letters are pieces of clear marks
        elif arm == 'FLOOR_PLAIN': o = {**by(c(i, OWN), 1 / 3), **by(c(i, P4), 2 / 3)}
        else: sys.exit(f'REFUSED: no arm {arm}')
        for k, v in o.items(): H[k][i] = v
    b = by(pick(B, three), 1.) if arm in ('OLD', 'SAME') else {**by(pick(B, OWN), 1 / 3), **by(pick(B, P4), 2 / 3)}          # SAME takes OLD's bare papyrus, so that only the letters differ
    return H, {k: b.get(k, 0.) for k in L}
def worth(L, H): p = [(MIX[i] * H[k][i] / L[k][i], L[k][i]) for k in L for i in range(3) if H[k][i] > 0]; return 1 / sum(q * q * n for q, n in p), max(q for q, _ in p) * K
def scrolls(H): own = sum(MIX[i] * H[k][i] for k in OWN if k in H for i in range(3)); return 1 / (own ** 2 + (1 - own) ** 2), own
if __name__ == '__main__':
    q = 1 if sys.argv[1:] == ['all'] else 3; L = dict(now=[50, 70, 90], new=[166, 184, 185], half=[251, 243, 933], big=[2421 // q, 5976 // q, 8662 // q]); B = dict(now=254226, new=777469, half=652767, big=12300000 // q)
    for a in ('OLD', 'SAME', 'FLOOR', 'FLOOR_PLAIN'):
        H, b = table(a, L, B); assert all(abs(sum(H[k][i] for k in L) - 1) < 1e-9 for i in range(3)) and abs(sum(b.values()) - 1) < 1e-9; w, m = worth(L, H); s, own = scrolls(H); true = MIX[0] * K * H['half'][0] * 115 / 251; ownf = MIX[0] * K * (H['now'][0] + H['new'][0])
        print(f"{a:12s} worth {w:6,.0f} equal letters, {s:.2f} equal scrolls, own kind of scan {own:.0%} of the letter crops; most used letter {m:.0f} times; faint crops: own kind {ownf / (MIX[0] * K):.0%}, half P4A's 115 truly faint marks {true / (MIX[0] * K):.0%} ({true / 115:.0f} times each), pale pieces of clear marks the rest"); print('             ', {k: [round(x, 3) for x in H[k]] + [round(b[k], 3)] for k in L}, '(faint, middle, strong, bare)')
