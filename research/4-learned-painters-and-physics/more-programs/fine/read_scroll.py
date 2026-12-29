"""lab fine read_scroll.py: property i. Clear letters of 0139 and 0814 against near bare, same rows as read_clear.py, beside Paris 4 (C_ROWS.json). differs = the two intervals of letter - near don't overlap and |difference| >= 3.6 joint se. 0814 has very few pieces and places: a direction at most.
"""
import sys, json; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; O, PX = R.O, R.PX
def main():
    Z = R.load('S'); sc = np.load(O.replace('/out', '/big') + '/FM_clearS.npz')['scroll'].astype(str); rows = {(r['row'], r['layers']): r for r in json.load(open(f'{O}/{PX}_ROWS.json'))}; S = {}; t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
    for s in ('PHerc0139', 'PHerc0814'): m = sc == s; z = {k: v[m] for k, v in Z.items()}; P = R.props(z); B = R.Boot(z['place']); S[s] = {k: B(v[:, 0] - v[:, 1]) + (B(v[:, 0] - v[:, 2:4].mean(1)),) for k, v in P.items()}; print(s, 'patches', int(m.sum()), 'places', len(set(z['place'])), 'bare grey per layer', z['mean'][:, 1, 0].mean(0).round(0).astype(int).tolist(), '\n   brightness letter - near per layer', (z['mean'][:, 0, 0] - z['mean'][:, 1, 0]).mean(0).round(1).tolist())
    out = []
    for k, r in rows.items():
        a, b = S['PHerc0139'][k], S['PHerc0814'][k]; p = r['pooled']; se = lambda q: abs(q[0] / q[3]) if q[3] else 9; d = a[0] - p[0]; out.append((r['shown'], abs(a[3]), f"{'P4-SHOWN ' if r['shown'] else '         '}{k[0]:56s} {k[1]:5s} | Paris 4 {t(p)} | 0139 {t(a)} (z {a[3]:+.1f}; far {a[4][0]:+.3f}) | 0814 {t(b)} | {'0139 DIFFERS' if (a[1] > p[2] or a[2] < p[1]) and abs(d) >= 3.6 * np.hypot(se(a), se(p)) else ''}"))
    for s, z, l in sorted(out, key=lambda o: (not o[0], -o[1])):
        if s or z >= 3: print(l)
if __name__ == '__main__': main()
