"""lab inkphys loop/surround.py: the judge 11:41:02. Each 'surround' feature's gap (painted minus real) beside the shift the mask alone makes (the same real letters with painted letters' masks minus without: maskctl/F_painted_HALF.npz). Both as means, in units of the real letters' SD. If |shift| >= half of |gap|, the feature is not used against a painter. Runs only AFTER the round's read (it needs ROUND/FEATREAD.json).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import round as RD
def rows(R, M, idx, P):
    """R = real letters (letters x features), M = the same letters idx with painted masks, P = painted letters"""
    sd = np.nanstd(R, 0) + 1e-9; return (np.nanmean(P, 0) - np.nanmean(R, 0)) / sd, (np.nanmean(M, 0) - np.nanmean(R[idx], 0)) / sd          # gap, mask shift
def usable(gap, shift): return abs(shift) < .5 * abs(gap)
def main(rd, vs):
    D = f'{HERE}/{rd}'; os.path.exists(f'{D}/FEATREAD.json') or stop('not before the read'); out = dict(code=md5f(os.path.abspath(__file__)), rows=[])
    for h in ('P4A', 'P4B'):
        R = np.load(f'{D}/F_REAL_{h}.npz'); M = np.load(f'{HERE}/maskctl/F_painted_{h}.npz'); nm = R['names'].tolist(); M['names'].tolist() == nm or stop('names'); S = [n for g, fs in RD.groups(nm).items() if g.startswith('surround') for n in fs]; J = [nm.index(n) for n in S]
        for v in vs:
            Z = np.load(f'{D}/F_{v}_{h}.npz'); ib = next(t for t in json.load(open(f'{D}/TASKS_{h}_{v}.json'))['tasks'] if t['id'] == f'{v}|crop|0')['ib']
            for fr in RD.FR:
                gm, s = rows(R['F_' + fr][:, J], M['F_' + fr][:, J], M['idx'], Z['F_' + fr][ib][:, J])
                for n, a, b in zip(S, gm, s): out['rows'].append(dict(half=h, version=v, frame=fr, feature=n, gap=round(float(a), 3), mask_shift=round(float(b), 3), usable=bool(usable(a, b))))
    for v in vs:
        print(v, '(mean gap painted - real, and the shift from the mask alone, in SD of real letters; P4A crop | P4A window | P4B crop | P4B window)')
        for n in sorted({r['feature'] for r in out['rows']}, key=lambda n: -np.mean([abs(r['gap']) for r in out['rows'] if r['feature'] == n and r['version'] == v])):
            q = [r for r in out['rows'] if r['feature'] == n and r['version'] == v]; print(f'  {n:14s}', ' | '.join(f'{r["gap"]:+.2f} mask {r["mask_shift"]:+.2f}' for r in q), '| usable in', sum(r['usable'] for r in q), 'of 4')
    json.dump(out, open(f'{D}/SURROUND.json', 'x'), indent=1); print(md5f(f'{D}/SURROUND.json'))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15')
    if sys.argv[1] == 'selftest':
        r = np.random.default_rng(0); R = r.normal(5, 2, (4000, 3)); i = np.arange(0, 4000, 2); M = R[i] + [0, 1, .3]; P = r.normal(5, 2, (4000, 3)) + [1, 1, 1]; g, s = rows(R, M, i, P); u = [usable(a, b) for a, b in zip(g, s)]; print(np.round(g, 2), np.round(s, 2), u, 'TEST', 'PASS' if u == [True, False, True] and np.allclose(s, [0, .5, .15], atol=.02) and np.allclose(g, .5, atol=.08) else 'FAIL')
    else: main(sys.argv[1], sys.argv[2].split(','))
