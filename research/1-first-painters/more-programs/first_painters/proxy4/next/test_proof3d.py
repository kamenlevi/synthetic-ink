"""
1 the same statistics as rule59's ADDC when every cell reads every place; 2 known truths: P = R, P = .5 R, yardstick blind; 3 how often the parity line passes over made-up repeats against the power it prints; 4 carry: a patch moved to a window with another brightness keeps its values in reader units; 5 refusals"""
import contextlib, io, json, os, subprocess, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P; from scipy import stats
Q = np.load(sys.argv[1]); out = sys.argv[2]; nr = int(sys.argv[3]) if len(sys.argv) > 3 else 200; CE = {'0B': (111, 112, 113, 114), '1A': (121, 122, 123, 124), '1B': (131, 132, 133, 134)}; me = P.A.md5f(f'{H}/proof3d.py'); pl = sorted(set(Q['comp'].tolist())); gi = np.array([pl.index(c) for c in Q['comp']])
def fake(d, arm, cells, ink, g, pe, sd_l=.15, sd_s=.02):
    os.makedirs(d, exist_ok=True); W = {}
    for c in cells:
        mine = np.array([i for i in range(len(gi)) if c in P.READS[str(Q['set'][i])]])
        for s in CE[c]: n = f'T3__{arm}__{c}__s{s}'; W[n] = n; X = .5 + g.normal(0, sd_l / 2 ** .5, (5, len(mine))); X[4] += ink * (1 + pe[gi[mine]]) + g.normal(0, sd_s); np.savez(f'{d}/PROOF__{n}.npz', X=X, letter=mine, b=Q['rows'][mine, 1], comp=Q['comp'][mine], set=Q['set'][mine], same=Q['rows'][mine, 3] == Q['rows'][mine, 9], meta=json.dumps(dict(run=n, weights=n, pairs='x', scorer=me, dry=True)))
    json.dump(dict(arm=arm, weights=W, dry=True, split=''), open(f'{d}/SEAL.json', 'w')); return d
g = np.random.default_rng(8); pe = g.normal(0, .3, len(pl)); all3 = ('0B', '1A', '1B')
R = P.load(fake(f'{out}/R0', 'RP', ('0B', '1B'), .12, g, pe), f'{out}/R0/SEAL.json'); p, N, D = P.table(R, 'INK AWAY FROM PLACE', sets=['SEL']); a = P.est(N, D); X = np.stack([D[c] for c in sorted(D)]); Y = np.zeros(X.shape[:3] + (3,)); Y[..., 0] = X[..., 0]; M = np.zeros((len(N), 3)); M[:, 0] = N[:, 0]; b = P.W.R59.Rule(dict(RP=Y), M).bound('RP', bins=(0,)); print(f"1 rule59 {b['v']:+.5f} +/- {b['addc']:.5f}, proof3d {a[0]:+.5f} +/- {a[1]:.5f}: {'SAME' if abs(b['v'] - a[0]) < 1e-9 and abs(a[1] / b['addc'] - 1) < .05 else 'DIFFERENT'}")
for k, (r, q, cells) in {'P = R, two cells': (.12, .12, ('0B', '1B')), 'P = R, three cells': (.12, .12, all3), 'P = half of R, three cells': (.12, .06, all3), 'yardstick blind': (0, 0, all3)}.items():
    n = k.replace(' ', '_').replace(',', '').replace('=', 'is'); fr, fp = fake(f'{out}/{n}_R', 'RP', cells, r, g, pe), fake(f'{out}/{n}_P', 'XS', all3, q, g, pe); res = f'{out}/{n}.json'; os.path.exists(res) and os.rename(res, res + '.old'); f = io.StringIO()
    with contextlib.redirect_stdout(f): P.proof(fr, f'{fr}/SEAL.json', fp, f'{fp}/SEAL.json', res)
    if k == 'P = R, three cells': print(f.getvalue())
    print('2', k, '->', json.load(open(res))['word'])
for cells, w in ((('0B', '1B'), 'two cells'), (all3, 'three cells')):
    for q, t in ((.12, 'P = R'), (.096, 'P = .8 R, the edge')):
        ok = []; pw = []
        for i in range(nr):
            pr = g.normal(0, .3, len(pl)); pp = g.normal(0, .3, len(pl)); DD = {}; RR = {}
            for c in cells:
                mine = np.array([j for j in range(len(gi)) if c in P.READS[str(Q['set'][j])]]); n = np.bincount(gi[mine], minlength=len(pl)).astype(float); mk = lambda ink, e: np.array([np.where(n > 0, np.bincount(gi[mine], ink * (1 + e[gi[mine]]) + g.normal(0, .15, len(mine)) + g.normal(0, .02), minlength=len(pl)) / np.maximum(n, 1), np.nan) for _ in range(4)])[:, :, None]; r_ = mk(.12, pr); DD[c] = mk(q, pp) - P.BAR * r_; RR[c] = r_; NN = np.maximum(NN, n[:, None]) if c != cells[0] else n[:, None]
            kp = NN[:, 0] > 0; z = P.est(NN[kp], {c: d[:, kp] for c, d in DD.items()}, nb=400); ok.append(z[0] - z[1] > 0); pw.append(P.power(P.est(NN[kp], {c: d[:, kp] for c, d in RR.items()}, nb=400))[1])
        print(f'3 {w}, {t}: parity passes in {np.mean(ok):.0%} of {nr} made-up repeats (unrelated places); power printed on average {np.mean(pw):.0%}')
v = np.random.default_rng(1).integers(90, 160, (3, 400, 400)).astype(np.uint8); w = np.clip(v.astype(float)[:, ::-1] * .8 + 30, 0, 255).astype(np.uint8); K = np.zeros((160, 160), bool); K[70:90, 70:90] = True; c = P.versions(v, w, K, (0, 0), (200, 200), (100, 100), (125., 20.), (130., 16.)); Km = P.AS.sdist(K) <= 8; e = ((c['tgtink'][:, Km] - 130.) / 16 - (v[:, :160, :160][:, Km] - 125.) / 20); print('4 carried patch, largest difference in reader units', round(float(abs(e).max()), 3), '(rounding allows', round(.5 / 16, 3), '); outside the patch unchanged', bool((c['tgtink'][:, ~Km] == w[:, 100:260, 100:260][:, ~Km]).all()))
r = subprocess.run([sys.executable, '-B', f'{H}/proof3d.py', 'score', 'x', sys.argv[1], 'x', 'x', f'{fp}/SEAL.json', f'{out}/no', '--device', 'cpu', '--dry'], capture_output=True, text=True).stderr.strip().splitlines()[-1]; print('5 paint without the list:', r)
