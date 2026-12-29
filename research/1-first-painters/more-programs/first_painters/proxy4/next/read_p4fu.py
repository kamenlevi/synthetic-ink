"""PARIS4 ROUND 2 FOLLOW-UPS: SCORE FU PARTS + THE FU READ ON P4A's FAINT LETTERS ((261) e674PLACE_A2 1 FU2 / FU3, fired by (277) be7b15a6 6; the painter lab).
read_p4r2.py 4d262088 (the checker CHECKED 01:37) imported UNCHANGED for its letters, score / common / est, its weight() and parts for every filed Round 2 cell, and F_T.
  score: one part per FU weight (the 11 runs of train3p4fu 80315333 only), pinned by its own record: arm 'FU2'+CELL (FU2) or 'R2'+CELL (FU3), fu, r2cell, cell '0B', p4cell 'P4A',
         seed, steps (FU2 38 400, FU3 19 200), not dry, F_FE3 = read_p4r2's FV for the cell's paint (T cells F_T, A40 None), kit / items / hosts / C / R10 as Round 2,
         trainers train3p4fu (TF) and train3p4r2 (read_p4r2's TR2) in the record's code, weights re-hashed. Part fields as read_p4r2's (cpu, 3 threads, this file's md5).
  read (once, after all 11 FU parts): statistics on CELL MEANS over seeds, est()'s place weights, place bootstrap (rng 59, 4000 draws), on the letters finite in every included seed, as read_p4r2.
    s2 = pooled between-seed variance of per-seed scores over Read R2-1's 17 cells with FU3's added seeds (T1R40 / T2R40 / T4R40 / A40 then 4 seeds each); FU2 cells are not in s2 (other steps).
    FU3, (261) 1: Q1 FIRST LOOK = Read R2-1's filed line, copied from READ_R2_1.json 9d92a9b9 (not recomputed); Q1 SECOND LOOK WITH ADDED SEEDS = mean(T1R40, T2R40, T4R40) - A40 on all 4 seeds
      at 99 % (z 2.576): interval = estimate +- z sqrt(SD_boot^2 + sum_c w_c^2 s2 / n_c); words AHEAD / BEHIND / NO DIFFERENCE SHOWN; TRAINABLE if the lower end > -0.02; SEED-SENSITIVE by leaving
      any one seed out, as read_p4r2. Both looks side by side; the total false-alarm chance for Q1 over the two looks, about 6 %, is stated. Controls are re-printed as in Read R2-1.
    FU2, (261) 1: BESIDE, NO WORD, 95 % widened: (FU2T2R40 - FU2A40) - (T2R40 - A40), the 19 200-step cells on seeds 511 / 512 only (paired with FU2's seeds); also each 2x cell alone, each 2x - 1x,
      and the two differences. Disclosed on the line: at 38 400 steps the cosine LR schedule is stretched over the longer run, not continued from the 19 200-step run (the checker 08:56).
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4r2 as RR; sys.argv = _argv
PM, P, R = RR.PM, RR.P, RR.R; R.md5(RR.__file__) == '4d262088c11df7123dcd6796a9e78ba2' or R.stop('read_p4r2.py is not the checked 4d262088')
TF = '80315333be1b481fb1ac3c813e263c26'           # train3p4fu.py md5 (the checker GO 09:13)
R2READ = '9d92a9b93816d7c4c50b8088c01756a8'       # READ_R2_1.json, the checker byte-equal 08:44, (277) be7b15a6
RUNS = {('FU2', 'T2R40', 511): 38400, ('FU2', 'T2R40', 512): 38400, ('FU2', 'A40', 511): 38400, ('FU2', 'A40', 512): 38400,
        ('FU3', 'T1R40', 513): 19200, ('FU3', 'T1R40', 514): 19200, ('FU3', 'T2R40', 513): 19200, ('FU3', 'T2R40', 514): 19200,
        ('FU3', 'T4R40', 513): 19200, ('FU3', 'T4R40', 514): 19200, ('FU3', 'A40', 514): 19200}
def nm(fu, x, s): return f'T3__{"FU2" if fu == "FU2" else "R2"}{x}__0B__s{s}'
NAMES = {nm(fu, x, s): (fu, x, s) for fu, x, s in RUNS}; ME = lambda: R.md5(os.path.abspath(__file__))
def weight(a, n):
    n in NAMES or R.stop(f'{n}: not an FU run'); fu, x, s = NAMES[n]
    r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); f = RR.FV[RR.CELLS[x][0]]
    (J['arm'], J['fu'], J['r2cell'], J['cell'], J['p4cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items'], J['hosts'], J['c_file'], J['r10']) == (('FU2' if fu == 'FU2' else 'R2') + x, fu, x, '0B', 'P4A', s, RUNS[(fu, x, s)], False, RR.KIT_M, RR.ITEMS_M, RR.HOSTS_M, RR.C_M, RR.R10) \
        and c.get('train3p4fu.py') == TF and c.get('train3p4r2.py') == RR.TR2 and (J['F_FE3'] is None if f is None else abs(J['F_FE3'] - f) < 1e-12) and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, trainers, F_FE3, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = PM.letters_p4m(); print('P4A letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); R.md5(a.r2read) == R2READ or R.stop('R2READ is not READ_R2_1.json 9d92a9b9')
    S, parts, LET, out, J = {}, [], None, [], {}
    def load(f, n, code, h):
        nonlocal LET; os.path.exists(f) or R.stop(f'part {n} missing'); Q = np.load(f)
        str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
        LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S.update(json.loads(str(Q['S']))); parts.append((os.path.basename(f), R.md5(f)))
    CELLS, NM = {}, {}
    for x, (_, ss) in RR.CELLS.items():                                                  # Read R2-1's filed parts, read_p4r2's own checks
        for s in ss: load(f'{a.r2partdir}/part_{RR.nm(x, s)}.npz', RR.nm(x, s), RR.ME(), RR.weight(a, RR.nm(x, s)))
        CELLS[x] = tuple(ss); NM[x] = {s: RR.nm(x, s) for s in ss}
    for n, (fu, x, s) in NAMES.items():                                                  # the 11 FU parts
        load(f'{a.partdir}/part_{n}.npz', n, ME(), weight(a, n))
        if fu == 'FU3': CELLS[x] = CELLS[x] + (s,); NM[x][s] = n
    CELLS['FU2T2R40'], CELLS['FU2A40'] = (511, 512), (511, 512); NM['FU2T2R40'] = {s: nm('FU2', 'T2R40', s) for s in (511, 512)}; NM['FU2A40'] = {s: nm('FU2', 'A40', s) for s in (511, 512)}
    CELLS['T2R40@511-512'], CELLS['A40@511-512'] = (511, 512), (511, 512); NM['T2R40@511-512'] = {s: RR.nm('T2R40', s) for s in (511, 512)}; NM['A40@511-512'] = {s: RR.nm('A40', s) for s in (511, 512)}
    S2C = list(RR.CELLS)                                                                   # s2 over Read R2-1's 17 cells (Q1 cells with the added seeds)
    all(len(CELLS[x]) == 4 for x in ('T1R40', 'T2R40', 'T4R40', 'A40')) or R.stop('a Q1 cell does not have 4 seeds')
    Pk, L, C = PM.letters_p4m(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    G = lambda x, fn: np.array([[fn(S[NM[x][s]][i], i) for i in range(len(L))] for s in CELLS[x]])
    def eline(tag, val):        # est() as every Paris4 read (controls)
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 ROUND 2 FU READ ((261) 1 FU2 / FU3, fired by (277) 6; P4A faint letters): letters {C}; T {a.t_md5}, C {a.c_md5}; cells {[(x, list(ss)) for x, ss in CELLS.items()]}; parts {parts}')
    ca = eline('CONTROL (a): AR alone INTACT (ii)', G('AR', it)); cb = eline('CONTROL (b): AR - PUB, letter and NEAR swapped by a coin', G('AR', sw) - G('PUB', sw))
    ok = bool(ca[1] > 0 and cb[1] <= 0 <= cb[2]); out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); J['controls_pass'] = ok
    IT = {x: G(x, it) for x in CELLS}; keep = np.all([np.isfinite(v).all(0) for v in IT.values()], 0); pl = pl0[keep]
    up, g = np.unique(pl, return_inverse=True); nl = np.bincount(g, minlength=len(up)); f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
    rng = np.random.default_rng(59); WP = [np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)) for _ in range(4000)]; one = np.ones(len(up))
    CM = {x: np.mean(IT[x][:, keep], 0) for x in CELLS}; ps = {x: [f(IT[x][j, keep], one) for j in range(len(CELLS[x]))] for x in S2C}
    dof = sum(len(v) - 1 for v in ps.values()); s2 = sum((len(v) - 1) * np.var(v, ddof=1) for v in ps.values()) / dof
    J['s2_pooled'] = dict(value=s2, dof=dof, cells=S2C, per_seed=ps); out.append(f'SEED NOISE: pooled s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over Read R2-1\'s {len(S2C)} cells with FU3\'s added seeds; common letters {int(keep.sum())} on {len(up)} places')
    def word(lo, hi): return 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
    def stat(w, M):
        V = sum(c * M[x] for x, c in w.items()); return f(V, one), np.array([f(V, wp) for wp in WP]).std(ddof=1)
    def wline(tag, w, z, worded=True, trainable=False):
        v, sb = stat(w, CM); vs = sum(c * c * s2 / len(CELLS[x]) for x, c in w.items()); h = z * np.sqrt(sb ** 2 + vs); lo, hi = v - h, v + h; wd = word(lo, hi) if (worded and ok) else ''
        J[tag] = dict(value=v, lo=lo, hi=hi, sd_boot=sb, seed_var=vs, z=z, weights=w, word=wd); s = f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] (sd_boot {sb:.4f}, seed part {np.sqrt(vs):.4f}, z {z})' + (f' -> {wd}' if wd else '')
        if trainable: J[tag]['trainable'] = bool(lo > -.02); s += f'; {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -.02)'
        if wd:        # SEED-SENSITIVE: leave any one seed of any cell in the statistic out, as read_p4r2
            flips = []
            for x in w:
                for j, sd_ in enumerate(CELLS[x]):
                    if len(CELLS[x]) < 2: continue
                    M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); v2, sb2 = stat(w, M2)
                    n2 = {y: len(CELLS[y]) - (y == x) for y in w}; h2 = z * np.sqrt(sb2 ** 2 + sum(c * c * s2 / n2[y] for y, c in w.items())); w2 = word(v2 - h2, v2 + h2)
                    w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
            J[tag]['seed_sensitive'] = flips; s += f'; {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}'
        out.append(s); return v, lo, hi
    Q1 = 'Q1: does tuned paint add on top of 40 real letters? mean(T1R40, T2R40, T4R40) - A40'; F1 = json.load(open(a.r2read))['x'][Q1]; J['Q1 first look (filed)'] = F1
    out.append('FU3, Q1, BOTH LOOKS SIDE BY SIDE ((261) 1; total false-alarm chance for Q1 over the two looks about 6 %, stated):')
    out.append(f'  FIRST LOOK (Read R2-1, filed, READ_R2_1.json {R2READ[:8]}; 95 %, 2 seeds for T*R40, 3 for A40): {F1["value"]:+.4f} [{F1["lo"]:+.4f}, {F1["hi"]:+.4f}] -> {F1["word"]}; ' + ('TRAINABLE' if F1.get('trainable') else 'NOT SHOWN TRAINABLE'))
    wline('  SECOND LOOK WITH ADDED SEEDS (99 %, 4 seeds each): ' + Q1, {'T1R40': 1 / 3, 'T2R40': 1 / 3, 'T4R40': 1 / 3, 'A40': -1}, 2.576, trainable=True)
    out.append('FU2, LONGER TRAINING (38 400 steps), BESIDE, NO WORD (95 %, widened; disclosed: at 38 400 steps the cosine LR schedule is STRETCHED over the longer run, not continued from the 19 200-step run; the 19 200-step cells on seeds 511 / 512 only, paired with FU2):')
    wline('  (FU2T2R40 - FU2A40) - (T2R40 - A40) at 19 200, seeds 511 / 512', {'FU2T2R40': 1, 'FU2A40': -1, 'T2R40@511-512': -1, 'A40@511-512': 1}, 1.96, worded=False)
    wline('  FU2T2R40 - FU2A40 (2x steps)', {'FU2T2R40': 1, 'FU2A40': -1}, 1.96, worded=False)
    wline('  T2R40 - A40 (19 200 steps, seeds 511 / 512)', {'T2R40@511-512': 1, 'A40@511-512': -1}, 1.96, worded=False)
    wline('  FU2T2R40 - T2R40 (2x - 1x, seeds 511 / 512)', {'FU2T2R40': 1, 'T2R40@511-512': -1}, 1.96, worded=False)
    wline('  FU2A40 - A40 (2x - 1x, seeds 511 / 512)', {'FU2A40': 1, 'A40@511-512': -1}, 1.96, worded=False)
    for x in ('FU2T2R40', 'FU2A40'): wline(f'  {x} alone, INTACT (cell mean)', {x: 1}, 1.96, worded=False)
    out.append('HONESTY: the FU read, once, after all 11 FU parts; Q1 second look at 99 %, tagged, beside the filed first look; FU2 beside, no word; FU1 / FU4 did not fire ((277) 6); s2 excludes the FU2 cells.')
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, code=ME(), parts=parts, letters=C, cells={x: list(ss) for x, ss in CELLS.items()}, r2read=R2READ), open(a.out + '.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir', 'r2partdir', 'r2read', 'out'))]; p.add_argument('--name', default='')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
