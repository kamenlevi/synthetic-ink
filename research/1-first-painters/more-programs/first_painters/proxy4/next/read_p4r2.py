"""PARIS4 ROUND 2: SCORE PARTS + READ R2-1 ON P4A's FAINT LETTERS ((260) ebee92e8 3-4, amended by (264) c9cf7295, (265) acdd04e0, (267) f42a4db5, (268) 5dcPLACE_A94, (269) b383b180; (257) 7400eb32 3; the painter lab).
read_p4m.py 38aa64c6 (lab p4mirror, the checker CHECKED 00:18) imported UNCHANGED for letters_p4m (P4A letters = LAB's PLACES_P4_letters 'P4A' list, exact, in order) and, through it, read_p4 f5c82d99 / read_p4f 15382029 / read_mix (score, common, est).
  score: one part per weight. PUB = MB-0B s511-513 by MR2_SEAL (read_p4.weight, unchanged). A Round 2 cell (tag T3__R2<CELL>__0B__sS) is pinned by its own record: arm 'R2'+cell, cell '0B', p4cell 'P4A', seed in the cell's seeds,
         steps 19200, not dry, kit_P4A 122a3561 / ITEMS3_P4A dPLACE_G8dc3, trainer train3p4r2 (TR2 below), F_FE3 equal to the cell's filed value (None for anchors), hosts HOSTS_P4M, c_file C_PUBF_M, r10 R10, weights re-hashed. Part fields as read_p4m's.
  read (R2-1, once, after every core cell): statistics on CELL MEANS (each cell's per-letter mean over its seeds), one common letter set (finite in every loaded seed), est()'s place weights; SD_boot = place bootstrap (rng 59, 4000 draws, places only);
    s2 = pooled between-seed variance of per-seed scores within all loaded cells, PUB included; interval = estimate +- z sqrt(SD_boot^2 + sum_c w_c^2 s2 / n_c), z 1.96 (95 %) / 2.24 (97.5 %).
    CONTROLS (as every Paris4 read, with AR = PUB + all P4B letters in PUBR's role): (a) AR alone INTACT, lower end > 0; (b) AR - PUB, letter and NEAR swapped by coin rng 6464, takes in 0; est() paired by seed. Words only if both pass.
    PRIMARY (95 %) Q1 mean(T1R40, T2R40, T4R40) - A40, + TRAINABLE (lower end > -.02). SECONDARY (97.5 %): Q2 (T4R40 - T1R40) / 2 per doubling (MORE HELPS / MORE HURTS / NO TREND SHOWN); Q3 mean(T1R0, T2R0, T4R0) - PUB + TRAINABLE;
      Q4 (T4R0 - T1R0) / 2; Q5 mean(T*R40) - mean(T*R0); Q6 mean(T1R0, T4R0, T1R40) - mean(U1R0, U4R0, U1R40). TUNING (97.5 %): TQ0a T'1R0 - U1R0; TQ0b T'1R40 - A40; TQ1 T1R0 - U1R0 ('method A's brightness matches the 40-letter sample, not the half's 1 264 letters').
      TQ3 (C6S) not read: C6S not in the launch ((269), RESULT_P4TUNE_ADD1). SEED-SENSITIVE: a word changes when any one seed of any cell in it is left out. Family statements as (260) 3 / (268) 2; no family word.
    BESIDE, no word: every cell - PUB; WORTH in letters (piecewise linear in log2(1 + n) through PUB 0, A10 10, A40 40, AR N_ALL; outside: '< 0' / '> all'), with its place-bootstrap interval; T_L R40 - A40 and T_L R0 - PUB per level; curvature T2 - (T1 + T4) / 2 in F1 / F2;
      the real ladder at T2 (T2Rn - T2R0, T2Rn - A_n, n = 10 / 40 / all); tuned - untuned at T1R0, T4R0, T1R40; T' - T at level 1 (R0, R40); BARE-FIRING per cell (mean on bare NEAR sites, cell - PUB).
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
import read_p4m as PM; P, R = PM.P, PM.R; R.md5(PM.__file__) == '38aa64c644d3e4cf8a44914209ef0f77' or R.stop('read_p4m.py is not the checked 38aa64c6')
TR2 = '6dacd7bbde82519cd08b5fc5d94c5de9'      # train3p4r2.py md5, the checker CHECKED 01:36 (ROUND 2 PACKAGE CHECKED)
M0_G8, G8_ALL, N_ALL = 0.11015919997499535, 0.0836173406, 1542       # N_ALL: P4B's listed faint letters (PLACES_P4_letters 69ce2343 'P4B'), AR's 'all' on WORTH's axis; the judge to confirm
C_M, R10, KIT_M, ITEMS_M, HOSTS_M = PM.C_M, 'de1b6d060bea33f1ba17d974edb19526', PM.KIT_M, PM.ITEMS_M, PM.HOSTS_M
F_T = 1.36 * json.load(open('LABS/p4mirror/out/C_PUBF_M.json'))['C']['G8'] / M0_G8; R.md5('LABS/p4mirror/out/C_PUBF_M.json') == C_M or R.stop('C_PUBF_M differs')
S2, S3 = (511, 512), (511, 512, 513); FV = {None: None, 'U': 1.36, 'T': F_T, 'Tp': 1.36 * G8_ALL / M0_G8}
CELLS = {'PUB': (None, S3), 'A10': (None, S2), 'A40': (None, S3), 'AR': (None, S3), 'T1R0': ('T', S3), 'T2R0': ('T', S2), 'T4R0': ('T', S2), 'T1R40': ('T', S2), 'T2R40': ('T', S2), 'T4R40': ('T', S2),
         'T2R10': ('T', S2), 'T2Rall': ('T', S2), 'U1R0': ('U', S3), 'U4R0': ('U', S2), 'U1R40': ('U', S2), 'Tp1R0': ('Tp', S3), 'Tp1R40': ('Tp', S3)}
nm = lambda x, s: P.nm('PUB', s) if x == 'PUB' else f'T3__R2{x}__0B__s{s}'; ME = lambda: R.md5(os.path.abspath(__file__))
def weight(a, n):
    if n.split('__')[1] == 'MB': return P.weight(a, n)
    x, s = n.split('__')[1][2:], int(n.split('__')[3][1:]); x in CELLS and x != 'PUB' and s in CELLS[x][1] and n == nm(x, s) or R.stop(f'{n}: not a Round 2 cell / seed'); TR2 is not None or R.stop('train3p4r2 md5 not filled in yet')
    r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); f = FV[CELLS[x][0]]
    (J['arm'], J['r2cell'], J['cell'], J['p4cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items'], J['hosts'], J['c_file'], J['r10']) == ('R2' + x, x, '0B', 'P4A', s, 19200, False, KIT_M, ITEMS_M, HOSTS_M, C_M, R10) \
        and c.get('train3p4r2.py') == TR2 and (J['F_FE3'] is None if f is None else abs(J['F_FE3'] - f) < 1e-12) and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, trainer, F_FE3, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = PM.letters_p4m(); print('P4A letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); S, parts, LET = {}, [], None
    for x, (_, ss) in CELLS.items():
        for s in ss:
            n = nm(x, s); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing'); Q = np.load(f); h = weight(a, n)
            str(Q['code']) == ME() and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = PM.letters_p4m(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    G = lambda x, fn, ss=None: np.array([[fn(S[nm(x, s)][i], i) for i in range(len(L))] for s in (ss or CELLS[x][1])]); out, J = [], {}
    def line(tag, val):        # est() as every Paris4 read: paired by seed, seeds then places resampled
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 ROUND 2 READ R2-1 ((260) 3-4 as amended; P4A faint letters): letters {C}; T {a.t_md5}, C {a.c_md5}; cells {[(x, list(ss)) for x, (_, ss) in CELLS.items()]}; parts {parts}')
    ca = line('CONTROL (a): AR alone INTACT (ii)', G('AR', it)); cb = line('CONTROL (b): AR - PUB, letter and NEAR swapped by a coin', G('AR', sw) - G('PUB', sw))
    ok = bool(ca[1] > 0 and cb[1] <= 0 <= cb[2]); out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); J['controls_pass'] = ok
    IT = {x: G(x, it) for x in CELLS}; BA = {x: G(x, bare) for x in CELLS}; keep = np.all([np.isfinite(v).all(0) for v in IT.values()], 0); pl = pl0[keep]
    up, g = np.unique(pl, return_inverse=True); nl = np.bincount(g, minlength=len(up)); f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
    rng = np.random.default_rng(59); WP = [np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)) for _ in range(4000)]
    CM = {x: np.mean(IT[x][:, keep], 0) for x in CELLS}; CB = {x: np.mean(BA[x][:, keep], 0) for x in CELLS}; one = np.ones(len(up))
    ps = {x: [f(IT[x][j, keep], one) for j in range(len(CELLS[x][1]))] for x in CELLS}; dof = sum(len(v) - 1 for v in ps.values()); s2 = sum((len(v) - 1) * np.var(v, ddof=1) for v in ps.values()) / dof
    J['s2_pooled'] = dict(value=s2, dof=dof, per_seed={x: v for x, v in ps.items()}); out.append(f'SEED NOISE: pooled between-seed variance s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over {len(CELLS)} cells, PUB included')
    def stat(w, M=CM, sd=True):
        V = sum(c * M[x] for x, c in w.items()); v = f(V, one); B = np.array([f(V, wp) for wp in WP]); return v, B.std(ddof=1), sum(c * c * s2 / len(CELLS[x][1]) for x, c in w.items())
    def word(lo, hi, kind): return (('AHEAD', 'BEHIND', 'NO DIFFERENCE SHOWN') if kind == 'd' else ('MORE HELPS', 'MORE HURTS', 'NO TREND SHOWN'))[0 if lo > 0 else 1 if hi < 0 else 2]
    def wline(tag, w, z, kind='d', worded=True, trainable=False):
        v, sb, vs = stat(w); h = z * np.sqrt(sb ** 2 + vs); lo, hi = v - h, v + h; wd = word(lo, hi, kind) if (worded and ok) else ''
        J[tag] = dict(value=v, lo=lo, hi=hi, sd_boot=sb, seed_var=vs, z=z, weights=w, word=wd); s = f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] (sd_boot {sb:.4f}, seed part {np.sqrt(vs):.4f}, z {z})' + (f' -> {wd}' if wd else '')
        if trainable: J[tag]['trainable'] = bool(lo > -.02); s += f'; {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -.02)'
        if wd:        # SEED-SENSITIVE: leave any one seed of any cell in the statistic out
            flips = []
            for x in w:
                for j, sd_ in enumerate(CELLS[x][1]):
                    if len(CELLS[x][1]) < 2: continue
                    M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); V2 = sum(c * M2[y] for y, c in w.items()); v2 = f(V2, one); B2 = np.array([f(V2, wp) for wp in WP])
                    n2 = {y: len(CELLS[y][1]) - (y == x) for y in w}; h2 = z * np.sqrt(B2.std(ddof=1) ** 2 + sum(c * c * s2 / n2[y] for y, c in w.items())); w2 = word(v2 - h2, v2 + h2, kind)
                    w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
            J[tag]['seed_sensitive'] = flips; s += f'; {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}'
        out.append(s); return v, lo, hi
    mean = lambda xs, c=1.0: {x: c / len(xs) for x in xs}; add = lambda *ds: {k: sum(d.get(k, 0) for d in ds) for d in ds for k in d}
    TR40, TR0 = ['T1R40', 'T2R40', 'T4R40'], ['T1R0', 'T2R0', 'T4R0']
    out.append('PRIMARY (95 %):'); wline('Q1: does tuned paint add on top of 40 real letters? mean(T1R40, T2R40, T4R40) - A40', add(mean(TR40), {'A40': -1}), 1.96, trainable=True)
    out.append('SECONDARY (97.5 % each; about 16 % family chance of one false alarm over Q1-Q6, stated, no family word):')
    wline('Q2: does more tuned paint help with 40 letters? slope per doubling (T4R40 - T1R40) / 2', {'T4R40': .5, 'T1R40': -.5}, 2.24, kind='s')
    wline('Q3: does tuned paint help with no real Paris4 letters? mean(T1R0, T2R0, T4R0) - PUB', add(mean(TR0), {'PUB': -1}), 2.24, trainable=True)
    wline('Q4: slope per doubling with no real letters (T4R0 - T1R0) / 2', {'T4R0': .5, 'T1R0': -.5}, 2.24, kind='s')
    wline('Q5: do 40 real letters add on top of tuned paint? mean(T*R40) - mean(T*R0)', add(mean(TR40), mean(TR0, -1.0)), 2.24)
    wline('Q6: does tuning beat untuned paint? mean(T1R0, T4R0, T1R40) - mean(U1R0, U4R0, U1R40)', add(mean(['T1R0', 'T4R0', 'T1R40']), mean(['U1R0', 'U4R0', 'U1R40'], -1.0)), 2.24)
    out.append("TUNING FAMILY (97.5 % each; TQ0a, TQ0b, TQ1 read; TQ3 not run ((269): C6S not in the launch), TQ2 / TQ4 not run ((264) / (267)); family chance stated in (268) 2, no family word):")
    wline("TQ0a: paint at the half's all-letter brightness (T', F_FE3 x 0.76 of M0) vs untuned: T'1R0 - U1R0", {'Tp1R0': 1, 'U1R0': -1}, 2.24)
    wline("TQ0b: T' paint on top of 40 real letters: T'1R40 - A40", {'Tp1R40': 1, 'A40': -1}, 2.24)
    wline("TQ1: T1R0 - U1R0 (paint matched to the 40-letter sample, ~1.57x the half's typical letter; method A's brightness matches the 40-letter sample, not the half's 1 264 letters)", {'T1R0': 1, 'U1R0': -1}, 2.24)
    out.append('BESIDE, no word (95 %, widened):')
    for x in CELLS: wline(f'  {x} alone, INTACT (cell mean)', {x: 1}, 1.96, worded=False)      # (260) 4: every cell's mean and interval (the checker 00:21 (2))
    for x in CELLS:
        if x != 'PUB': wline(f'  {x} - PUB', {x: 1, 'PUB': -1}, 1.96, worded=False)
    for L_ in (1, 2, 4): wline(f'  T{L_}R40 - A40', {f'T{L_}R40': 1, 'A40': -1}, 1.96, worded=False); wline(f'  T{L_}R0 - PUB', {f'T{L_}R0': 1, 'PUB': -1}, 1.96, worded=False)
    wline('  curvature F1: T2R0 - (T1R0 + T4R0) / 2', {'T2R0': 1, 'T1R0': -.5, 'T4R0': -.5}, 1.96, worded=False); wline('  curvature F2: T2R40 - (T1R40 + T4R40) / 2', {'T2R40': 1, 'T1R40': -.5, 'T4R40': -.5}, 1.96, worded=False)
    for n_, t_, a_ in (('10', 'T2R10', 'A10'), ('40', 'T2R40', 'A40'), ('all', 'T2Rall', 'AR')): wline(f'  ladder at T2, n = {n_}: {t_} - T2R0', {t_: 1, 'T2R0': -1}, 1.96, worded=False); wline(f'  ladder at T2, n = {n_}: {t_} - {a_}', {t_: 1, a_: -1}, 1.96, worded=False)
    for t_, u_ in (('T1R0', 'U1R0'), ('T4R0', 'U4R0'), ('T1R40', 'U1R40')): wline(f'  tuned - untuned: {t_} - {u_}', {t_: 1, u_: -1}, 1.96, worded=False)
    for p_, t_ in (('Tp1R0', 'T1R0'), ('Tp1R40', 'T1R40')): wline(f"  T' - T: {p_} - {t_} (0.76x vs 1.2x M0)", {p_: 1, t_: -1}, 1.96, worded=False)
    for x in CELLS:
        if x != 'PUB': v, sb, vs = stat({x: 1, 'PUB': -1}, CB); out.append(f'  BARE-FIRING {x} - PUB: {v:+.4f} (sd_boot {sb:.4f})'); J[f'bare {x}'] = dict(value=v, sd_boot=sb)
    xs = np.log2(1 + np.array([0, 10, 40, N_ALL])); anc = ['PUB', 'A10', 'A40', 'AR']
    def worth(d, ys):
        if not np.all(np.diff(ys) > 0): return float('nan')
        if d < ys[0]: return -1.0
        if d > ys[-1]: return float('inf')
        return float(2 ** np.interp(d, ys, xs) - 1)
    Vp = {x: f(CM[x], one) for x in CELLS}; Vb = {x: np.array([f(CM[x], wp) for wp in WP]) for x in CELLS}
    for x in CELLS:
        if x in anc: continue
        w0 = worth(Vp[x], [Vp[y] for y in anc]); wb = np.array([worth(Vb[x][b], [Vb[y][b] for y in anc]) for b in range(len(WP))]); lo, hi = np.nanpercentile(np.where(np.isinf(wb), 1e9, wb), [2.5, 97.5])
        fmt = lambda v: '< 0' if v < 0 else '> all' if v >= 1e9 or np.isinf(v) else 'n/a' if np.isnan(v) else f'{v:.0f}'
        out.append(f'  WORTH({x}) in letters: {fmt(w0)} [{fmt(lo)}, {fmt(hi)}] (log2(1 + n) through PUB 0 / A10 10 / A40 40 / AR {N_ALL}; place bootstrap, cell means; disclosed: the AR pool also holds not-faint P4B ink, so its N_ALL = the listed faint letters is a label, the judge 00:23)'); J[f'worth {x}'] = dict(value=w0, lo=float(lo), hi=float(hi))
    out.append('HONESTY: Read R2-1, once, after every core cell; Q1 at 95 %, Q2-Q6 and TQ0a / TQ0b / TQ1 at 97.5 %; intervals widened for seed noise by (260) 3; T worded per (268) 2; C6S / C6 / C6SD / PUBF-A not in this read.')
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, code=ME(), parts=parts, letters=C, cells={x: list(ss) for x, (_, ss) in CELLS.items()}, N_ALL=N_ALL, G8_ALL=G8_ALL, F=FV), open(a.out + '.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir', 'out'))]; p.add_argument('--name', default='')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
