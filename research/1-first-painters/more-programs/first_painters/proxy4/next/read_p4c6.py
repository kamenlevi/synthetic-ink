"""PARIS4 HALO READ: SCORE C6 / C6T PARTS + THE TQ2 / TQ2T READ ON P4A's FAINT LETTERS (the test rules / (274a) ba03a933, (275) 042f7d33, (276) cd222ba8 / (276a); notes (283) 6f3cdc45 1 and (287) 12228973 4; the painter lab).
Made from read_p4dva8.py 5cc61ffb (its frame / stat / wline / WORTH, unchanged); read_p4dva 5b2712e0 and read_p4r2 4d262088 are IMPORTED UNCHANGED. Two cells are added to R2-1's 17: C6 and C6T, seeds 511-513 each.
  
         kit / items / hosts / c_file as read_p4r2's mirror pins, mode FE3, F_FE3 = T1R0's own (1e-12), P_FE3 .505 (C6) / .299 (C6T), neigh strict, code train3c6.py 2b10a508, c6dial.py fe209731, train3p4r2.py 6dacd7bb
         
  read (once, when the six parts and R2-1's 41 parts are scored):
    CONTROLS: (a) AR alone INTACT, (b) AR - PUB coin-swapped, the yardstick, all equal to READ_R2_1.json 9d92a9b9 (|diff| < 1e-9) and (a) / (b) pass, else FAULT, no word.
    Statistics: read_p4dva8's, on the 19 cells: common letter set finite in every loaded seed, est()'s place weights, SD_boot (rng 59, 4000 draws), widened as (260) 3 with s2 pooled over the 19 cells (24 + 4 = 28 df; checked at import).
    WORDED (97.5 % each, z 2.24, tuning family): TQ2 C6 - T1R0; TQ2T C6T - T1R0. AHEAD / BEHIND / NO DIFFERENCE SHOWN; SEED-SENSITIVE by leaving one seed of either cell out; each with its BARE-FIRING check (rank-based, 95 %, widened).
    BESIDE, no word (95 %, widened): C6, C6T, T1R0 alone; C6 - C6T; C6, C6T, T1R0 - PUB; the ring curve per 0.1 of ring share (least squares through the three cells at .089 / .320 / .468); C6, C6T - U1R0; WORTH in letters.
    Printed with it: both conventions of context share, (276) 4 (a)'s line, and that this is P4A only, so no halo arm is confirmed on both halves ((290)).

       read_p4c6.py read ROOTS PARTDIR PARTDIR_DV OUT --r2read READ_R2_1.json --note294 AFTERPOD.txt + read_p4r2's freeze / test rules args   (PARTDIR_DV holds the C6 / C6T parts)"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4dva as A; sys.argv = _argv
R2, R, P, PM = A.R2, A.R, A.P, A.PM; R.md5(A.__file__) == '5b2712e068102723bba626580caf88ec' or R.stop('read_p4dva.py is not 5b2712e0')
S3 = A.S3; R2READ = A.R2READ
DV8 = {'C6': .505, 'C6T': .299}      # P_FE3, the filed neighbour rates
DV = dict(DV8); CELLS = dict(R2.CELLS) | {x: ('T', S3) for x in DV8}
DOF = sum(len(ss) - 1 for _, ss in CELLS.values()); (A.DOF17, DOF) == (24, 28) or R.stop(f's2 df {A.DOF17} / {DOF}, not 24 / 28')
C6PY, C6DIAL, C6TPY = '2b10a508', 'fe209731', '4c104362'; RING = {'T1R0': .089, 'C6T': .320, 'C6': .468}      # ring share by (274c)'s rule: C6_C0 662f6c4d / C6T_C1 bed683bd / C6_C1 3ce0b7cb
NM = lambda x, s: f'T3__{x}__0B__s{s}' if x in DV else R2.nm(x, s); ME = lambda: R.md5(os.path.abspath(__file__))
def weight(a, n):
    x = n.split('__')[1]
    if x not in DV8: return R2.weight(a, n)
    s = int(n.split('__')[3][1:]); s in S3 and n == NM(x, s) or R.stop(f'{n}: not a {x} seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); h8 = lambda k: str(c.get(k))[:8]
    (J['arm'], J['base'], J['cell'], J['p4cell'], J['train_half'], J['seed'], J['steps'], J['dry'], J['kit'], J['items'], J['hosts'], J['c_file'], J['mode'], J['neigh']) == (x, 'T1R0', '0B', 'P4A', 'P4B', s, 19200, False, R2.KIT_M, R2.ITEMS_M, R2.HOSTS_M, R2.C_M, 'FE3', 'strict') \
        and dict(J['spec']) == dict(paint='T', level=1, real_set='R0', seeds=[511, 512, 513]) and abs(J['P_FE3'] - DV8[x]) < 1e-12 and h8('train3c6.py') == C6PY and h8('c6dial.py') == C6DIAL and c.get('train3p4r2.py') == R2.TR2 and (x == 'C6' or h8('train3c6t.py') == C6TPY) \
        and abs(J['F_FE3'] - R2.F_T) < 1e-12 and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, code, P_FE3, F_FE3, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] in DV8 or R.stop('score only C6 / C6T here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = PM.letters_p4m(); print('P4A letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already')
    a.r2read or R.stop('--r2read READ_R2_1.json is needed'); R.md5(a.r2read) == R2READ or R.stop('READ_R2_1.json is not 9d92a9b9'); X2 = json.load(open(a.r2read))['x']
    a.note294 or R.stop('--note294: the after-pod note is needed')
    S, parts, LET = {}, [], None
    for x, (_, ss) in CELLS.items():
        for s in ss:
            n = NM(x, s); f = f'{a.partdir_dv if x in DV else a.partdir}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing'); Q = np.load(f, allow_pickle=False); h = weight(a, n)
            code = ME() if x in DV8 else R2.ME()
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = PM.letters_p4m(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    G = lambda x, fn, ss=None: np.array([[fn(S[NM(x, s)][i], i) for i in range(len(L))] for s in (ss or CELLS[x][1])]); out, J = [], {}
    def line(tag, val):        # read_p4dva's line, unchanged
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 HALO READ, TQ2 / TQ2T ((275) 042f7d33, (276) cd222ba8; P4A faint letters): letters {C}; T {a.t_md5}, C {a.c_md5}; READ_R2_1 {R2READ}; read_p4r2 {R2.ME()}; cells {[(x, list(ss)) for x, (_, ss) in CELLS.items()]}; parts {parts}')
    ta, tb = 'CONTROL (a): AR alone INTACT (ii)', 'CONTROL (b): AR - PUB, letter and NEAR swapped by a coin'
    ca = line(ta, G('AR', it)); cb = line(tb, G('AR', sw) - G('PUB', sw))
    IT = {x: G(x, it) for x in CELLS}; BA = {x: G(x, bare) for x in CELLS}
    def frame(cs):        # read_p4dva's frame, unchanged
        keep = np.all([np.isfinite(IT[x]).all(0) for x in cs], 0); up, g = np.unique(pl0[keep], return_inverse=True); nl = np.bincount(g, minlength=len(up))
        f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
        rng = np.random.default_rng(59); WP = [np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)) for _ in range(4000)]; one = np.ones(len(up))
        CM = {x: np.mean(IT[x][:, keep], 0) for x in cs}; CB = {x: np.mean(BA[x][:, keep], 0) for x in cs}
        ps = {x: [f(IT[x][j, keep], one) for j in range(len(CELLS[x][1]))] for x in cs}; dof = sum(len(v) - 1 for v in ps.values()); s2 = sum((len(v) - 1) * np.var(v, ddof=1) for v in ps.values()) / dof
        return dict(keep=keep, up=up, f=f, WP=WP, one=one, CM=CM, CB=CB, ps=ps, dof=dof, s2=s2)
    def stat(w, Z, M=None):
        M = Z['CM'] if M is None else M; V = sum(c * M[x] for x, c in w.items()); v = Z['f'](V, Z['one']); B = np.array([Z['f'](V, wp) for wp in Z['WP']]); return v, B.std(ddof=1), sum(c * c * Z['s2'] / len(CELLS[x][1]) for x, c in w.items())
    Y = frame(list(R2.CELLS)); yv, ysb, yvs = stat({'AR': 1, 'PUB': -1}, Y); yh = 1.96 * np.sqrt(ysb ** 2 + yvs); J['yardstick'] = dict(value=yv, lo=yv - yh, hi=yv + yh, sd_boot=ysb, seed_var=yvs, z=1.96, s2=Y['s2'], dof=Y['dof'], letters=int(Y['keep'].sum()), places=int(len(Y['up'])))
    out.append(f'CONTROL (yardstick): AR - PUB, R2-1\'s beside line on R2-1\'s 17 cells ({int(Y["keep"].sum())} letters on {len(Y["up"])} places, s2 {Y["s2"]:.3e} on {Y["dof"]} df): {yv:+.4f} [{yv - yh:+.4f}, {yv + yh:+.4f}] (sd_boot {ysb:.4f}, seed part {np.sqrt(yvs):.4f}, z 1.96)')
    def eq(X, ytag):
        ab = all(abs(J[t][q] - X[t][q]) < 1e-9 for t in (ta, tb) for q in ('value', 'lo', 'hi')) and all(J[t]['letters'] == X[t]['letters'] and J[t]['places'] == X[t]['places'] for t in (ta, tb))
        return bool(ab), bool(all(abs(J['yardstick'][q] - X[ytag][q]) < 1e-9 for q in ('value', 'lo', 'hi')))
    ab2, y2 = eq(X2, A.YTAG); y2 = bool(y2 and abs(Y['s2'] - X2['s2_pooled']['value']) < 1e-9 and Y['dof'] == X2['s2_pooled']['dof'])
    same = bool(ab2 and y2); ok = bool(same and ca[1] > 0 and cb[1] <= 0 <= cb[2]); J['controls_equal_r2_1'] = dict(a_b=ab2, yardstick_and_s2=y2); J['controls_pass'] = ok
    out.append(f'CONTROLS {"equal to READ_R2_1.json (a, b, yardstick, s2)" if same else "DIFFER: FAULT"}; ' + ('PASS' if ok else 'FAIL OR FAULT: NO WORD ON ANY LINE'))
    Z = frame(list(CELLS)); keep, up, CM, CB, s2, dof, ps = Z['keep'], Z['up'], Z['CM'], Z['CB'], Z['s2'], Z['dof'], Z['ps']; f, one, WP = Z['f'], Z['one'], Z['WP']
    J['common'] = dict(letters=int(keep.sum()), places=int(len(up)), filed='1 642 letters / 162 places', same_as_r2_1=bool((keep == Y['keep']).all()))
    out.append(f'COMMON LETTER SET: {int(keep.sum())} letters on {len(up)} places (beside the filed 1 642 / 162{"" if (int(keep.sum()), len(up)) == (1642, 162) else "; DIFFERENT"}; {"the same set as R2-1" if J["common"]["same_as_r2_1"] else "NOT R2-1s set"})')
    J['s2_pooled'] = dict(value=s2, dof=dof, cells=list(CELLS), per_seed=ps)
    out.append(f'SEED NOISE: pooled between-seed variance s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over {len(CELLS)} cells, PUB included (R2-1 {A.DOF17} df; C6, C6T + 4 = {DOF})')
    def word(lo, hi, kind):
        return (('AHEAD', 'BEHIND', 'NO DIFFERENCE SHOWN') if kind == 'd' else ('MORE HELPS', 'MORE HURTS', 'NO TREND SHOWN'))[0 if lo > 0 else 1 if hi < 0 else 2]
    def wline(tag, w, z, kind='d', worded=True, trainable=False):        # read_p4dva's wline
        v, sb, vs = stat(w, Z); h = z * np.sqrt(sb ** 2 + vs); lo, hi = v - h, v + h; wd = word(lo, hi, kind) if (worded and ok) else ''
        J[tag] = dict(value=v, lo=lo, hi=hi, sd_boot=sb, seed_var=vs, z=z, weights=w, word=wd); s = f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] (sd_boot {sb:.4f}, seed part {np.sqrt(vs):.4f}, z {z})' + (f' -> {wd}' if wd else '')
        if trainable: J[tag]['trainable'] = bool(lo > -.02); s += f'; {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -.02)'
        if wd:
            flips = []
            for x in w:
                for j, sd_ in enumerate(CELLS[x][1]):
                    if len(CELLS[x][1]) < 2: continue
                    M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); V2 = sum(c * M2[y] for y, c in w.items()); v2 = f(V2, one); B2 = np.array([f(V2, wp) for wp in WP])
                    n2_ = {y: len(CELLS[y][1]) - (y == x) for y in w}; h2 = z * np.sqrt(B2.std(ddof=1) ** 2 + sum(c * c * s2 / n2_[y] for y, c in w.items())); w2 = word(v2 - h2, v2 + h2, kind)
                    w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
            J[tag]['seed_sensitive'] = flips; s += f'; {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}'
        out.append(s); return v, lo, hi
    out.append('TUNING FAMILY, HALO (97.5 % each; the two worded lines):')
    for tg, x, q in (('TQ2', 'C6', "does a ring matched to the 40-letter sample help?"), ('TQ2T', 'C6T', "does a ring matched to the half's typical letter help?")):
        t = f'{tg}: {q} {x} - T1R0, INTACT (ii)'; wline(t, {x: 1, 'T1R0': -1}, 2.24); bv, bsb, bvs = stat({x: 1, 'T1R0': -1}, Z, CB); bh = 1.96 * np.sqrt(bsb ** 2 + bvs); tb_ = f'  BARE-FIRING check ({tg}): {x} - T1R0, mean rank on bare NEAR sites'; J[tb_] = dict(value=bv, lo=bv - bh, hi=bv + bh, sd_boot=bsb, seed_var=bvs, z=1.96); J[t]['bare_firing'] = bool(bv - bh > 0)
        out.append(f'{tb_}: {bv:+.4f} [{bv - bh:+.4f}, {bv + bh:+.4f}] (sd_boot {bsb:.4f}, seed part {np.sqrt(bvs):.4f}, z 1.96); ' + (f'BARE-FIRING (warning): {x} fires more on bare papyrus than T1R0 at 95 %' if bv - bh > 0 else 'not bare-firing'))
    out.append('BESIDE, no word (95 %, widened):')
    for x in ('T1R0', 'C6T', 'C6'): wline(f'  {x} alone, INTACT (cell mean)', {x: 1}, 1.96, worded=False)
    wline('  C6 - C6T', {'C6': 1, 'C6T': -1}, 1.96, worded=False)
    for x in ('T1R0', 'C6T', 'C6'): wline(f'  {x} - PUB', {x: 1, 'PUB': -1}, 1.96, worded=False, trainable=True)
    for x in ('C6T', 'C6'): wline(f'  {x} - U1R0 (untuned level 1)', {x: 1, 'U1R0': -1}, 1.96, worded=False)
    mr = np.mean(list(RING.values())); sr = sum((v_ - mr) ** 2 for v_ in RING.values()); wline('  ring curve: slope per +0.1 of ring share through T1R0 .089, C6T .320, C6 .468', {x: .1 * (v_ - mr) / sr for x, v_ in RING.items()}, 1.96, worded=False)
    xs = np.log2(1 + np.array([0, 10, 40, R2.N_ALL])); anc = ['PUB', 'A10', 'A40', 'AR']
    def worth(d, ys):        # read_p4r2's WORTH, as read_p4dva
        if not np.all(np.diff(ys) > 0): return float('nan')
        if d < ys[0]: return -1.0
        if d > ys[-1]: return float('inf')
        return float(2 ** np.interp(d, ys, xs) - 1)
    Vp = {x: f(CM[x], one) for x in anc + ['T1R0', 'C6T', 'C6']}; Vb = {x: np.array([f(CM[x], wp) for wp in WP]) for x in anc + ['T1R0', 'C6T', 'C6']}
    fmt = lambda v: '< 0' if v < 0 else '> all' if v >= 1e9 or np.isinf(v) else 'n/a' if np.isnan(v) else f'{v:.0f}'
    for x in ('T1R0', 'C6T', 'C6'):
        w0 = worth(Vp[x], [Vp[y] for y in anc]); wb = np.array([worth(Vb[x][b], [Vb[y][b] for y in anc]) for b in range(len(WP))]); lo, hi = np.nanpercentile(np.where(np.isinf(wb), 1e9, wb), [2.5, 97.5])
        out.append(f'  WORTH({x}) in letters: {fmt(w0)} [{fmt(lo)}, {fmt(hi)}] (as read_p4r2; this read\'s common set and bootstrap' + ')'); J[f'worth {x}'] = dict(value=w0, lo=float(lo), hi=float(hi))
    note = ''
    if a.note294:
        note = open(a.note294).read().strip(); out.append(f'DISCLOSED (after-pod check, (276) 5 / (285) 1b): {note}')
    out += ["DISCLOSED ((287) 4), context around a letter, like for like (donor fragments counted as other ink): real letters 0.306-0.311; T1R0's paint 0.367-0.380 (about 1.2x); C6T 0.52-0.54 (about 1.7x); C6 0.62-0.63 (about 2x). By (274c)'s filed ring rule: 0.089 / 0.320 / 0.468, the typical letter 0.306.",
            "DISCLOSED ((276) 4 (a)): the ring is matched with painted neighbours; that the reader treats them as real neighbouring ink is not measured.",
            "DISCLOSED ((275) 2): C6's and C6T's letters and paint are T1R0's draw for draw; their neighbours and the painted slots' augmentation are not. Neighbours are unsupervised (label 255). Soft paint beyond K is not audited.",
            "DISCLOSED: P4A's letters were seen in R2-1, READ A and QD3. P4A only: no halo arm is confirmed on both halves ((290)). Every reader learns from the same teacher. T1R0 is tuned paint at level 1; the 0211 recipe is untuned paint at level 4, so a halo there is untested.",
            "DISCLOSED ((303a)): scores are ranks against each window's own bare px; the BARE-FIRING check cannot see a uniform upward shift.",
            'replay: r3-c6-511r ran before (285); it is not scored here; run-to-run GPU noise is inside the seed part of the interval',
            f'HONESTY: read once, after all six parts; TQ2 and TQ2T at 97.5 % are the only worded lines, with no family word; intervals widened for seed noise by (260) 3 with s2 on {dof} df; R2-1\'s words are not re-read; no claim about 0211 itself.']
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n')
    json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, r2read=R2READ, P_FE3=DV8, ring=RING, code=ME(), read_p4r2=R2.ME(), parts=parts, letters=C,
                   cells={x: list(ss) for x, (_, ss) in CELLS.items()}, N_ALL=R2.N_ALL, note294=note), open(a.out + '.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir', 'partdir_dv', 'out'))]; p.add_argument('--name', default='')
    p.add_argument('--r2read', default=''); p.add_argument('--note294', default='')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
