"""PARIS4 DIVERSE PART A: SCORE DVA1 / DVA4 PARTS + THE QD1 / QD2 READ ON P4A's FAINT LETTERS (the test rules dd36a1fe sections 1, 4, 5, 6; (281i) 6b1ad067 the fixed painter, c2off; the painter lab).
Made from read_p4bsl.py 1a2b1858 (relative to read_p4fu5 5564eb45) by the same pattern, on Round 2's split: imports read_p4r2.py 4d262088 UNCHANGED (Read R2-1's code; -> read_p4m 38aa64c6 -> read_p4 / read_p4f / read_mix):
its weight() pins PUB and the 16 Round 2 cells; read_p4m's letters_p4m (P4A's 1 642 letters); read_p4's common ((105): refused without R114 3b23fa1a); read_mix's score / est; its CELLS, seeds, nm, TR2, kit / items / hosts, FV, N_ALL.
  score: one part per D weight (tags T3__DVA1__0B__sS = D1R0, level 1, 16 crops 8 / 4 / 2; T3__DVA4__0B__sS = D4R0, level 4, 32 crops 8 / 8 / 8; s511-513), pinned by dv_run's own record:
         arm, cell '0B', p4cell 'P4A' (the P4A-scored mirror half), train_half 'P4B', seed, steps 19200, not dry, not off, kit_P4A 122a3561 / ITEMS3_P4A dPLACE_G8dc3 / HOSTS_P4M 44d5a369 (read_p4r2's KIT_M / ITEMS_M / HOSTS_M),
         mode FE3, F_FE3 = read_p4r2's U value 1.36 (1e-12), info base U1R0 / U4R0, half 'P4A', side 'A', layout as above; dials_file = READY-A2's dial file md5, code dv_run.py / dv.py = READY-A2's adopted md5s,
         train3p4r2.py = read_p4r2's TR2 6dacd7bb; weights re-hashed. The three READY-A2 md5s are filled at adoption (refuses while they are placeholders). Part fields as read_p4r2's parts; code = this file's md5.
         NOT pinned (dv_run does not write them): r2cell, c_file, r10 (dv_run checks the C file and host table against mcell 'P4A' before training, but records neither C nor R10).
  read (once, when all six D parts and R2-1's 41 parts are scored):
    CONTROLS re-printed from R2-1's parts by read_p4r2's own lines: (a) AR alone INTACT (est(), paired by seed), (b) AR - PUB coin-swapped (rng 6464), and the yardstick AR - PUB (R2-1's beside line, widened,
      on R2-1's own 17-cell common set and 24-df s2). All three, and s2 / its df, must equal READ_R2_1.json 9d92a9b9's values (|diff| < 1e-9; letters / places equal) and (a) / (b) must pass as R2-1, else FAULT, no word.
    Statistics as read_p4r2 on CELL MEANS over one common letter set (finite in every loaded seed of the 19 cells), est()'s place weights, SD_boot = place bootstrap (rng 59, 4000 draws); widened as (260) 3:
      half-width z sqrt(SD_boot^2 + sum_c w_c^2 s2 / n_c), s2 pooled over R2-1's 17 cells plus DVA1 and DVA4 (24 + 4 = 28 df, from read_p4r2's seed counts; checked at import).
    QD1 (primary, 95 %, z 1.96): DVA4 - U4R0; AHEAD / BEHIND / NO DIFFERENCE SHOWN; TRAINABLE (lower end > -0.02); SEED-SENSITIVE as R2-1.
      RECIPE: 'DIVERSE PAINTER AHEAD (P4A)' if AHEAD, else 'diverse painter not shown ahead on P4A'.
    QD2 (secondary, 97.5 %, z 2.24): (DVA4 - DVA1) / 2 per doubling; MORE HELPS / MORE HURTS / NO TREND SHOWN; SEED-SENSITIVE as R2-1. Family false-alarm chance about 7.4 % ((281) 1), stated, no family word.
    BESIDE, no word (95 %, widened): DVA1 / DVA4 alone; D1 - U1R0 ((279)'s caveat); D1 - T1R0; D1 - T'1R0; D4 - T4R0; D4 - mean(T4R0, U4R0); D1 - PUB and D4 - PUB with TRAINABLE; D4 - A40; D4 - AR;
      WORTH(D1), WORTH(D4) as read_p4r2's WORTH; (D4 - D1) - (U4R0 - U1R0) (U1R0's caveat); BARE-FIRING as R2-1 (cell - PUB on bare NEAR sites) for DVA1, DVA4 and the comparators U4R0, U1R0; plus the QD1 bare-firing check DVA4 - U4R0, widened, tagged if its lower end > 0 (the checker 18:27).
    The common letter / place counts are printed beside 1 642 / 162. DISCLOSED lines of (281) 5 are printed with the read.

       read_p4dva.py read ROOTS PARTDIR PARTDIR_DV OUT --r2read READ_R2_1.json + read_p4r2's freeze / test rules args   (PARTDIR = R2-1's parts, r2/parts; PARTDIR_DV = the D parts)"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4r2 as R2; sys.argv = _argv
R, P, PM = R2.R, R2.P, R2.PM; R.md5(R2.__file__) == '4d262088c11df7123dcd6796a9e78ba2' or R.stop('read_p4r2.py is not 4d262088')
TR2, KIT_M, ITEMS_M, HOSTS_M, S3 = R2.TR2, R2.KIT_M, R2.ITEMS_M, R2.HOSTS_M, R2.S3; R2READ = '9d92a9b93816d7c4c50b8088c01756a8'; YTAG = '  AR - PUB'
DV = {'DVA1': ('D1R0', 'U1R0', dict(real=8, blank=4, pairs=2, crops=16)), 'DVA4': ('D4R0', 'U4R0', dict(real=8, blank=8, pairs=8, crops=32))}      # cell: (test rules name, its U base in dv_run, layout)
CELLS = dict(R2.CELLS) | {x: ('U', S3) for x in DV}      # paint kind 'U': untuned F_FE3 1.36, as the U cells ((281) 1)
DOF17 = sum(len(ss) - 1 for _, ss in R2.CELLS.values()); DOF = sum(len(ss) - 1 for _, ss in CELLS.values()); (DOF17, DOF) == (24, 28) or R.stop(f's2 df {DOF17} / {DOF}, not 24 / 28')
DVRUN, DVPY, DIALS_A = 'd9aa820a7d484046a2f55a9f669d24b7', '62777a9fae4e494b0488f9934cafae56', 'b469c5abc7c577083c1fed5d83afa273'      # READY-A2's adopted md5s (dv_run.py, dv.py, side A's c2off dial file)
len(DVRUN) == len(DVPY) == len(DIALS_A) == 32 or R.stop('READY-A2 md5s not filled in yet')
NM = lambda x, s: f'T3__{x}__0B__s{s}' if x in DV else R2.nm(x, s); ME = lambda: R.md5(os.path.abspath(__file__))
def weight(a, n):
    x = n.split('__')[1]
    if x not in DV: return R2.weight(a, n)
    s = int(n.split('__')[3][1:]); s in S3 and n == NM(x, s) or R.stop(f'{n}: not a {x} seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); I = J['info']
    (J['arm'], J['cell'], J['p4cell'], J['train_half'], J['seed'], J['steps'], J['dry'], J['off'], J['kit'], J['items'], J['hosts'], J['mode'], J['dials_file']) == (x, '0B', 'P4A', 'P4B', s, 19200, False, False, KIT_M, ITEMS_M, HOSTS_M, 'FE3', DIALS_A) \
        and (I['base'], I['half'], I['side'], I['layout']) == (DV[x][1], 'P4A', 'A', DV[x][2]) and c.get('dv_run.py') == DVRUN and c.get('dv.py') == DVPY and c.get('train3p4r2.py') == TR2 \
        and abs(J['F_FE3'] - R2.FV['U']) < 1e-12 and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, code, dials, F_FE3, layout, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] in DV or R.stop('score only DVA1 / DVA4 here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = PM.letters_p4m(); print('P4A letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already')
    a.r2read or R.stop('--r2read READ_R2_1.json is needed'); R.md5(a.r2read) == R2READ or R.stop('READ_R2_1.json is not 9d92a9b9'); X2 = json.load(open(a.r2read))['x']
    S, parts, LET = {}, [], None
    for x, (_, ss) in CELLS.items():
        for s in ss:
            n = NM(x, s); f = f'{a.partdir_dv if x in DV else a.partdir}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing'); Q = np.load(f, allow_pickle=False); h = weight(a, n); code = ME() if x in DV else R2.ME()
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = PM.letters_p4m(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    G = lambda x, fn, ss=None: np.array([[fn(S[NM(x, s)][i], i) for i in range(len(L))] for s in (ss or CELLS[x][1])]); out, J = [], {}
    def line(tag, val):        # read_p4r2's own line: est(), paired by seed, per-line finite letters
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 DIVERSE PART A READ, QD1 / QD2 ((281) dd36a1fe 4; P4A faint letters): letters {C}; T {a.t_md5}, C {a.c_md5}; READ_R2_1 {R2READ}; read_p4r2 {R2.ME()}; dv_run {DVRUN}, dv {DVPY}, dials {DIALS_A}; '
               f'cells {[(x, list(ss)) for x, (_, ss) in CELLS.items()]}; parts {parts}')
    ta, tb = 'CONTROL (a): AR alone INTACT (ii)', 'CONTROL (b): AR - PUB, letter and NEAR swapped by a coin'
    ca = line(ta, G('AR', it)); cb = line(tb, G('AR', sw) - G('PUB', sw))
    IT = {x: G(x, it) for x in CELLS}; BA = {x: G(x, bare) for x in CELLS}
    def frame(cs):        # read_p4r2's lines 50-55 on the cells cs: common set, place weights, bootstrap draws (rng 59), cell means, pooled between-seed s2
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
    same_ab = all(abs(J[t][q] - X2[t][q]) < 1e-9 for t in (ta, tb) for q in ('value', 'lo', 'hi')) and all(J[t]['letters'] == X2[t]['letters'] and J[t]['places'] == X2[t]['places'] for t in (ta, tb))
    same_y = all(abs(J['yardstick'][q] - X2[YTAG][q]) < 1e-9 for q in ('value', 'lo', 'hi')) and abs(Y['s2'] - X2['s2_pooled']['value']) < 1e-9 and Y['dof'] == X2['s2_pooled']['dof']
    same = bool(same_ab and same_y); ok = bool(same and ca[1] > 0 and cb[1] <= 0 <= cb[2]); J['controls_equal_r2_1'] = dict(a_b=bool(same_ab), yardstick_and_s2=bool(same_y)); J['controls_pass'] = ok
    out.append(f'CONTROLS {"equal to READ_R2_1.json (a, b, yardstick, s2)" if same else "DIFFER FROM READ_R2_1.json: FAULT" + ("" if same_ab else " (a / b)") + ("" if same_y else " (yardstick / s2)")}; ' + ('PASS' if ok else 'FAIL OR FAULT: NO WORD ON ANY LINE'))
    Z = frame(list(CELLS)); keep, up, CM, CB, s2, dof, ps = Z['keep'], Z['up'], Z['CM'], Z['CB'], Z['s2'], Z['dof'], Z['ps']; f, one, WP = Z['f'], Z['one'], Z['WP']
    J['common'] = dict(letters=int(keep.sum()), places=int(len(up)), filed='1 642 letters / 162 places', same_as_r2_1=bool((keep == Y['keep']).all()))
    out.append(f'COMMON LETTER SET: {int(keep.sum())} letters on {len(up)} places (beside the filed 1 642 / 162{"" if (int(keep.sum()), len(up)) == (1642, 162) else "; DIFFERENT"}; {"the same set as R2-1" if J["common"]["same_as_r2_1"] else "NOT R2-1s set"})')
    n3, n2 = sum(len(ss) == 3 for _, ss in R2.CELLS.values()), sum(len(ss) == 2 for _, ss in R2.CELLS.values())
    J['s2_pooled'] = dict(value=s2, dof=dof, cells=list(CELLS), per_seed=ps)
    out.append(f'SEED NOISE: pooled between-seed variance s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over {len(CELLS)} cells, PUB included (R2-1: {n3} three-seed cells x 2 + {n2} two-seed cells x 1 = {DOF17} df; DVA1, DVA4 3 seeds each: + 4 = {DOF})')
    def word(lo, hi, kind): return (('AHEAD', 'BEHIND', 'NO DIFFERENCE SHOWN') if kind == 'd' else ('MORE HELPS', 'MORE HURTS', 'NO TREND SHOWN'))[0 if lo > 0 else 1 if hi < 0 else 2]
    def wline(tag, w, z, kind='d', worded=True, trainable=False):        # read_p4r2's wline, on this read's frame
        v, sb, vs = stat(w, Z); h = z * np.sqrt(sb ** 2 + vs); lo, hi = v - h, v + h; wd = word(lo, hi, kind) if (worded and ok) else ''
        J[tag] = dict(value=v, lo=lo, hi=hi, sd_boot=sb, seed_var=vs, z=z, weights=w, word=wd); s = f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] (sd_boot {sb:.4f}, seed part {np.sqrt(vs):.4f}, z {z})' + (f' -> {wd}' if wd else '')
        if trainable: J[tag]['trainable'] = bool(lo > -.02); s += f'; {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -.02)'
        if wd:        # SEED-SENSITIVE: leave any one seed of any cell in the statistic out
            flips = []
            for x in w:
                for j, sd_ in enumerate(CELLS[x][1]):
                    if len(CELLS[x][1]) < 2: continue
                    M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); V2 = sum(c * M2[y] for y, c in w.items()); v2 = f(V2, one); B2 = np.array([f(V2, wp) for wp in WP])
                    n2_ = {y: len(CELLS[y][1]) - (y == x) for y in w}; h2 = z * np.sqrt(B2.std(ddof=1) ** 2 + sum(c * c * s2 / n2_[y] for y, c in w.items())); w2 = word(v2 - h2, v2 + h2, kind)
                    w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
            J[tag]['seed_sensitive'] = flips; s += f'; {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}'
        out.append(s); return v, lo, hi
    CAV = "caveat ((279)): U1R0 read unusually low (below PUB on P4A in R2-1); its audit found no fault; beside only"
    out.append('PRIMARY (95 %):'); t1 = 'QD1: does diverse paint at 4x beat current paint at 4x? DVA4 - U4R0 (D4R0 - U4R0, both untuned, F_FE3 1.36), INTACT (ii)'; wline(t1, {'DVA4': 1, 'U4R0': -1}, 1.96, trainable=True)
    bv, bsb, bvs = stat({'DVA4': 1, 'U4R0': -1}, Z, CB); bh = 1.96 * np.sqrt(bsb ** 2 + bvs); tb = '  BARE-FIRING check (QD1): DVA4 - U4R0, mean score on bare NEAR sites'      # the checker 18:27: as the FU5 / BSL4 reads
    J[tb] = dict(value=bv, lo=bv - bh, hi=bv + bh, sd_boot=bsb, seed_var=bvs, z=1.96); J[t1]['bare_firing'] = bool(bv - bh > 0)
    out.append(f'{tb}: {bv:+.4f} [{bv - bh:+.4f}, {bv + bh:+.4f}] (sd_boot {bsb:.4f}, seed part {np.sqrt(bvs):.4f}, z 1.96); ' + ('BARE-FIRING (warning): DVA4 fires more on bare papyrus than U4R0 at 95 %' if bv - bh > 0 else 'not bare-firing'))
    if ok: rec = 'DIVERSE PAINTER AHEAD (P4A)' if J[t1]['word'] == 'AHEAD' else 'diverse painter not shown ahead on P4A'; J['recipe'] = rec; out.append(f'RECIPE: {rec}')
    else: J['recipe'] = None; out.append('RECIPE: no word (controls)')
    out.append('SECONDARY (97.5 %; family false-alarm chance over QD1 and QD2 about 7.4 % ((281) 1), stated, no family word):')
    wline('QD2: does more diverse paint help? slope per doubling (DVA4 - DVA1) / 2 ((D4R0 - D1R0) / 2)', {'DVA4': .5, 'DVA1': -.5}, 2.24, kind='s')
    out.append('BESIDE, no word (95 %, widened):')
    for x in DV: wline(f'  {x} ({DV[x][0]}) alone, INTACT (cell mean)', {x: 1}, 1.96, worded=False)
    wline(f'  D1 - U1R0: DVA1 - U1R0 ({CAV})', {'DVA1': 1, 'U1R0': -1}, 1.96, worded=False)
    wline('  D1 - T1R0: DVA1 - T1R0', {'DVA1': 1, 'T1R0': -1}, 1.96, worded=False); wline("  D1 - T'1R0: DVA1 - Tp1R0", {'DVA1': 1, 'Tp1R0': -1}, 1.96, worded=False)
    wline('  D4 - T4R0: DVA4 - T4R0', {'DVA4': 1, 'T4R0': -1}, 1.96, worded=False); wline('  D4 - mean(T4R0, U4R0): DVA4 - (T4R0 + U4R0) / 2', {'DVA4': 1, 'T4R0': -.5, 'U4R0': -.5}, 1.96, worded=False)
    wline('  D1 - PUB: DVA1 - PUB', {'DVA1': 1, 'PUB': -1}, 1.96, worded=False, trainable=True); wline('  D4 - PUB: DVA4 - PUB', {'DVA4': 1, 'PUB': -1}, 1.96, worded=False, trainable=True)
    wline('  D4 - A40: DVA4 - A40', {'DVA4': 1, 'A40': -1}, 1.96, worded=False); wline('  D4 - AR: DVA4 - AR', {'DVA4': 1, 'AR': -1}, 1.96, worded=False)
    wline(f'  (D4 - D1) - (U4R0 - U1R0): (DVA4 - DVA1) - (U4R0 - U1R0) ({CAV})', {'DVA4': 1, 'DVA1': -1, 'U4R0': -1, 'U1R0': 1}, 1.96, worded=False)
    for x in ('DVA1', 'DVA4', 'U4R0', 'U1R0'):
        v, sb, vs = stat({x: 1, 'PUB': -1}, Z, CB); out.append(f'  BARE-FIRING {x} - PUB: {v:+.4f} (sd_boot {sb:.4f})' + ('' if x in DV else ' (comparator, on this read\'s common set)')); J[f'bare {x}'] = dict(value=v, sd_boot=sb)
    xs = np.log2(1 + np.array([0, 10, 40, R2.N_ALL])); anc = ['PUB', 'A10', 'A40', 'AR']
    def worth(d, ys):        # read_p4r2's WORTH
        if not np.all(np.diff(ys) > 0): return float('nan')
        if d < ys[0]: return -1.0
        if d > ys[-1]: return float('inf')
        return float(2 ** np.interp(d, ys, xs) - 1)
    Vp = {x: f(CM[x], one) for x in anc + list(DV)}; Vb = {x: np.array([f(CM[x], wp) for wp in WP]) for x in anc + list(DV)}
    fmt = lambda v: '< 0' if v < 0 else '> all' if v >= 1e9 or np.isinf(v) else 'n/a' if np.isnan(v) else f'{v:.0f}'
    for x in DV:
        w0 = worth(Vp[x], [Vp[y] for y in anc]); wb = np.array([worth(Vb[x][b], [Vb[y][b] for y in anc]) for b in range(len(WP))]); lo, hi = np.nanpercentile(np.where(np.isinf(wb), 1e9, wb), [2.5, 97.5])
        out.append(f'  WORTH({x}) in letters: {fmt(w0)} [{fmt(lo)}, {fmt(hi)}] (log2(1 + n) through PUB 0 / A10 10 / A40 40 / AR {R2.N_ALL}; place bootstrap, cell means; disclosed: the AR pool also holds not-faint P4B ink, so its N_ALL = the listed faint letters is a label, the judge 00:23)')
        J[f'worth {x}'] = dict(value=w0, lo=float(lo), hi=float(hi))
    out += ["DISCLOSED ((281) 5): the dial ranges come from P4B's real letters (the training side), through lab variety; P4A's letters were measured there too ((280)), but not used; P4A's letters were seen in R2-1.",
            'DISCLOSED: U4R0 was the top of six paint-only cells, picked after the fact, with 2 seeds. If its read is high by chance, QD1 is harder to pass.',
            'DISCLOSED: U1R0 (no fault found, (279)) appears only in beside lines, with its caveat.',
            'DISCLOSED: shape, size and spot dials are on together; the noisy group is off by (281i); so a gain cannot be pinned on one dial.',
            'DISCLOSED: c_file and r10 are not in dv_run\'s record; dv_run checks the C file and the host table against mcell before training.',
            'DISCLOSED: the shared caveat: every reader learns from the same teacher.',
            'DISCLOSED: the painter is the fixed one (READY-A2, c2off by (281i) 6b1ad067)',
            'replay: not run ((285)); run-to-run GPU noise is inside the seed part of the interval',
            f'HONESTY: read once, after all six D parts; QD1 at 95 %, QD2 at 97.5 %; intervals widened for seed noise by (260) 3 with s2 on {dof} df; R2-1\'s own lines are not re-read here; no claim about 0211 itself ((281) 6).']
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n')
    json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, r2read=R2READ, dv_run=DVRUN, dv=DVPY, dials=DIALS_A, code=ME(), read_p4r2=R2.ME(), parts=parts, letters=C, cells={x: list(ss) for x, (_, ss) in CELLS.items()}, N_ALL=R2.N_ALL), open(a.out + '.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir', 'partdir_dv', 'out'))]; p.add_argument('--name', default=''); p.add_argument('--r2read', default='')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
