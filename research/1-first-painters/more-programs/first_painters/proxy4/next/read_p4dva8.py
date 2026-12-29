"""
Made from read_p4dva.py 5b2712e0 (Part A's reader, READ A = READ_DVA.json 5047e55b), which is IMPORTED UNCHANGED: its weight() pins DVA1 / DVA4 and R2-1's cells, its parts keep their own code md5;
this file adds ONE cell, DVA8 = D8R0 (dv_run_v8 dc16fbba + dv8 96abc216 over the U4R0 world, 53 crops 8 real / 13 blank / 16 pairs), and ONE worded line, QD3.
  score: one part per DVA8 weight (tags T3__DVA8__0B__sS, s511-513), pinned by dv_run_v8's own record exactly as read_p4dva pins DVA4 (arm, cell '0B', p4cell 'P4A', train_half 'P4B', seed, steps 19200, not dry,
         not off, kit / items / hosts = read_p4r2's KIT_M / ITEMS_M / HOSTS_M, mode FE3, F_FE3 1.36 (1e-12), dials_file b469c5ab, info base U4R0 / half P4A / side A / layout {real 8, blank 13, pairs 16, crops 53,
         extra_blank_off 19200}, code dv_run_v8.py dc16fbba, dv.py 62777a9f, dv8.py 96abc216, train3p4r2.py 6dacd7bb; weights re-hashed). Part fields as read_p4dva's; code = this file's md5.
  read (once, when the three DVA8 parts, Part A's six D parts and R2-1's 41 parts are scored):
    CONTROLS: read_p4dva's lines, unchanged: (a) AR alone INTACT, (b) AR - PUB coin-swapped, the yardstick; all equal to READ_R2_1.json 9d92a9b9 (|diff| < 1e-9) and (a) / (b) pass, else FAULT, no word;
      plus ((295) 1 'controls equal to READ3'): the same three lines equal to READ A (READ_DVA.json 5047e55b), else FAULT, no word.
    Statistics: read_p4dva's frame / stat / wline on the 20 cells (R2-1's 17 + DVA1, DVA4, DVA8): common letter set finite in every loaded seed, est()'s place weights, SD_boot (rng 59, 4000 draws),
      widened as (260) 3 with s2 pooled over the 20 cells (24 + 4 + 2 = 30 df; checked at import).
    QD3 (the only worded line, 95 %, z 1.96): DVA8 - DVA4 (D8R0 - D4R0). Words in (295) 1's order: AHEAD (lower end > 0); PLATEAU (upper end < +0.015 and lower end > -0.02); BEHIND (upper end < 0);
      NO DIFFERENCE SHOWN otherwise. SEED-SENSITIVE as read_p4dva (leave one seed of either cell out). Note: an interval inside (-0.02, 0) meets both PLATEAU and BEHIND; (295)'s order prints PLATEAU (both keep 4x).
      Plus its BARE-FIRING check (DVA8 - DVA4 on bare NEAR sites, widened, tagged if lower end > 0), as QD1's.
    BESIDE, no word (95 %, widened): DVA8 alone; D8 - U4R0; D8 - PUB (TRAINABLE); D8 - AR; QD1 and QD2 recomputed on this read's 30-df pool (beside; READ A's words stand); slope (DVA8 - DVA4) / 1 doubling vs QD2's;
      WORTH(DVA8) as read_p4dva's; BARE-FIRING DVA8 - PUB.
    

       read_p4dva8.py read ROOTS PARTDIR PARTDIR_DV OUT --r2read READ_R2_1.json --reada READ_DVA.json + read_p4r2's freeze / test rules args   (PARTDIR_DV holds the DVA1 / DVA4 / DVA8 parts)"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4dva as A; sys.argv = _argv
R2, R, P, PM = A.R2, A.R, A.P, A.PM; R.md5(A.__file__) == '5b2712e068102723bba626580caf88ec' or R.stop('read_p4dva.py is not 5b2712e0')
S3 = A.S3; R2READ, READA = A.R2READ, '5047e55b67cec7f44e8PLACE_Ge09e3f5d2b'
DV8 = {'DVA8': ('D8R0', 'U4R0', dict(real=8, blank=13, pairs=16, crops=53, extra_blank_off=19200))}
DV = dict(A.DV) | DV8; CELLS = dict(A.CELLS) | {x: ('U', S3) for x in DV8}
DOF = sum(len(ss) - 1 for _, ss in CELLS.values()); (A.DOF17, A.DOF, DOF) == (24, 28, 30) or R.stop(f's2 df {A.DOF17} / {A.DOF} / {DOF}, not 24 / 28 / 30')
DVRUN8, DV8PY = 'dc16fbba1daeb07623f7eef12589d2c7', '96abc216d3078c352c992e56c56a003f'
NM = lambda x, s: f'T3__{x}__0B__s{s}' if x in DV else R2.nm(x, s); ME = lambda: R.md5(os.path.abspath(__file__))
def weight(a, n):
    x = n.split('__')[1]
    if x not in DV8: return A.weight(a, n)
    s = int(n.split('__')[3][1:]); s in S3 and n == NM(x, s) or R.stop(f'{n}: not a {x} seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); I = J['info']
    (J['arm'], J['cell'], J['p4cell'], J['train_half'], J['seed'], J['steps'], J['dry'], J['off'], J['kit'], J['items'], J['hosts'], J['mode'], J['dials_file']) == (x, '0B', 'P4A', 'P4B', s, 19200, False, False, A.KIT_M, A.ITEMS_M, A.HOSTS_M, 'FE3', A.DIALS_A) \
        and (I['base'], I['half'], I['side'], I['layout']) == (DV8[x][1], 'P4A', 'A', DV8[x][2]) and c.get('dv_run_v8.py') == DVRUN8 and c.get('dv.py') == A.DVPY and c.get('dv8.py') == DV8PY and c.get('train3p4r2.py') == A.TR2 \
        and abs(J['F_FE3'] - R2.FV['U']) < 1e-12 and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, code, dials, F_FE3, layout, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] in DV8 or R.stop('score only DVA8 here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = PM.letters_p4m(); print('P4A letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already')
    a.r2read or R.stop('--r2read READ_R2_1.json is needed'); R.md5(a.r2read) == R2READ or R.stop('READ_R2_1.json is not 9d92a9b9'); X2 = json.load(open(a.r2read))['x']
    a.reada or R.stop('--reada READ_DVA.json is needed'); R.md5(a.reada) == READA or R.stop('READ_DVA.json is not 5047e55b'); XA = json.load(open(a.reada))['x']
    S, parts, LET = {}, [], None
    for x, (_, ss) in CELLS.items():
        for s in ss:
            n = NM(x, s); f = f'{a.partdir_dv if x in DV else a.partdir}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing'); Q = np.load(f, allow_pickle=False); h = weight(a, n)
            code = ME() if x in DV8 else A.ME() if x in A.DV else R2.ME()
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = PM.letters_p4m(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    G = lambda x, fn, ss=None: np.array([[fn(S[NM(x, s)][i], i) for i in range(len(L))] for s in (ss or CELLS[x][1])]); out, J = [], {}
    def line(tag, val):        # read_p4dva's line, unchanged
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 DIVERSE DOSE 8 READ, QD3 ((295) 57842efd 1; P4A faint letters): letters {C}; T {a.t_md5}, C {a.c_md5}; READ_R2_1 {R2READ}; READ A {READA}; read_p4dva {A.ME()}; read_p4r2 {R2.ME()}; '
               f'dv_run {A.DVRUN}, dv_run_v8 {DVRUN8}, dv {A.DVPY}, dv8 {DV8PY}, dials {A.DIALS_A}; cells {[(x, list(ss)) for x, (_, ss) in CELLS.items()]}; parts {parts}')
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
    ab2, y2 = eq(X2, A.YTAG); y2 = bool(y2 and abs(Y['s2'] - X2['s2_pooled']['value']) < 1e-9 and Y['dof'] == X2['s2_pooled']['dof']); abA, yA = eq(XA, 'yardstick')
    same = bool(ab2 and y2 and abA and yA); ok = bool(same and ca[1] > 0 and cb[1] <= 0 <= cb[2])
    J['controls_equal_r2_1'] = dict(a_b=ab2, yardstick_and_s2=y2); J['controls_equal_read_a'] = dict(a_b=abA, yardstick=yA); J['controls_pass'] = ok
    out.append(f'CONTROLS {"equal to READ_R2_1.json (a, b, yardstick, s2) and to READ A (a, b, yardstick)" if same else "DIFFER: FAULT" + ("" if ab2 else " (a / b vs R2-1)") + ("" if y2 else " (yardstick / s2 vs R2-1)") + ("" if abA else " (a / b vs READ A)") + ("" if yA else " (yardstick vs READ A)")}; '
               + ('PASS' if ok else 'FAIL OR FAULT: NO WORD ON ANY LINE'))
    Z = frame(list(CELLS)); keep, up, CM, CB, s2, dof, ps = Z['keep'], Z['up'], Z['CM'], Z['CB'], Z['s2'], Z['dof'], Z['ps']; f, one, WP = Z['f'], Z['one'], Z['WP']
    J['common'] = dict(letters=int(keep.sum()), places=int(len(up)), filed='1 642 letters / 162 places', same_as_r2_1=bool((keep == Y['keep']).all()))
    out.append(f'COMMON LETTER SET: {int(keep.sum())} letters on {len(up)} places (beside the filed 1 642 / 162{"" if (int(keep.sum()), len(up)) == (1642, 162) else "; DIFFERENT"}; {"the same set as R2-1" if J["common"]["same_as_r2_1"] else "NOT R2-1s set"})')
    J['s2_pooled'] = dict(value=s2, dof=dof, cells=list(CELLS), per_seed=ps)
    out.append(f'SEED NOISE: pooled between-seed variance s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over {len(CELLS)} cells, PUB included (R2-1 {A.DOF17} df; DVA1, DVA4 + 4 = {A.DOF}; DVA8 3 seeds + 2 = {DOF})')
    def word(lo, hi, kind):
        if kind == 'q3': return 'AHEAD' if lo > 0 else 'PLATEAU' if (hi < .015 and lo > -.02) else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
        return (('AHEAD', 'BEHIND', 'NO DIFFERENCE SHOWN') if kind == 'd' else ('MORE HELPS', 'MORE HURTS', 'NO TREND SHOWN'))[0 if lo > 0 else 1 if hi < 0 else 2]
    def wline(tag, w, z, kind='d', worded=True, trainable=False):        # read_p4dva's wline, with the QD3 word set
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
    out.append('QD3 (95 %, the only worded line; triggered by READ A\'s QD2 MORE HELPS, (295) 1):')
    t3 = 'QD3: does 8x diverse paint beat 4x? DVA8 - DVA4 (D8R0 - D4R0, both untuned, F_FE3 1.36), INTACT (ii)'; wline(t3, {'DVA8': 1, 'DVA4': -1}, 1.96, kind='q3')
    bv, bsb, bvs = stat({'DVA8': 1, 'DVA4': -1}, Z, CB); bh = 1.96 * np.sqrt(bsb ** 2 + bvs); tbf = '  BARE-FIRING check (QD3): DVA8 - DVA4, mean score on bare NEAR sites'
    J[tbf] = dict(value=bv, lo=bv - bh, hi=bv + bh, sd_boot=bsb, seed_var=bvs, z=1.96); J[t3]['bare_firing'] = bool(bv - bh > 0)
    out.append(f'{tbf}: {bv:+.4f} [{bv - bh:+.4f}, {bv + bh:+.4f}] (sd_boot {bsb:.4f}, seed part {np.sqrt(bvs):.4f}, z 1.96); ' + ('BARE-FIRING (warning): DVA8 fires more on bare papyrus than DVA4 at 95 %' if bv - bh > 0 else 'not bare-firing'))
    if ok: J['dose_0211'] = '8x (if not BEHIND on P4B later, (295) 1)' if J[t3]['word'] == 'AHEAD' else '4x stays'; out.append(f'0211 LOOP-2 DOSE ((295) 1): {J["dose_0211"]}')
    else: J['dose_0211'] = None; out.append('0211 LOOP-2 DOSE: no word (controls)')
    out.append('BESIDE, no word (95 %, widened, on this read\'s 30-df pool; READ A\'s words stand):')
    wline('  DVA8 (D8R0) alone, INTACT (cell mean)', {'DVA8': 1}, 1.96, worded=False)
    wline('  D8 - U4R0: DVA8 - U4R0', {'DVA8': 1, 'U4R0': -1}, 1.96, worded=False)
    wline('  D8 - PUB: DVA8 - PUB', {'DVA8': 1, 'PUB': -1}, 1.96, worded=False, trainable=True)
    wline('  D8 - AR: DVA8 - AR', {'DVA8': 1, 'AR': -1}, 1.96, worded=False)
    wline('  QD1 recomputed: DVA4 - U4R0', {'DVA4': 1, 'U4R0': -1}, 1.96, worded=False)
    wline('  QD2 recomputed: (DVA4 - DVA1) / 2 per doubling (97.5 %)', {'DVA4': .5, 'DVA1': -.5}, 2.24, worded=False)
    wline('  curvature: (DVA8 - DVA4) - (DVA4 - DVA1) / 2, the 4->8 doubling minus the mean 1->4 doubling', {'DVA8': 1, 'DVA4': -1.5, 'DVA1': .5}, 1.96, worded=False)
    v, sb, vs = stat({'DVA8': 1, 'PUB': -1}, Z, CB); out.append(f'  BARE-FIRING DVA8 - PUB: {v:+.4f} (sd_boot {sb:.4f})'); J['bare DVA8'] = dict(value=v, sd_boot=sb)
    xs = np.log2(1 + np.array([0, 10, 40, R2.N_ALL])); anc = ['PUB', 'A10', 'A40', 'AR']
    def worth(d, ys):        # read_p4r2's WORTH, as read_p4dva
        if not np.all(np.diff(ys) > 0): return float('nan')
        if d < ys[0]: return -1.0
        if d > ys[-1]: return float('inf')
        return float(2 ** np.interp(d, ys, xs) - 1)
    Vp = {x: f(CM[x], one) for x in anc + list(DV)}; Vb = {x: np.array([f(CM[x], wp) for wp in WP]) for x in anc + list(DV)}
    fmt = lambda v: '< 0' if v < 0 else '> all' if v >= 1e9 or np.isinf(v) else 'n/a' if np.isnan(v) else f'{v:.0f}'
    for x in ('DVA4', 'DVA8'):
        w0 = worth(Vp[x], [Vp[y] for y in anc]); wb = np.array([worth(Vb[x][b], [Vb[y][b] for y in anc]) for b in range(len(WP))]); lo, hi = np.nanpercentile(np.where(np.isinf(wb), 1e9, wb), [2.5, 97.5])
        out.append(f'  WORTH({x}) in letters: {fmt(w0)} [{fmt(lo)}, {fmt(hi)}] (as read_p4dva; this read\'s common set and bootstrap' + ('; READ A printed its own' if x == 'DVA4' else '') + ')'); J[f'worth {x}'] = dict(value=w0, lo=float(lo), hi=float(hi))
    note = ''
    if a.note294:
        note = open(a.note294).read().strip(); out.append(f'DISCLOSED ((294) 1): {note}')
    out += ['DISCLOSED ((295) 1): this read was run because READ A\'s QD2 read MORE HELPS (+0.0223 [+0.0088, +0.0358] at 97.5 %); had it not, there would be no 8x run.',
            'DISCLOSED ((296) 1): dose 8 = 8 real + 13 blank + 16 pairs (53 crops); the 5 extra blanks are PUB blank slots 8-12 of the batch 19 200 steps ahead; pairs 0-7 are DVA4\'s; it is not 8 x every part of dose 1.',
            'DISCLOSED: QD3\'s PLATEAU and BEHIND overlap when the interval lies inside (-0.02, 0); (295) 1\'s order prints PLATEAU; both keep 4x.',
            'DISCLOSED (from read_p4dva): dial ranges from P4B\'s real letters (training side) via lab variety; P4A\'s letters were seen in R2-1 and READ A; shape, size and spot dials are on together; c_file and r10 are not in dv_run\'s record; every reader learns from the same teacher; the painter is READY-A2 (c2off).',
            'replay: not run ((285)); run-to-run GPU noise is inside the seed part of the interval',
            f'HONESTY: read once, after all three DVA8 parts; QD3 at 95 % is the only worded line; intervals widened for seed noise by (260) 3 with s2 on {dof} df; READ A\'s and R2-1\'s words are not re-read; no claim about 0211 itself.']
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n')
    json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, r2read=R2READ, reada=READA, dv_run=A.DVRUN, dv_run_v8=DVRUN8, dv=A.DVPY, dv8=DV8PY, dials=A.DIALS_A, code=ME(), read_p4dva=A.ME(), read_p4r2=R2.ME(), parts=parts, letters=C,
                   cells={x: list(ss) for x, (_, ss) in CELLS.items()}, N_ALL=R2.N_ALL, note294=note), open(a.out + '.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir', 'partdir_dv', 'out'))]; p.add_argument('--name', default='')
    p.add_argument('--r2read', default=''); p.add_argument('--reada', default=''); p.add_argument('--note294', default='')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
