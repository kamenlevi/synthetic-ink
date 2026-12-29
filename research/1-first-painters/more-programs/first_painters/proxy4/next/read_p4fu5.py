"""PARIS4 FU5: SCORE FU5 PARTS + THE FU5 READ ON P4B's FAINT LETTERS (the test rulesb1708e section 3; the painter lab). read_p4h.py 66caebaf (Read 3's code; -> read_p4g 8723bc7b -> read_p4f 15382029 -> read_p4 f5c82d99 / read_mix)
imported UNCHANGED for P4B's letters (read_p4.letters_p4), score / common / est, and weight() / parts of every filed arm of tonight's split (PUB, PUBR, PUBQ, PUBF-M0, PUB40, PUBF-C, C2, CMOST, CP40).
  score: one part per FU5 weight (tag T3__FU5__0B__sS, s511-513), pinned by its own record: arm 'FU5', r2cell 'U4R0', cell '0B', p4cell 'P4B', seed, steps 19200, not dry, kit_P4B e908172d / ITEMS3_P4B a0627ff3,
         hosts 8c659055, c_file 1461f236, F_FE3 1.36 (M0), layout 8 / 8 / 8 (32 crops), trainer train3p4fu5 (TF5) importing train3p4r2 6dacd7bb, weights re-hashed. Part fields as read_p4h's parts, code = this file's md5.
  read (once, when all 3 FU5 seeds are scored):
    CONTROLS re-printed from the filed parts by Read 3's own line (est(), paired by seed): (a) PUBR alone INTACT, (b) PUBR - PUB coin-swapped (rng 6464); they must equal READ3.json e33f9c40's values (|diff| < 1e-9) and pass
      ((a) lower end > 0, (b) takes in 0); otherwise the read has a FAULT: it is reported and no word is given.
    MAIN (95 %): FU5 - PUB on CELL MEANS over one common letter set (finite in every loaded seed of the ten cells), est()'s place weights, SD_boot = place bootstrap (rng 59, 4000 draws);
      widened as (260) 3 / read_p4r2: half-width z sqrt(SD_boot^2 + sum_c w_c^2 s2 / n_c), s2 pooled between-seed variance over the NINE 3-seed cells PUB, PUBR, PUBF-M0, PUBF-C, C2, CMOST, PUB40, CP40, FU5 (18 df), z 1.96.
      Words AHEAD / BEHIND / NO DIFFERENCE SHOWN; TRAINABLE if the lower end > -0.02; SEED-SENSITIVE if leaving out any one seed of FU5 or PUB changes the word; BARE-FIRING (a warning) if FU5's bare mean is above PUB's at 95 % (widened).
      RECIPE: 'NO-LETTERS RECIPE CONFIRMED' if AHEAD, else 'no-letters recipe not confirmed'.
    BESIDE, no word (95 %, widened as above): FU5 - PUBF-M0; FU5 - PUBF-C; FU5 - CMOST; FU5 alone; WORTH(FU5) in PUBR-equivalents as Read 3's R1w (PUB 0, PUBQ 1/4, PUBR 1; joint draws);
      U4R0 - PUB on P4A copied from READ_R2_1.json 9d92a9b9 (md5-checked), for the two-halves line. The common letter / place counts are printed beside 1 542 / 161.
    DISCLOSED lines of (278) 4 are printed with the read.

       read_p4fu5.py read ROOTS PARTDIR1 PARTDIR2 PARTDIR3 OUT --read3 READ3.json --r2read READ_R2_1.json + read_p4's freeze / test rules args   (PARTDIR1 = read1/parts, PARTDIR2 = read2/parts, PARTDIR3 = FU5's)"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4h as H3; sys.argv = _argv
G0, F, P, R = H3.G0, H3.F, H3.P, H3.R; R.md5(H3.__file__) == '66caebaf2d7176e401cab7a755f32b67' or R.stop('read_p4h.py is not the filed 66caebaf')
TF5, TR2 = '9dbebef4c599ca06dced312d985f8861', '6dacd7bbde82519cd08b5fc5d94c5de9'      # train3p4fu5.py (the painter lab, for the checker's check) and train3p4r2.py (the checker CHECKED 01:36)
READ3, R2READ = 'e33f9c40d0ffe89d7687a981f19f3f21', '9d92a9b93816d7c4c50b8088c01756a8'; R2TAG = '  U4R0 - PUB'
SEEDS, nm, ME = H3.SEEDS, H3.nm, (lambda: R.md5(os.path.abspath(__file__)))
CODE = {'PUB': 'f5c82d99b2879caa9fabc1cc32747735', 'PUBR': 'f5c82d99b2879caa9fabc1cc32747735', 'PUBQ': 'f5c82d99b2879caa9fabc1cc32747735', 'PUBFM0': '1538202939cf876f3e93274547b5a231', 'PUB40': '1538202939cf876f3e93274547b5a231',
        'PUBFC': '8723bc7bd47e335fe33a5003f6596abd', 'C2': '66caebaf2d7176e401cab7a755f32b67', 'CMOST': '66caebaf2d7176e401cab7a755f32b67', 'CP40': '66caebaf2d7176e401cab7a755f32b67'}      # each filed part's scoring code
NINE = ('PUB', 'PUBR', 'PUBFM0', 'PUBFC', 'C2', 'CMOST', 'PUB40', 'CP40', 'FU5'); ALL = NINE + ('PUBQ',)
def weight(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x != 'FU5': return H3.weight(a, n)
    s in SEEDS and n == f'T3__FU5__0B__s{s}' or R.stop(f'{n}: not an FU5 seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n)
    (J['arm'], J['r2cell'], J['cell'], J['p4cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items'], J['hosts'], J['c_file'], J['mode']) == ('FU5', 'U4R0', '0B', 'P4B', s, 19200, False, P.KIT, P.ITEMS, '8c6590558f6121b47f84a9b612273991', '1461f2367f955a92e44586c5cebb0869', 'FE3') \
        and c.get('train3p4fu5.py') == TF5 and c.get('train3p4r2.py') == TR2 and abs(J['F_FE3'] - 1.36) < 1e-12 and J['info']['layout'] == dict(real=8, blank=8, pairs=8, crops=32) and R.md5(f'{r}/{n}.pt') == J['weights'] \
        or R.stop(f'{n}: record, trainer, F_FE3, layout, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] == 'FU5' or R.stop('score only FU5 here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = P.letters_p4(); print('P4B letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already')
    R.md5(a.read3) == READ3 or R.stop('READ3.json is not e33f9c40'); R.md5(a.r2read) == R2READ or R.stop('READ_R2_1.json is not 9d92a9b9'); X3 = json.load(open(a.read3))['x']; U4 = json.load(open(a.r2read))['x'][R2TAG]
    S, parts, LET = {}, [], None
    for x in ALL:
        for s in SEEDS:
            n = nm(x, s) if x != 'FU5' else f'T3__FU5__0B__s{s}'; d_ = a.partdir1 if x in P.ARMS else a.partdir3 if x == 'FU5' else a.partdir2; f = f'{d_}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing')
            Q = np.load(f); h = weight(a, n); code = ME() if x == 'FU5' else CODE[x]
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = P.letters_p4(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    NM = lambda x, s: f'T3__FU5__0B__s{s}' if x == 'FU5' else nm(x, s)
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    Gx = lambda x, fn, ss=SEEDS: np.array([[fn(S[NM(x, s)][i], i) for i in range(len(L))] for s in ss]); out, J = [], {}
    def line(tag, val):        # Read 3's own line: est(), paired by seed, per-line finite letters
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 FU5 READ ((278) 90b1708e 3; P4B faint letters): letters {C}; seeds {list(SEEDS)}; T {a.t_md5}, C {a.c_md5}; READ3 {READ3}; READ_R2_1 {R2READ}; parts {parts}')
    ta, tb = 'CONTROL (a): PUBR alone INTACT (ii)', 'CONTROL (b): PUBR - PUB, letter and NEAR swapped by a coin'
    ca = line(ta, Gx('PUBR', it)); cb = line(tb, Gx('PUBR', sw) - Gx('PUB', sw))
    same = all(abs(J[t][q] - X3[t][q]) < 1e-9 for t in (ta, tb) for q in ('value', 'lo', 'hi')) and all(J[t]['letters'] == X3[t]['letters'] and J[t]['places'] == X3[t]['places'] for t in (ta, tb))
    ok = bool(same and ca[1] > 0 and cb[1] <= 0 <= cb[2]); J['controls_equal_read3'] = same; J['controls_pass'] = ok
    out.append(f'CONTROLS {"equal to READ3.json" if same else "DIFFER FROM READ3.json: FAULT"}; ' + ('PASS' if ok else 'FAIL OR FAULT: NO WORD ON ANY LINE'))
    IT = {x: Gx(x, it) for x in ALL}; BA = {x: Gx(x, bare) for x in ALL}; keep = np.all([np.isfinite(v).all(0) for v in IT.values()], 0); pl = pl0[keep]
    up, g = np.unique(pl, return_inverse=True); nl = np.bincount(g, minlength=len(up)); f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(up)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
    rng = np.random.default_rng(59); WP = [np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)) for _ in range(4000)]; one = np.ones(len(up))
    J['common'] = dict(letters=int(keep.sum()), places=int(len(up)), filed='1 542 letters / 161 places'); out.append(f'COMMON LETTER SET: {int(keep.sum())} letters on {len(up)} places (beside the filed 1 542 / 161{"" if (int(keep.sum()), len(up)) == (1542, 161) else "; DIFFERENT"})')
    CM = {x: np.mean(IT[x][:, keep], 0) for x in ALL}; CB = {x: np.mean(BA[x][:, keep], 0) for x in ALL}
    ps = {x: [f(IT[x][j, keep], one) for j in range(len(SEEDS))] for x in NINE}; dof = sum(len(v) - 1 for v in ps.values()); s2 = sum((len(v) - 1) * np.var(v, ddof=1) for v in ps.values()) / dof
    J['s2_pooled'] = dict(value=s2, dof=dof, cells=list(NINE), per_seed=ps); out.append(f'SEED NOISE: pooled between-seed variance s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over the nine 3-seed cells {list(NINE)}')
    def stat(w, M):
        V = sum(c * M[x] for x, c in w.items()); v = f(V, one); B = np.array([f(V, wp) for wp in WP]); return v, B.std(ddof=1), sum(c * c * s2 / len(SEEDS) for x, c in w.items())
    word = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
    def wline(tag, w, M=None, worded=False, z=1.96):
        M = CM if M is None else M; v, sb, vs = stat(w, M); h = z * np.sqrt(sb ** 2 + vs); lo, hi = v - h, v + h; wd = word(lo, hi) if (worded and ok) else ''
        J[tag] = dict(value=v, lo=lo, hi=hi, sd_boot=sb, seed_var=vs, z=z, weights=w, word=wd); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] (sd_boot {sb:.4f}, seed part {np.sqrt(vs):.4f}, z {z})' + (f' -> {wd}' if wd else '')); return v, lo, hi, wd
    v, lo, hi, wd = wline('MAIN (95 %): FU5 - PUB, untuned paint at level 4 against public ink alone, INTACT (ii)', {'FU5': 1, 'PUB': -1}, worded=True); tag = list(J)[-1]
    if ok:
        J[tag]['trainable'] = bool(lo > -.02); out.append(f'  {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -0.02)')
        flips = []
        for x in ('FU5', 'PUB'):
            for j, sd_ in enumerate(SEEDS):
                M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); V2 = M2['FU5'] - M2['PUB']; v2 = f(V2, one); B2 = np.array([f(V2, wp) for wp in WP])
                n2 = {y: len(SEEDS) - (y == x) for y in ('FU5', 'PUB')}; h2 = 1.96 * np.sqrt(B2.std(ddof=1) ** 2 + sum(s2 / n2[y] for y in n2)); w2 = word(v2 - h2, v2 + h2); w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
        J[tag]['seed_sensitive'] = flips; out.append(f'  {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}')
        bv, blo, bhi, _ = wline('  BARE-FIRING check: FU5 - PUB, mean score on bare NEAR sites', {'FU5': 1, 'PUB': -1}, M=CB); J[tag]['bare_firing'] = bool(blo > 0)
        out.append(f'  {"BARE-FIRING (warning): FU5 fires more on bare papyrus than PUB at 95 %" if blo > 0 else "not bare-firing"}')
        rec = 'NO-LETTERS RECIPE CONFIRMED' if wd == 'AHEAD' else 'no-letters recipe not confirmed'; J['recipe'] = rec; out.append(f'RECIPE: {rec}')
    else: J['recipe'] = None; out.append('RECIPE: no word (controls)')
    for t, w in (('BESIDE, no word: FU5 - PUBF-M0 (level 4 against level 1, both untuned, on P4B)', {'FU5': 1, 'PUBFM0': -1}), ('BESIDE, no word: FU5 - PUBF-C (untuned level 4 against tuned level 1)', {'FU5': 1, 'PUBFC': -1}),
                 ('BESIDE, no word: FU5 - CMOST (untuned level 4 against tuned paint carrying most of the batch)', {'FU5': 1, 'CMOST': -1}), ('BESIDE, no word: FU5 alone, INTACT (cell mean)', {'FU5': 1})): wline(t, w)
    d, dq, dr = Gx('FU5', it) - Gx('PUB', it), Gx('PUBQ', it) - Gx('PUB', it), Gx('PUBR', it) - Gx('PUB', it); kk = np.isfinite(d).all(0) & np.isfinite(dq).all(0) & np.isfinite(dr).all(0)
    vv, BB = F.joint([d[:, kk], dq[:, kk], dr[:, kk]], pl0[kk]); wv = F.worth(*vv); wb = np.array([F.worth(*b) for b in BB]); wlo, whi = np.nanpercentile(wb, [2.5, 97.5])
    J['WORTH(FU5)'] = dict(value=wv, lo=wlo, hi=whi, points=vv.tolist()); out.append(f'BESIDE, no word: WORTH(FU5): {wv:.3f} [{wlo:.3f}, {whi:.3f}] of PUBR\'s real letters (PUB 0, PUBQ 1/4, PUBR 1; joint draws, as Read 3\'s R1w){"; ABOVE PUBR" if wv > 1 else ""}')
    J['U4R0_PUB_P4A'] = dict(value=U4['value'], lo=U4['lo'], hi=U4['hi'], source=f'READ_R2_1.json {R2READ}'); out.append(f'BESIDE, no word: U4R0 - PUB on P4A (R2-1, 2 seeds): {U4["value"]:+.4f} [{U4["lo"]:+.4f}, {U4["hi"]:+.4f}] (copied, md5-checked)')
    out += ['DISCLOSED ((278) 4): picked after the fact: the recipe was chosen on P4A after Read R2-1, as the top point estimate of six paint-only cells; its P4A interval is beside, not a finding, and it rests on 2 seeds.',
            'DISCLOSED: P4B\'s letters were seen in Reads 1-3, but not in choosing this recipe. P4B had shown: untuned level-1 paint PUBF-M0 - PUB +0.0224 [+0.0010, +0.0425] AHEAD, seed-sensitive (Read 1); tuned paint flat past level 1 (C1 +0.038, C2 +0.043, CMOST +0.035 over PUB, Read 3, beside).',
            'DISCLOSED: U1R0 read below PUB on P4A; its audit found no fault ((279)); FU5 does not use it. One test, so no family: with no true effect, a false AHEAD has about a 2.5 % chance. Every reader learns from the same teacher.',
            'DISCLOSED: the BARE-FIRING check uses the INTACT pooled s2 for its seed part, as Read 3 did.',
            'replay: not run ((285)); run-to-run GPU noise is inside the seed part of the interval']
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, read3=READ3, r2read=R2READ, code=ME(), parts=parts, letters=C), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir1', 'partdir2', 'partdir3', 'out'))]
    p.add_argument('--name', default=''); [p.add_argument(f'--{x}', default='') for x in ('read3', 'r2read')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
