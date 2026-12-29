"""PARIS4 BSL4: SCORE BSL4 PARTS + THE BSL4 READ ON P4B's FAINT LETTERS (the test rulese25b9ddb0a8605d4b0fb2e7 section 1 'The read'; (287a) 762c28c7, (287b) e6ff7322, (287c) 83c03198; the painter lab).
Imports read_p4fu5.py 5564eb45 UNCHANGED (which imports read_p4h 66caebaf -> read_p4g / read_p4f / read_p4 / read_mix): its weight() pins FU5 and every filed arm; read_p4's letters_p4 / common; read_mix's score / est.
  score: one part per BSL4 weight (tag T3__BSL4__0B__sS, s511-513), pinned by its own record: arm 'BSL4', r2cell 'U4R0', cell '0B', p4cell 'P4B', seed, steps 19200, not dry, kit / items as FU5, hosts 8c659055, c_file 1461f236,
         mode FE3, F_FE3 1.36 (M0), layout 8 / 8 / 8 (32 crops), dial logu 2^-0.5 .. 2^2.5 per use, trainer train3p4bsl 5f580f3f importing train3p4fu5 9dbebef4, dial_bright a6196263, train3p4r2 6dacd7bb; weights re-hashed.
         Part fields as read_p4fu5's parts; code = this file's md5.
  read (once, when all 3 BSL4 seeds and all 3 FU5 seeds are scored):
    CONTROLS as read_p4fu5 (Read 3's own line, est(), paired by seed): (a) PUBR alone INTACT, (b) PUBR - PUB coin-swapped (rng 6464); they must equal READ3.json e33f9c40's values (|diff| < 1e-9) and pass, else FAULT, no word.
    MAIN (95 %): BSL4 - FU5 on CELL MEANS over one common letter set (finite in every loaded seed of the eleven cells), est()'s place weights, SD_boot = place bootstrap (rng 59, 4000 draws);
      widened as (260) 3: half-width z sqrt(SD_boot^2 + sum_c w_c^2 s2 / n_c), s2 pooled between-seed variance over tonight's eight filed 3-seed cells PUB, PUBR, PUBF-M0, PUBF-C, C2, CMOST, PUB40, CP40 plus FU5 and BSL4 (20 df), z 1.96.
      Words AHEAD / BEHIND / NO DIFFERENCE SHOWN; TRAINABLE if the lower end > -0.02; SEED-SENSITIVE if leaving out any one seed of BSL4 or FU5 changes the word; BARE-FIRING (a warning) if BSL4's bare mean is above FU5's at 95 % (widened).
      RECIPE: 'BROAD STRENGTH AHEAD (P4B, at 0211's recipe)' if AHEAD, else 'broad strength not shown ahead: one value at M0 stays'.
    BESIDE, no word (95 %, widened as above): BSL4 - PUB; BSL4 alone; WORTH(BSL4) in PUBR-equivalents as Read 3's R1w (PUB 0, PUBQ 1/4, PUBR 1; joint draws); the screen's S3 (P4A, level 2) copied from READ_SC.json fe293fe5 (md5-checked).
    DISCLOSED lines of (287) 1 are printed with the read.

       read_p4bsl.py read ROOTS PARTDIR1 PARTDIR2 PARTDIR3 PARTDIR4 OUT --read3 READ3.json --screen READ_SC.json + read_p4's freeze / test rules args   (1 = read1/parts, 2 = read2/parts, 3 = FU5's, 4 = BSL4's)"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4fu5 as F5; sys.argv = _argv
R, P, F, H3 = F5.R, F5.P, F5.F, F5.H3; R.md5(F5.__file__) == '5564eb45ad1334b8bf7ee2306ed5f999' or R.stop('read_p4fu5.py is not 5564eb45')
TBSL, TF5, TR2, TDB = '5f580f3fde7650cdf8aa84d7a45eb716', F5.TF5, F5.TR2, 'a61962633a9c29e2fc88ae1106a28c9c'
READ3, SCREEN = F5.READ3, 'fe293fe5d7e093f9ad9b9851fb169fcb'; S3TAG = 'S3: does a range beat one matched value? BROAD - MATCHED'
SEEDS, nm, ME = F5.SEEDS, F5.nm, (lambda: R.md5(os.path.abspath(__file__)))
EIGHT = ('PUB', 'PUBR', 'PUBFM0', 'PUBFC', 'C2', 'CMOST', 'PUB40', 'CP40'); TEN = EIGHT + ('FU5', 'BSL4'); ALL = TEN + ('PUBQ',)
NM = lambda x, s: f'T3__{x}__0B__s{s}' if x in ('FU5', 'BSL4') else nm(x, s)
def weight(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x != 'BSL4': return F5.weight(a, n)
    s in SEEDS and n == f'T3__BSL4__0B__s{s}' or R.stop(f'{n}: not a BSL4 seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); d = J['dial']
    (J['arm'], J['r2cell'], J['cell'], J['p4cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items'], J['hosts'], J['c_file'], J['mode']) == ('BSL4', 'U4R0', '0B', 'P4B', s, 19200, False, P.KIT, P.ITEMS, '8c6590558f6121b47f84a9b612273991', '1461f2367f955a92e44586c5cebb0869', 'FE3') \
        and c.get('train3p4bsl.py') == TBSL and c.get('train3p4fu5.py') == TF5 and c.get('dial_bright.py') == TDB and c.get('train3p4r2.py') == TR2 and abs(J['F_FE3'] - 1.36) < 1e-12 \
        and d['per'] == 'use' and d['modes'] == [['logu', 2 ** -0.5, 2 ** 2.5]] and d['switch'] is None and not d['identity'] and J['info']['layout'] == dict(real=8, blank=8, pairs=8, crops=32) and R.md5(f'{r}/{n}.pt') == J['weights'] \
        or R.stop(f'{n}: record, trainer, dial, F_FE3, layout, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] == 'BSL4' or R.stop('score only BSL4 here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = P.letters_p4(); print('P4B letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already')
    R.md5(a.read3) == READ3 or R.stop('READ3.json is not e33f9c40'); R.md5(a.screen) == SCREEN or R.stop('READ_SC.json is not fe293fe5'); X3 = json.load(open(a.read3))['x']; S3 = json.load(open(a.screen))['x'][S3TAG]
    S, parts, LET = {}, [], None
    for x in ALL:
        for s in SEEDS:
            n = NM(x, s); d_ = a.partdir1 if x in P.ARMS else a.partdir3 if x == 'FU5' else a.partdir4 if x == 'BSL4' else a.partdir2; f = f'{d_}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing')
            Q = np.load(f, allow_pickle=False); h = weight(a, n); code = ME() if x == 'BSL4' else F5.ME() if x == 'FU5' else F5.CODE[x]
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = P.letters_p4(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    Gx = lambda x, fn, ss=SEEDS: np.array([[fn(S[NM(x, s)][i], i) for i in range(len(L))] for s in ss]); out, J = [], {}
    def line(tag, val):        # Read 3's own line: est(), paired by seed, per-line finite letters
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 BSL4 READ ((287) 12228973 1; P4B faint letters): letters {C}; seeds {list(SEEDS)}; T {a.t_md5}, C {a.c_md5}; READ3 {READ3}; READ_SC {SCREEN}; parts {parts}')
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
    ps = {x: [f(IT[x][j, keep], one) for j in range(len(SEEDS))] for x in TEN}; dof = sum(len(v) - 1 for v in ps.values()); s2 = sum((len(v) - 1) * np.var(v, ddof=1) for v in ps.values()) / dof
    J['s2_pooled'] = dict(value=s2, dof=dof, cells=list(TEN), per_seed=ps); out.append(f'SEED NOISE: pooled between-seed variance s2 = {s2:.3e} (sd {np.sqrt(s2):.4f}) on {dof} df over the ten 3-seed cells {list(TEN)}')
    def stat(w, M):
        V = sum(c * M[x] for x, c in w.items()); v = f(V, one); B = np.array([f(V, wp) for wp in WP]); return v, B.std(ddof=1), sum(c * c * s2 / len(SEEDS) for x, c in w.items())
    word = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'
    def wline(tag, w, M=None, worded=False, z=1.96):
        M = CM if M is None else M; v, sb, vs = stat(w, M); h = z * np.sqrt(sb ** 2 + vs); lo, hi = v - h, v + h; wd = word(lo, hi) if (worded and ok) else ''
        J[tag] = dict(value=v, lo=lo, hi=hi, sd_boot=sb, seed_var=vs, z=z, weights=w, word=wd); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] (sd_boot {sb:.4f}, seed part {np.sqrt(vs):.4f}, z {z})' + (f' -> {wd}' if wd else '')); return v, lo, hi, wd
    v, lo, hi, wd = wline('MAIN (95 %): BSL4 - FU5, broad strength (log-uniform M0 x 2^[-0.5, +2.5] per use) against one value at M0, both untuned paint at level 4, INTACT (ii)', {'BSL4': 1, 'FU5': -1}, worded=True); tag = list(J)[-1]
    if ok:
        J[tag]['trainable'] = bool(lo > -.02); out.append(f'  {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -0.02)')
        flips = []
        for x in ('BSL4', 'FU5'):
            for j, sd_ in enumerate(SEEDS):
                M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); V2 = M2['BSL4'] - M2['FU5']; v2 = f(V2, one); B2 = np.array([f(V2, wp) for wp in WP])
                n2 = {y: len(SEEDS) - (y == x) for y in ('BSL4', 'FU5')}; h2 = 1.96 * np.sqrt(B2.std(ddof=1) ** 2 + sum(s2 / n2[y] for y in n2)); w2 = word(v2 - h2, v2 + h2); w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
        J[tag]['seed_sensitive'] = flips; out.append(f'  {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}')
        bv, blo, bhi, _ = wline('  BARE-FIRING check: BSL4 - FU5, mean score on bare NEAR sites', {'BSL4': 1, 'FU5': -1}, M=CB); J[tag]['bare_firing'] = bool(blo > 0)
        out.append(f'  {"BARE-FIRING (warning): BSL4 fires more on bare papyrus than FU5 at 95 %" if blo > 0 else "not bare-firing"}')
        rec = "BROAD STRENGTH AHEAD (P4B, at 0211's recipe)" if wd == 'AHEAD' else 'broad strength not shown ahead: one value at M0 stays'; J['recipe'] = rec; out.append(f'RECIPE: {rec}')
    else: J['recipe'] = None; out.append('RECIPE: no word (controls)')
    for t, w in (('BESIDE, no word: BSL4 - PUB (broad-strength paint at level 4 against public ink alone)', {'BSL4': 1, 'PUB': -1}), ('BESIDE, no word: BSL4 alone, INTACT (cell mean)', {'BSL4': 1})): wline(t, w)
    d, dq, dr = Gx('BSL4', it) - Gx('PUB', it), Gx('PUBQ', it) - Gx('PUB', it), Gx('PUBR', it) - Gx('PUB', it); kk = np.isfinite(d).all(0) & np.isfinite(dq).all(0) & np.isfinite(dr).all(0)
    vv, BB = F.joint([d[:, kk], dq[:, kk], dr[:, kk]], pl0[kk]); wv = F.worth(*vv); wb = np.array([F.worth(*b) for b in BB]); wlo, whi = np.nanpercentile(wb, [2.5, 97.5])
    J['WORTH(BSL4)'] = dict(value=wv, lo=wlo, hi=whi, points=vv.tolist()); out.append(f'BESIDE, no word: WORTH(BSL4): {wv:.3f} [{wlo:.3f}, {whi:.3f}] of PUBR\'s real letters (PUB 0, PUBQ 1/4, PUBR 1; joint draws, as Read 3\'s R1w){"; ABOVE PUBR" if wv > 1 else ""}')
    J['S3_screen_P4A'] = dict(value=S3['value'], lo=S3['lo'], hi=S3['hi'], source=f'READ_SC.json {SCREEN}'); out.append(f'BESIDE, no word: the screen\'s S3, BROAD - MATCHED on P4A at level 2 (2 seeds): {S3["value"]:+.4f} [{S3["lo"]:+.4f}, {S3["hi"]:+.4f}] (copied, md5-checked)')
    out += ['DISCLOSED ((287) 1): the test was picked after the screen; S3\'s point was +0.0266 and its interval spans zero.',
            'DISCLOSED: BROAD is also about 2x brighter on average than one value at its anchor (achieved dose 2.17x in the screen\'s audit), so the test compares recipes, not spread alone.',
            'DISCLOSED: it shares FU5 with Part B ((281) 7), so the two results are correlated. Its dose level and anchor differ from the screen\'s. It is one test, at 95 %.',
            'DISCLOSED: the BARE-FIRING check uses the INTACT pooled s2 for its seed part, as Read 3 did. Caps came from a timing ratio measured under load (1.3298; (287c)).',
            'replay: not run ((285)); run-to-run GPU noise is inside the seed part of the interval']
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, read3=READ3, screen=SCREEN, code=ME(), read_p4fu5=F5.ME(), parts=parts, letters=C), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir1', 'partdir2', 'partdir3', 'partdir4', 'out'))]
    p.add_argument('--name', default=''); [p.add_argument(f'--{x}', default='') for x in ('read3', 'screen')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
