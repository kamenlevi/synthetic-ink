"""
Made from read_p4bsl.py 1a2b1858 by swaps: BSL4 -> DVB4 (D4R0', the diverse painter at level 4 on tonight's split, trained on the P4A side, ranges from P4A's numbers), comparator FU5.
Imports read_p4fu5.py 5564eb45 UNCHANGED (FU5 / filed-arm weight(), letters_p4, common, score, est, joint / worth).
  score: one part per DVB4 weight (tag T3__DVB4__0B__sS, s511-513), pinned by dv_run's own record: arm 'DVB4', cell '0B', p4cell 'P4B', seed, steps 19200, not dry, not off, mode FE3, kit / items as FU5, hosts 8c659055,
         F_FE3 1.36 (M0), dials_file = READY-B2's dial file md5, code dv_run.py / dv.py = READY-B2's adopted md5s + train3p4r2 6dacd7bb; weights re-hashed. The three READY-B2 md5s are filled at adoption (refuses while they are placeholders).
  read (once, when all 3 DVB4 seeds and all 3 FU5 seeds are scored):
    CONTROLS as read_p4fu5 (equal to READ3.json e33f9c40 and pass, else FAULT, no word).
    QB (95 %): DVB4 - FU5 on CELL MEANS over one common letter set (eleven cells), est()'s place weights, place bootstrap (rng 59, 4000 draws); widened as (260) 3 with s2 over tonight's nine 3-seed cells (FU5 included)
      plus D4R0' (20 df), z 1.96. Words AHEAD / BEHIND / NO DIFFERENCE SHOWN; TRAINABLE; SEED-SENSITIVE (leave one seed of DVB4 or FU5 out); BARE-FIRING.
      RECIPE: 'DIVERSE PAINTER AHEAD (P4B)' if AHEAD, else 'diverse painter not shown ahead on P4B'. DIVERSE PAINTER CONFIRMED ON BOTH HALVES needs QD1 (Part A) AHEAD too; that line is the judge's, not this code's.
    BESIDE, no word: DVB4 - PUB; DVB4 alone; WORTH(DVB4).

       read_p4dvb.py read ROOTS PARTDIR1 PARTDIR2 PARTDIR3 PARTDIR4 OUT --read3 READ3.json + read_p4's freeze / test rules args   (1 = read1/parts, 2 = read2/parts, 3 = FU5's, 4 = DVB4's)"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
_argv = sys.argv; sys.argv = [sys.argv[0]]; import read_p4fu5 as F5; sys.argv = _argv
R, P, F, H3 = F5.R, F5.P, F5.F, F5.H3; R.md5(F5.__file__) == '5564eb45ad1334b8bf7ee2306ed5f999' or R.stop('read_p4fu5.py is not 5564eb45')
TF5, TR2 = F5.TF5, F5.TR2; READ3 = F5.READ3
DVRUN, DVPY, DIALS_B = 'd9aa820a7d484046a2f55a9f669d24b7', '62777a9fae4e494b0488f9934cafae56', '0f1fcec316c68ca871155a6fbaf182a6'      # READY-B2's adopted md5s (the checker 18:18: the c2off dial file, not DIALS_A2.json)
len(DVRUN) == len(DVPY) == len(DIALS_B) == 32 or R.stop('READY-B2 md5s not filled in yet')
SEEDS, nm, ME = F5.SEEDS, F5.nm, (lambda: R.md5(os.path.abspath(__file__)))
EIGHT = ('PUB', 'PUBR', 'PUBFM0', 'PUBFC', 'C2', 'CMOST', 'PUB40', 'CP40'); TEN = EIGHT + ('FU5', 'DVB4'); ALL = TEN + ('PUBQ',)
NM = lambda x, s: f'T3__{x}__0B__s{s}' if x in ('FU5', 'DVB4') else nm(x, s)
def weight(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x != 'DVB4': return F5.weight(a, n)
    s in SEEDS and n == f'T3__DVB4__0B__s{s}' or R.stop(f'{n}: not a DVB4 seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n)
    (J['arm'], J['cell'], J['p4cell'], J['seed'], J['steps'], J['dry'], J['off'], J['kit'], J['items'], J['hosts'], J['mode'], J['dials_file']) == ('DVB4', '0B', 'P4B', s, 19200, False, False, P.KIT, P.ITEMS, '8c6590558f6121b47f84a9b612273991', 'FE3', DIALS_B) \
        and c.get('dv_run.py') == DVRUN and c.get('dv.py') == DVPY and c.get('train3p4r2.py') == TR2 and abs(J['F_FE3'] - 1.36) < 1e-12 and R.md5(f'{r}/{n}.pt') == J['weights'] \
        or R.stop(f'{n}: record, code, dials, F_FE3, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] == 'DVB4' or R.stop('score only DVB4 here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = P.letters_p4(); print('P4B letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already')
    R.md5(a.read3) == READ3 or R.stop('READ3.json is not e33f9c40'); X3 = json.load(open(a.read3))['x']
    S, parts, LET = {}, [], None
    for x in ALL:
        for s in SEEDS:
            n = NM(x, s); d_ = a.partdir1 if x in P.ARMS else a.partdir3 if x == 'FU5' else a.partdir4 if x == 'DVB4' else a.partdir2; f = f'{d_}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing')
            Q = np.load(f, allow_pickle=False); h = weight(a, n); code = ME() if x == 'DVB4' else F5.ME() if x == 'FU5' else F5.CODE[x]
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = P.letters_p4(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl0 = np.array([e['place'] for e in L])
    it = lambda q, i: q[0] - q[1]; bare = lambda q, i: q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    Gx = lambda x, fn, ss=SEEDS: np.array([[fn(S[NM(x, s)][i], i) for i in range(len(L))] for s in ss]); out, J = [], {}
    def line(tag, val):        # Read 3's own line: est(), paired by seed, per-line finite letters
        k = np.isfinite(val).all(0); v, lo, hi, n = R.est(val[:, k], pl0[k]); J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum())); out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places'); return v, lo, hi
    out.append(f'PARIS4 DIVERSE PART B READ, QB ((281) dd36a1fe 7; P4B faint letters): letters {C}; seeds {list(SEEDS)}; T {a.t_md5}, C {a.c_md5}; READ3 {READ3}; dv_run {DVRUN}, dv {DVPY}, dials {DIALS_B}; parts {parts}')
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
    v, lo, hi, wd = wline("QB (95 %): DVB4 - FU5, the diverse painter (D4R0') against current paint, both untuned at level 4, INTACT (ii)", {'DVB4': 1, 'FU5': -1}, worded=True); tag = list(J)[-1]
    if ok:
        J[tag]['trainable'] = bool(lo > -.02); out.append(f'  {"TRAINABLE" if lo > -.02 else "NOT SHOWN TRAINABLE"} (lower end {lo:+.4f} vs -0.02)')
        flips = []
        for x in ('DVB4', 'FU5'):
            for j, sd_ in enumerate(SEEDS):
                M2 = dict(CM); M2[x] = np.mean(np.delete(IT[x][:, keep], j, 0), 0); V2 = M2['DVB4'] - M2['FU5']; v2 = f(V2, one); B2 = np.array([f(V2, wp) for wp in WP])
                n2 = {y: len(SEEDS) - (y == x) for y in ('DVB4', 'FU5')}; h2 = 1.96 * np.sqrt(B2.std(ddof=1) ** 2 + sum(s2 / n2[y] for y in n2)); w2 = word(v2 - h2, v2 + h2); w2 != wd and flips.append(f'{x} s{sd_} -> {w2}')
        J[tag]['seed_sensitive'] = flips; out.append(f'  {"SEED-SENSITIVE (" + "; ".join(flips) + ")" if flips else "not seed-sensitive"}')
        bv, blo, bhi, _ = wline('  BARE-FIRING check: DVB4 - FU5, mean score on bare NEAR sites', {'DVB4': 1, 'FU5': -1}, M=CB); J[tag]['bare_firing'] = bool(blo > 0)
        out.append(f'  {"BARE-FIRING (warning): DVB4 fires more on bare papyrus than FU5 at 95 %" if blo > 0 else "not bare-firing"}')
        rec = 'DIVERSE PAINTER AHEAD (P4B)' if wd == 'AHEAD' else 'diverse painter not shown ahead on P4B'; J['recipe'] = rec; out.append(f'RECIPE: {rec}')
    else: J['recipe'] = None; out.append('RECIPE: no word (controls)')
    for t, w in (('BESIDE, no word: DVB4 - PUB (diverse paint at level 4 against public ink alone)', {'DVB4': 1, 'PUB': -1}), ('BESIDE, no word: DVB4 alone, INTACT (cell mean)', {'DVB4': 1})): wline(t, w)
    d, dq, dr = Gx('DVB4', it) - Gx('PUB', it), Gx('PUBQ', it) - Gx('PUB', it), Gx('PUBR', it) - Gx('PUB', it); kk = np.isfinite(d).all(0) & np.isfinite(dq).all(0) & np.isfinite(dr).all(0)
    vv, BB = F.joint([d[:, kk], dq[:, kk], dr[:, kk]], pl0[kk]); wv = F.worth(*vv); wb = np.array([F.worth(*b) for b in BB]); wlo, whi = np.nanpercentile(wb, [2.5, 97.5])
    J['WORTH(DVB4)'] = dict(value=wv, lo=wlo, hi=whi, points=vv.tolist()); out.append(f'BESIDE, no word: WORTH(DVB4): {wv:.3f} [{wlo:.3f}, {whi:.3f}] of PUBR\'s real letters (PUB 0, PUBQ 1/4, PUBR 1; joint draws, as Read 3\'s R1w){"; ABOVE PUBR" if wv > 1 else ""}')
    out += ["DISCLOSED ((281) 5 / 7): D4R0' ranges come from P4A's real letters (its training side), through lab variety; P4B's letters were measured there too (not used for ranges) and seen in Reads 1-3.",
            'DISCLOSED: shape, size and spot dials are on together; the noisy group is off by (281i); so a gain cannot be pinned on one dial. The painter is the fixed one (READY-B2, c2off); its graded rows and RED rows are in READY-B2.',
            'DISCLOSED: c_file and r10 are not in dv_run\'s record; dv_run checks the C file and the host table against mcell before training.',
            'DISCLOSED: QB shares FU5 with BSL4 ((287) 1), so the two results are correlated. One test, at 95 %. Every reader learns from the same teacher.',
            'DISCLOSED: the BARE-FIRING check uses the INTACT pooled s2 for its seed part, as Read 3 did.',
            'replay: not run ((285)); run-to-run GPU noise is inside the seed part of the interval']
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, read3=READ3, dv_run=DVRUN, dv=DVPY, dials=DIALS_B, code=ME(), read_p4fu5=F5.ME(), parts=parts, letters=C), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir1', 'partdir2', 'partdir3', 'partdir4', 'out'))]
    p.add_argument('--name', default=''); [p.add_argument(f'--{x}', default='') for x in ('read3',)]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
