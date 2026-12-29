"""PARIS4 CROSS-SCROLL, GROUP-2 READ 1 (the painter lab; PF0_P4_CROSSSCROLL section 6 fda3e0c1; (255e) fb750415; (255g) 7303d1f9 section 3 staged read; (250) / (250a)). read_p4.py f5c82d99 imported UNCHANGED (md5 asserted):
its letters_p4 (LAB's P4B list), common ((105) + the T / C freezes), read_mix's score / est (cd485b4b) are used as they are.
  score: one part per new weight (PUBFM0 / PUB40 s511-513), pinned by its own record before it scores (as read_p4's weight): arm, cell 0B, seed, steps 19200, not dry, kit / items, the trainer's md5, and:
         PUBFM0 train3p4f dc2cce03, mode FE3, F_FE3 1.36, hosts 8c659055;   PUB40 train3p40 (its checked md5).   PUBF-C parts and READ 2 are a separate checked code.
  read (READ 1, once): when PUBF-M0's 3 seeds and the replay are done. Needs --replay CLASS.json + its posted md5: a FAULT voids the paint lines ((255e) 1). Loads ONLY PUB / PUBR / PUBQ (read1's parts,
         
  LINES (PAIRED BY SEED, (ii) = INTACT, est()'s place bootstrap 4000 draws rng 59; AHEAD = lower end > 0, BEHIND = upper end < 0, else NO DIFFERENCE SHOWN). Words only if read_p4's two CONTROLS pass again here.
    YARDSTICK (restated): PUBR - PUB.   PRIMARY: PUBF-M0 - PUB, with TRAINABLE = lower end > -.02.
    WORTH(PUBF-M0) ((250a) 3): the real-letter fraction x where PUB (0) / PUBQ (1/4) / PUBR (1), linear between points, meets PUBF-M0; joint draws (the same seeds and places for all arms), 2.5 / 97.5 %.
      Above PUBR: x > 1 is printed as such.
    BESIDE, NO WORD (PF0 section 6 as filed): SEED-SENSITIVE (leave one seed out), BARE-FIRING (mean score on the bare NEAR sites), single seeds, S = (PUBF-M0 - PUB) / (PUBR - PUB) with
      MDS80 = 2.80 x SE(num) / den, per segment.

       read_p4f.py read ROOTS PARTDIR1 PARTDIR2 OUT --replay CLASS.json --replay-md5 M + read_p4's freeze / test rules args"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
import read_p4 as P; R = P.R; R.md5(P.__file__) == 'f5c82d99b2879caa9fabc1cc32747735' or R.stop('read_p4.py is not the checked f5c82d99')
NEW = {'PUBFM0': ('train3p4f.py', 'dc2cce0382a953c206605679209bc3e9', dict(mode='FE3', F_FE3=1.36, hosts='8c6590558f6121b47f84a9b612273991')),
       'PUB40': ('train3p40.py', '0d0a9957039adb2df97244157b720cdf', dict(c_file='1461f2367f955a92e44586c5cebb0869', filed_255g='7303d1f9'))}
SEEDS = P.SEEDS; nm = lambda x, s: P.nm(x, s) if x in P.ARMS else f'T3__{x}__0B__s{s}'; ME = lambda: R.md5(os.path.abspath(__file__))
def weight(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x in ('MB', 'PUBR', 'PUBQ'): return P.weight(a, n)
    x in NEW and s in SEEDS and n == nm(x, s) or R.stop(f'{n}: not an arm / seed of this read'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); f, h, more = NEW[x]
    (J['arm'], J['cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items']) == (x, '0B', s, 19200, False, P.KIT, P.ITEMS) and c.get(f) == h and all(J.get(k) == v for k, v in more.items()) and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, trainer, settings, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] in NEW or R.stop('score only the new arms here (PUB / PUBR / PUBQ parts are read1\'s)'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = P.letters_p4(); print('P4B letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def joint(vals, place, nb=4000):
    """est()'s draws (rng 59: seeds resampled, then places by counts), the SAME draws for every array in vals; -> point values, draws (nb x len(vals))"""
    pl, g = np.unique(place, return_inverse=True); rng = np.random.default_rng(59); nl = np.bincount(g, minlength=len(pl))
    f = lambda V, wp: (np.sqrt(nl) * wp * (np.bincount(g, V, len(pl)) / np.maximum(nl, 1))).sum() / (np.sqrt(nl) * wp).sum()
    v = [f(np.nanmean(x, 0), np.ones(len(pl))) for x in vals]; B = []
    for _ in range(nb): si = rng.integers(0, len(vals[0]), len(vals[0])); wp = np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl)); B.append([f(np.nanmean(x[si], 0), wp) for x in vals])
    return np.array(v), np.array(B)
def worth(d, q, r):
    """real-letter fraction on PUB (0) / PUBQ (1/4) / PUBR (1), linear between the points; above PUBR extrapolated on the last segment"""
    if d <= q: return .25 * d / q if q > 0 else float('nan')
    return .25 + .75 * (d - q) / (r - q) if r != q else float('nan')
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); R.md5(a.replay) == a.replay_md5 or R.stop('replay class file is not the posted md5')
    cls = json.load(open(a.replay))['cls']; void = cls == 'FAULT'; S, parts, LET, miss = {}, [], None, []
    for x in ('PUB', 'PUBR', 'PUBQ', 'PUBFM0'):      # READ 1 ((255g) 3): no PUB40 / PUBF-C part is loaded
        for s in SEEDS:
            n = nm(x, s); d_ = a.partdir1 if x in P.ARMS else a.partdir2; f = f'{d_}/part_{n}.npz'
            os.path.exists(f) or R.stop(f'part {n} missing (a failed PUBF-M0 pod gets one more attempt before Read 1; past that, the judge rules)')
            Q = np.load(f); h = weight(a, n); code = 'f5c82d99b2879caa9fabc1cc32747735' if x in P.ARMS else ME()
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = P.letters_p4(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl = np.array([e['place'] for e in L]); seg = {q['win']: q['seg'] for q in json.load(open(f'{P.PACK}/MANIFEST_V5.json'))['windows']}
    sg = np.array([seg[e['n']] for e in L]); coin = np.random.default_rng(6464).random(len(L)) < .5; it = lambda q, i: q[0] - q[1]; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1]); bare = lambda q, i: q[1]
    have = lambda x: all(nm(x, s) in S for s in SEEDS); G = lambda x, fn, ss=SEEDS: np.array([[fn(S[nm(x, s)][i], i) for i in range(len(L))] for s in ss]); out, J = [], {}
    def line(tag, val, sel=None, word=False):
        k = (np.ones(len(L), bool) if sel is None else sel) & np.isfinite(val).all(0)
        if len(set(pl[k])) < 3: out.append(f'{tag}: under 3 places'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = P.ah(lo, hi) if word else ''; J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w)
        out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places' + (f' -> {w}' if w else '')); return v, lo, hi, w
    out.append(f'PARIS4 GROUP-2 READ 1 (PF0 section 6; (255e); (255g) 3): P4B letters {C}; seeds {list(SEEDS)}; T {a.t_md5}, C {a.c_md5}; replay {cls} ({a.replay_md5}); missing parts {miss}; parts {parts}')
    ca = line('CONTROL (a): PUBR alone INTACT (ii)', G('PUBR', it)); cb = line('CONTROL (b): PUBR - PUB, letter and NEAR swapped by a coin', G('PUBR', sw) - G('PUB', sw))
    ok = bool(ca and ca[1] > 0 and cb and cb[1] <= 0 <= cb[2]); out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); J['controls_pass'] = ok
    line('YARDSTICK (restated): PUBR - PUB (ii)', G('PUBR', it) - G('PUB', it), word=ok)
    if void: out.append('REPLAY FAULT ((255e) 1): PUBF-M0 and PUBF-C are VOID; no paint words. Anchors only below.')
    else:
        d = G('PUBFM0', it) - G('PUB', it); q = line('PRIMARY: PUBF-M0 - PUB (ii), P4B faint letters', d, word=ok)
        if q and ok: out.append(f'  WORD: {q[3]}; {"TRAINABLE" if q[1] > -.02 else "NOT SHOWN TRAINABLE"} (lower end {q[1]:+.4f} vs -.02)'); J['trainable'] = bool(q[1] > -.02)
        dq, dr = G('PUBQ', it) - G('PUB', it), G('PUBR', it) - G('PUB', it); keep = np.isfinite(d).all(0) & np.isfinite(dq).all(0) & np.isfinite(dr).all(0)
        v, B = joint([d[:, keep], dq[:, keep], dr[:, keep]], pl[keep]); wv = worth(*v); wb = np.array([worth(*b) for b in B]); lo, hi = np.nanpercentile(wb, [2.5, 97.5])
        out.append(f'WORTH(PUBF-M0) ((250a) 3): {wv:.3f} [{lo:.3f}, {hi:.3f}] of PUBR\'s real letters (PUB 0, PUBQ 1/4, PUBR 1; joint draws; PUBQ - PUB {v[1]:+.4f}, PUBR - PUB {v[2]:+.4f}){"; ABOVE PUBR" if wv > 1 else ""}'); J['worth'] = dict(value=wv, lo=lo, hi=hi, points=v.tolist())
        loo = [line(f'BESIDE, no word: SEED-SENSITIVE, leave out seed {s}: PUBF-M0 - PUB (ii)', np.delete(d, j, 0)) for j, s in enumerate(SEEDS)]
        for j, s in enumerate(SEEDS): line(f'BESIDE, no word: seed {s} alone, PUBF-M0 - PUB (ii)', d[j:j + 1])
        line('BESIDE, no word: BARE-FIRING, PUBF-M0 - PUB, mean score on bare NEAR sites', G('PUBFM0', bare) - G('PUB', bare))
        v2, B2 = joint([d[:, keep], dr[:, keep]], pl[keep]); r2 = B2[:, 0] / B2[:, 1]; se = float(np.std(B2[:, 0])); lo2, hi2 = np.percentile(r2, [2.5, 97.5])
        out.append(f'BESIDE, no word: S = (PUBF-M0 - PUB) / (PUBR - PUB) = {v2[0] / v2[1]:+.3f} [{lo2:+.3f}, {hi2:+.3f}]; MDS80 = 2.80 x {se:.4f} / {v2[1]:+.4f} = {2.8 * se / v2[1]:.2f}')
        for s_ in sorted(set(sg)): line(f'BESIDE, no word: segment {s_}, PUBF-M0 - PUB', d, sg == s_)
    out.append('READ 2 ((255g) 3: PUBF-C - PUBF-M0, PUBF-C - PUB40 beside, PUB40 as a WORTH point) is a separate checked code, after PUBF-C and PUB40 are done; their spec md5s are filed before this read.')
    out.append('HONESTY: Read 1, once; the words and controls were filed before any group-2 number; PUB / PUBR / PUBQ parts are the early read\'s, unchanged.')
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, replay=dict(cls=cls, md5=a.replay_md5), code=ME(), parts=parts, letters=C), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir1', 'partdir2', 'out'))]
    p.add_argument('--name', default=''); p.add_argument('--replay', default=''); p.add_argument('--replay-md5', default=''); [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
