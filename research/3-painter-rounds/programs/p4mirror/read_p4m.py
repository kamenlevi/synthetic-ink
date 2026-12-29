"""lab p4mirror read_p4m.py: THE MIRROR READ CODE ((257) 3: Round 2 scored on P4A's faint letters). BUILT AND CHECKED ONLY; never run on weights before Round 2's frame is filed. Round 2's frame says which lines it reads and with what words.
the painter lab read_p4.py f5c82d99 and read_p4f.py 15382029 are imported UNCHANGED (md5 asserted): read_mix's score / est (cd485b4b), read_p4.common ((105): refused without (114)'s R114 file 3b23fa1a + --p4filed (255) 04ecce9e;
and the T / C freeze arguments --t / --t-md5 / --c / --c-md5, kept as PARAMETERS: whether the mirror read pins C_PUBF_M and whether T stays UNRESOLVED is the painter lab's question for the judge), read_p4f.joint / worth.
  letters_p4m = read_p4.letters_p4's lines with CELL 'P4A' and LAB's PLACES_P4_letters 69ce2343 'P4A' list (1,642 letters / 162 places); refused unless every listed letter is found exactly once, in the same order.
  weight_m: PUB = MB-0B s511-513 by MR2_SEAL (read_p4.weight, unchanged); a mirror arm (tag T3__<ARM>M__0B__sS) is pinned by its own record before it scores: arm, cell '0B', p4cell 'P4A', seed, steps 19200, not dry,
    kit_P4A 122a3561 / ITEMS3_P4A dPLACE_G8dc3, the trainer's md5 (TRAINERS below; filled in when the checker has checked them), and the arm's settings (hosts HOSTS_P4M, c_file C_PUBF_M, F_FE3 1.36 for M0).
  score: one part per weight, as read_p4 / read_p4f / read_p4g's score (part fields identical; code = this file's md5).
  read: loads the parts of the arms the frame names (--arms), re-pins every part through weight_m, and prints est() lines for the frame's pairs (--pairs A-B,...), (ii) = INTACT, paired by seed,
    with read_p4's two CONTROLS on PUBRM (a: PUBRM alone lower end > 0; b: PUBRM - PUB with the coin swap rng 6464 takes in 0); words AHEAD / BEHIND / NO DIFFERENCE SHOWN only on the frame's --word pairs and only if both controls pass.
  selftest: builds the P4A letter list only (no weight, no score) and prints its counts.

       read_p4m.py read ROOTS PARTDIR OUT --arms PUB,PUBRM,... --pairs A-B,... [--word A-B,...] [--seeds 511,512,513] + the freeze / test rules args
       read_p4m.py selftest"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); FN = HERE if os.path.exists(f'{HERE}/read_p4.py') else 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, FN]
import numpy as np
import read_p4 as P; R = P.R; R.md5(P.__file__) == 'f5c82d99b2879caa9fabc1cc32747735' or R.stop('read_p4.py is not the checked f5c82d99')
import read_p4f as F; R.md5(F.__file__) == '1538202939cf876f3e93274547b5a231' or R.stop('read_p4f.py is not the checked 15382029')
PACK, LB = P.PACK, P.LB; KIT_M, ITEMS_M, HOSTS_M = '122a3561171468dec1fb0619f2159a2b', 'dPLACE_G8dc34d92a42c978951ea58aaff93', '44d5a369fed4ccd6b6ce1483e554a3f4'
C_M = '961b7e800153699b4f2927e23072c677'      # C_PUBF_M.json md5, frozen (posted BOARD 22:2x)
TRAINERS = {'train3p4m.py': 'd66747090bec03299f6aa3d5004f67cf', 'train3p40m.py': '7d32ac3c7ec2731afbe7ec39e5e93bb3', 'train3p4fm.py': '90eac3cc63b530ce6b7e972fc022aced'}      # the mirror trainers the checker checked (BOARD 00:18, KIT CHECK COMPLETE)
NEWM = {'PUBRM': ('PUBR', 'train3p4m.py', {}), 'PUBQM': ('PUBQ', 'train3p4m.py', {}), 'PUB40M': ('PUB40', 'train3p40m.py', dict(c_file=C_M)),
        'PUBFM0M': ('PUBFM0', 'train3p4fm.py', dict(mode='FE3', F_FE3=1.36, hosts=HOSTS_M)), 'PUBFCM': ('PUBFC', 'train3p4fm.py', dict(mode='FE3', hosts=HOSTS_M, c_file=C_M))}
SEEDS = P.SEEDS; nm = lambda x, s: P.nm(x, s) if x == 'PUB' else f'T3__{x}__0B__s{s}'; ME = lambda: R.md5(os.path.abspath(__file__))
def letters_p4m():
    """read_p4.letters_p4's lines on cell P4A, kept exactly where LAB's PLACES_P4_letters P4A lists them; -> P, L, counts"""
    P.pins(); R.CELL = 'P4A'; Pk, L, C = R.letters(PACK, f'{LB}/SPLIT_P4.json', f'{LB}/SHARES_P4.json', False)
    LT = json.loads(str(np.load(f'{LB}/PLACES_P4_letters.npz', allow_pickle=False)['letters']))['P4A']; key = lambda n, own, k, sh: (n, int(own[0]), int(own[1]), k, tuple(int(v) for v in sh))
    want = [key(e['n'], e['own'], e['k'], e['kshape']) for e in LT]; len(set(want)) == len(want) or R.stop('LAB list has a repeated letter')
    got = {key(e['n'], e['own'], np.packbits(e['k']).tobytes().hex(), e['k'].shape): i for i, e in enumerate(L)}; miss = [w for w in want if w not in got]; miss and R.stop(f'{len(miss)} listed letters not rebuilt')
    K = [L[got[w]] for w in want]; [got[w] for w in want] == sorted(got[w] for w in want) or R.stop('order differs from LAB list'); pd = sum(e['place'] != q['place'] for e, q in zip(K, LT))
    C = dict(C, lab_listed=len(LT), kept=len(K), dropped_by_lab=len(L) - len(K), place_differs_from_list=pd, places=len({e['place'] for e in K})); return Pk, K, C
def weight_m(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x == 'MB': return P.weight(a, n)      # PUB: MR2_SEAL's md5, unchanged
    x in NEWM and s in SEEDS and n == nm(x, s) or R.stop(f'{n}: not a mirror arm / seed'); arm, tr, more = NEWM[x]; TRAINERS[tr] is not None and all(v is not None for v in more.values()) or R.stop(f'{n}: trainer or C pin not filled in yet')
    r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n)
    (J['arm'], J['cell'], J.get('p4cell'), J['seed'], J['steps'], J['dry'], J['kit'], J['items']) == (arm, '0B', 'P4A', s, 19200, False, KIT_M, ITEMS_M) and c.get(tr) == TRAINERS[tr] and all(J.get(k) == v for k, v in more.items()) and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, trainer, settings, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; h = weight_m(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = letters_p4m(); print('P4A letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
ah = P.ah
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); arms = a.arms.split(','); seeds = tuple(int(v) for v in a.seeds.split(','))
    pairs = [q.split('-') for q in a.pairs.split(',') if q]; words = {q for q in a.word.split(',') if q}; 'PUB' in arms and 'PUBRM' in arms or R.stop('the controls need PUB and PUBRM'); S, parts, LET = {}, [], None
    for x in arms:
        for s in seeds:
            n = nm(x, s); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing'); Q = np.load(f); h = weight_m(a, n)
            str(Q['code']) == ME() and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = letters_p4m(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl = np.array([e['place'] for e in L])
    coin = np.random.default_rng(6464).random(len(L)) < .5; it = lambda q, i: q[0] - q[1]; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    G = lambda x, fn: np.array([[fn(S[nm(x, s)][i], i) for i in range(len(L))] for s in seeds]); out, J = [], {}
    def line(tag, val, word=False):
        k = np.isfinite(val).all(0)
        if len(set(pl[k])) < 3: out.append(f'{tag}: under 3 places'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = ah(lo, hi) if word else ''; J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w)
        out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places' + (f' -> {w}' if w else '')); return v, lo, hi, w
    out.append(f'PARIS4 MIRROR READ (P4A faint letters; (257) 3): letters {C}; seeds {list(seeds)}; T {a.t_md5}, C {a.c_md5}; parts {parts}')
    ca = line('CONTROL (a): PUBRM alone INTACT (ii)', G('PUBRM', it)); cb = line('CONTROL (b): PUBRM - PUB, letter and NEAR swapped by a coin', G('PUBRM', sw) - G('PUB', sw))
    ok = bool(ca and ca[1] > 0 and cb and cb[1] <= 0 <= cb[2]); out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); J['controls_pass'] = ok
    for x, y in pairs: line(f'{x} - {y} (ii)', G(x, it) - G(y, it), word=ok and f'{x}-{y}' in words)
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, code=ME(), parts=parts, letters=C, arms=arms, pairs=a.pairs, word=a.word, seeds=list(seeds)), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'selftest': Pk, L, C = letters_p4m(); print(json.dumps(dict(C, code=ME(), letters_built=len(L))), flush=True); sys.exit(0)
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir', 'out'))]; p.add_argument('--name', default='')
    p.add_argument('--arms', default=''); p.add_argument('--pairs', default=''); p.add_argument('--word', default=''); p.add_argument('--seeds', default='511,512,513')
    [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read | selftest')
