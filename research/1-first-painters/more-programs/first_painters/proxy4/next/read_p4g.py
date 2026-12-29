"""PARIS4 GROUP 2: PUBF-C SCORE PARTS + READ 2 ((255g) 7303d1f9 3; (256a) b4cc577d 2: PUBF-C = form (a), 'brightness-tuned paint'; the painter lab). read_p4f.py 15382029 (and through it read_p4 f5c82d99) imported UNCHANGED.
  score: one part per PUBF-C weight (s511-513), pinned by its own record: arm PUBFC, cell 0B, seed, steps 19200, not dry, kit / items, trainer train3p4f dc2cce03, mode FE3, hosts 8c659055, c_file 1461f236,
         F_FE3 = 1.36 x C_PUBF.G8 / M0.G8 computed by train3p4f's own expression from the md5-pinned C file. Part fields as read_p4f's parts, code = this file's md5.
  read (READ 2, once, AFTER Read 1): refuses unless Read 1's output exists, carries the same replay class file md5, and was written after the PUBF-C / PUB40 specs were filed (FILED, below; (255g) 3).
    Loads PUB / PUBR / PUBQ (read1 parts, f5c82d99), PUBF-M0 + PUB40 (read2 parts, read_p4f 15382029), PUBF-C (read2 parts, this file). Every part re-pinned through its weight.
    Lines (P4B faint letters, paired, est() place bootstrap 4000 / seed 59, 95 %):
      CONTROLS (a) / (b) and the YARDSTICK restated (as Read 1; words only if the controls pass);
      PRIMARY ((255g) 3 / (256a) 2): PUBF-C - PUBF-M0 (ii) -> AHEAD / BEHIND / NO DIFFERENCE SHOWN;  in words: 'brightness-tuned paint (F_FE3 x 1.79) vs the M0 paint'.
      BESIDE, no word: PUBF-C - PUB40 (ii); WORTH(PUB40) and WORTH(PUBF-C) on PUB (0) / PUBQ (1/4) / PUBR (1), joint draws (read_p4f.worth); SEED-SENSITIVE / single seeds / BARE-FIRING for PUBF-C - PUBF-M0.
    Replay class FAULT -> PUBF-M0 and PUBF-C VOID: only the anchors and WORTH(PUB40) are printed.

       read_p4g.py read ROOTS PARTDIR1 PARTDIR2 OUT --read1 READ1.json --replay CLASS.json --replay-md5 M + read_p4's freeze / test rules args"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
import read_p4f as F; P, R = F.P, F.R; R.md5(F.__file__) == '1538202939cf876f3e93274547b5a231' or R.stop('read_p4f.py is not the checked 15382029')
CF = ('LABS/fe3host/out/C_PUBF.json', '1461f2367f955a92e44586c5cebb0869'); M0_G8 = 0.11015919997499535
R.md5(CF[0]) == CF[1] or R.stop('C_PUBF is not 1461f236'); F_C = 1.36 * json.load(open(CF[0]))['C']['G8'] / M0_G8       # = train3p4f.f_fe3('PUBFC', cfile): X15.F_FE3 * g8 / M0['G8']
PIN = ('train3p4f.py', 'dc2cce0382a953c206605679209bc3e9', dict(mode='FE3', F_FE3=F_C, hosts='8c6590558f6121b47f84a9b612273991', c_file=CF[1]))
FILED = dict(PUBFC=('2026-12-19 19:25:49',['2b17a5dbd4c85e6c2ef480568d73df54', '36bad1332f31811cdaaa7315b682540d', '628f8629a0f904cc93e9b980a6d8edd3']),
             PUB40=('2026-12-19 19:11:55',['6354f273bdd9658195099d01298f5782', '9526ef13d3d6e8220f961647e449a55d', 'bfbfd9f32905c519c66ca363a023b8fa']))      # spec md5s and when they were posted (BOARD), before Read 1
SEEDS, nm, ME = F.SEEDS, F.nm, (lambda: R.md5(os.path.abspath(__file__)))
def weight(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x != 'PUBFC': return F.weight(a, n)
    s in SEEDS and n == nm(x, s) or R.stop(f'{n}: not a PUBF-C seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); f, h, more = PIN
    (J['arm'], J['cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items']) == (x, '0B', s, 19200, False, P.KIT, P.ITEMS) and c.get(f) == h and all(J.get(k) == v for k, v in more.items()) and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, trainer, settings, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] == 'PUBFC' or R.stop('score only PUBF-C here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = P.letters_p4(); print('P4B letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); R.md5(a.replay) == a.replay_md5 or R.stop('replay class file is not the posted md5')
    os.path.exists(a.read1) or R.stop('READ 2 comes after Read 1: Read 1 output missing'); J1 = json.load(open(a.read1)); J1['replay']['md5'] == a.replay_md5 or R.stop('Read 2 must use the replay class Read 1 used')
    t1 = time.strftime('%F %T', time.localtime(os.path.getmtime(a.read1))); all(t1 > w for w, _ in FILED.values()) or R.stop('Read 1 was written before the PUBF-C / PUB40 specs were filed')
    cls = json.load(open(a.replay))['cls']; void = cls == 'FAULT'; S, parts, LET = {}, [], None
    for x in ('PUB', 'PUBR', 'PUBQ', 'PUBFM0', 'PUB40', 'PUBFC'):
        for s in SEEDS:
            n = nm(x, s); d_ = a.partdir1 if x in P.ARMS else a.partdir2; f = f'{d_}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing')
            Q = np.load(f); h = weight(a, n); code = 'f5c82d99b2879caa9fabc1cc32747735' if x in P.ARMS else ME() if x == 'PUBFC' else '1538202939cf876f3e93274547b5a231'
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = P.letters_p4(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl = np.array([e['place'] for e in L])
    coin = np.random.default_rng(6464).random(len(L)) < .5; it = lambda q, i: q[0] - q[1]; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1]); bare = lambda q, i: q[1]
    G = lambda x, fn, ss=SEEDS: np.array([[fn(S[nm(x, s)][i], i) for i in range(len(L))] for s in ss]); out, J = [], {}
    def line(tag, val, sel=None, word=False):
        k = (np.ones(len(L), bool) if sel is None else sel) & np.isfinite(val).all(0)
        if len(set(pl[k])) < 3: out.append(f'{tag}: under 3 places'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = P.ah(lo, hi) if word else ''; J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w)
        out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places' + (f' -> {w}' if w else '')); return v, lo, hi, w
    def worthline(tag, d, dq, dr):
        keep = np.isfinite(d).all(0) & np.isfinite(dq).all(0) & np.isfinite(dr).all(0); v, B = F.joint([d[:, keep], dq[:, keep], dr[:, keep]], pl[keep]); wv = F.worth(*v); wb = np.array([F.worth(*b) for b in B]); lo, hi = np.nanpercentile(wb, [2.5, 97.5])
        out.append(f'{tag}: {wv:.3f} [{lo:.3f}, {hi:.3f}] of PUBR\'s real letters (PUB 0, PUBQ 1/4, PUBR 1; joint draws){"; ABOVE PUBR" if wv > 1 else ""}'); J[tag] = dict(value=wv, lo=lo, hi=hi, points=v.tolist())
    out.append(f'PARIS4 GROUP-2 READ 2 ((255g) 3; (256a) 2): P4B letters {C}; seeds {list(SEEDS)}; T {a.t_md5}, C {a.c_md5}; replay {cls} ({a.replay_md5}); Read 1 {R.md5(a.read1)} written {t1}; parts {parts}')
    ca = line('CONTROL (a): PUBR alone INTACT (ii)', G('PUBR', it)); cb = line('CONTROL (b): PUBR - PUB, letter and NEAR swapped by a coin', G('PUBR', sw) - G('PUB', sw))
    ok = bool(ca and ca[1] > 0 and cb and cb[1] <= 0 <= cb[2]); out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); J['controls_pass'] = ok
    line('YARDSTICK (restated): PUBR - PUB (ii)', G('PUBR', it) - G('PUB', it), word=ok)
    dq, dr = G('PUBQ', it) - G('PUB', it), G('PUBR', it) - G('PUB', it); d40 = G('PUB40', it) - G('PUB', it)
    worthline('BESIDE, no word: WORTH(PUB40) ((255g) 3)', d40, dq, dr)
    if void: out.append('REPLAY FAULT: PUBF-M0 and PUBF-C are VOID; no paint lines.')
    else:
        dc = G('PUBFC', it) - G('PUBFM0', it); q = line("PRIMARY: PUBF-C - PUBF-M0 (ii), brightness-tuned paint (F_FE3 x 1.79) vs the M0 paint, P4B faint letters", dc, word=ok)
        line('BESIDE, no word: PUBF-C - PUB40 (ii)', G('PUBFC', it) - G('PUB40', it))
        qp = line('BESIDE, no word: PUBF-C - PUB (ii)', G('PUBFC', it) - G('PUB', it))      # (255g) 2 beside line, the checker 21:01 (A)
        if qp: out.append(f'  BESIDE, no word: {"TRAINABLE" if qp[1] > -.02 else "NOT SHOWN TRAINABLE"} (lower end {qp[1]:+.4f} vs -.02)'); J['pubfc_trainable'] = bool(qp[1] > -.02)
        worthline('BESIDE, no word: WORTH(PUBF-C)', G('PUBFC', it) - G('PUB', it), dq, dr)
        for j, s in enumerate(SEEDS): line(f'BESIDE, no word: SEED-SENSITIVE, leave out seed {s}: PUBF-C - PUBF-M0 (ii)', np.delete(dc, j, 0))
        for j, s in enumerate(SEEDS): line(f'BESIDE, no word: seed {s} alone, PUBF-C - PUBF-M0 (ii)', dc[j:j + 1])
        line('BESIDE, no word: BARE-FIRING, PUBF-C - PUBF-M0, mean score on bare NEAR sites', G('PUBFC', bare) - G('PUBFM0', bare))
    out.append('HONESTY: Read 2, once, after Read 1; PUBF-C / PUB40 specs filed before Read 1 (' + '; '.join(f'{k} {w}' for k, (w, _) in FILED.items()) + '); anchors are the early read\'s parts, unchanged.')
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, replay=dict(cls=cls, md5=a.replay_md5), read1=R.md5(a.read1), code=ME(), parts=parts, letters=C, F_FE3_C=F_C), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir1', 'partdir2', 'out'))]
    p.add_argument('--name', default=''); p.add_argument('--read1', default=''); p.add_argument('--replay', default=''); p.add_argument('--replay-md5', default=''); [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
