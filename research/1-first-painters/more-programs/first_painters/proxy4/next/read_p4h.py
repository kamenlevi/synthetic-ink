"""PARIS4 OVERNIGHT DOSE ARMS: SCORE PARTS + READ 3 ((256) 0749bf3e 3, (256a) b4cc577d, (256b) 84e59e68; the painter lab). read_p4g.py 8723bc7b (-> read_p4f 15382029 -> read_p4 f5c82d99) imported UNCHANGED.
  score: one part per dose-arm weight (C2 / CMOST / CP40, s511-513), pinned by its own record: arm, cell 0B, seed, steps 19200, not dry, kit / items, trainer train3p4n c1662984, mode FE3,
         F_FE3 = PUBF-C's (read_p4g.F_C), hosts 8c659055, c_file 1461f236, the arm's filed layout; weights re-hashed. Part fields as read_p4g's parts, code = this file's md5.
  read (READ 3, once, AFTER Read 2): refuses unless Read 2's output exists with the same Read-1 replay class md5, and the dose specs were posted (21:51:50) before Read 1 was written.
    --replay CLASS_258.json (Read 1's class; FAULT -> every paint line VOID) and --dose-replay C2 replay class (replay258 output; (256) 4: FAULT -> C2 / CMOST / CP40 VOID; PASS / NONDETERMINISM -> they stand).
    Lines (P4B faint letters, paired, est() place bootstrap 4000 / seed 59, 95 %):
      CONTROLS (a) / (b), YARDSTICK restated (words only if the controls pass);
      (i)   C2 - C1 (= PUBF-C)  'does more tuned fake ink help?'          -> AHEAD / BEHIND / NO DIFFERENCE SHOWN
      (ii)  CMOST - PUB         'can tuned fake ink carry most training?' -> AHEAD / BEHIND / NO DIFFERENCE SHOWN
      (iii) CP40 - PUB40        'does tuned fake ink add to the 0211 mix?'-> AHEAD / BEHIND / NO DIFFERENCE SHOWN
      BESIDE, no word: CMOST - C1; CP40 - C1; WORTH for C2 / CMOST / CP40 (PUB 0, PUBQ 1/4, PUBR 1); per question SEED-SENSITIVE (leave one seed out) and single seeds; BARE-FIRING per question;
        the DOSE CURVE: C1, C2, CMOST, each minus PUB, beside its filed paint share of ink px (CHECK_P4N_511 3af2c55f: .0842 / .1557 / .4722).
    HONESTY: three questions at 95 % each, about a 14 % family chance of one false alarm, stated; no family word.

       read_p4h.py read ROOTS PARTDIR1 PARTDIR2 OUT --read2 READ2.json --replay CLASS_258.json --replay-md5 M --dose-replay C2REPLAY.json --dose-replay-md5 M2 + read_p4's freeze / test rules args"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np
import read_p4g as G0; F, P, R = G0.F, G0.P, G0.R; R.md5(G0.__file__) == '8723bc7bd47e335fe33a5003f6596abd' or R.stop('read_p4g.py is not the checked 8723bc7b')
TN = ('train3p4n.py', 'c1662984cf56277cfd1722cee5852ca7'); LAYOUT = {'C2': (8, 6, 4), 'CMOST': (2, 4, 5), 'CP40': (8, 4, 2)}; DOSE = tuple(LAYOUT)
CHECK = ('LABS/first_painters/data/teach/paris4/g3/CHECK_P4N_511.json', '3af2c55f240efcc6be89a6ff09826b04')
FILED = ('2026-12-19 21:51:50', {'C2': ['66054da3797360981e79c2bf92f1fb82', '29929da3ea5d13125c4d056137774ff7', 'ccca90e5b5477e66ba4bcf100cbb81f7'],
         'CMOST': ['522dc07e135eb7334e95c82a7a7e6e11', '502e1b622951fbe29e13f27425a3a241', 'dca6542a5ef81d16e525396a3eff6d57'], 'CP40': ['eccaef211c4921800772a5e48e166f14', '9e105b9c89ff5e5a52b109c4d4f0c908', '2d424779e5f976de47cf37bc5b738ba3']})
SEEDS, nm, ME = F.SEEDS, F.nm, (lambda: R.md5(os.path.abspath(__file__)))
def weight(a, n):
    x, s = n.split('__')[1], int(n.split('__')[3][1:])
    if x not in DOSE: return G0.weight(a, n)
    s in SEEDS and n == nm(x, s) or R.stop(f'{n}: not a dose-arm seed'); r = R.find(a.roots, n); r is None and R.stop(f'{n} missing'); J, c = P.rec(r, n); Rl, Bl, Pl = LAYOUT[x]
    (J['arm'], J['cell'], J['seed'], J['steps'], J['dry'], J['kit'], J['items'], J['mode'], J['hosts'], J['c_file']) == (x, '0B', s, 19200, False, P.KIT, P.ITEMS, 'FE3', '8c6590558f6121b47f84a9b612273991', '1461f2367f955a92e44586c5cebb0869') \
        and c.get(TN[0]) == TN[1] and J['F_FE3'] == G0.F_C and J['info']['layout'] == dict(real=Rl, blank=Bl, pairs=Pl, crops=Rl + Bl + 2 * Pl) and R.md5(f'{r}/{n}.pt') == J['weights'] or R.stop(f'{n}: record, trainer, settings, layout, kit or weights differ')
    return J['weights']
def score(a):
    P.common(a); n = a.name; n.split('__')[1] in DOSE or R.stop('score only C2 / CMOST / CP40 here'); h = weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    Pk, L, C = P.letters_p4(); print('P4B letters:', C, '|', n, h, flush=True); a.device = 'cpu'; S = R.score(a, Pk, L, dict(weights={n: h})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, R.md5(f), flush=True)
def read(a):
    P.common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '.log')) and R.stop('read once already'); R.md5(a.replay) == a.replay_md5 or R.stop('replay class file is not the posted md5')
    R.md5(a.dose_replay) == a.dose_replay_md5 or R.stop('dose replay class file is not the posted md5'); DR = json.load(open(a.dose_replay)); DR['rule'] == '(258) 16dd191e 5' and DR['name'] == nm('C2', 511) or R.stop('not the C2 s511 replay class')
    os.path.exists(a.read2) or R.stop('READ 3 comes after Read 2'); J2 = json.load(open(a.read2)); J2['replay']['md5'] == a.replay_md5 or R.stop('Read 3 must use the replay class Reads 1-2 used')
    t1 = time.strftime('%F %T', time.localtime(os.path.getmtime(J2_read1 := a.read2.replace('READ2.json', 'READ1.json')))); R.md5(J2_read1) == J2['read1'] or R.stop('Read 1 file differs from the one Read 2 used')
    t1 > FILED[0] or R.stop('Read 1 was written before the dose specs were posted'); R.md5(CHECK[0]) == CHECK[1] or R.stop('CHECK_P4N is not 3af2c55f'); SH = json.load(open(CHECK[0]))['paint_share_of_ink_px']
    cls = json.load(open(a.replay))['cls']; void_all = cls == 'FAULT'; void_dose = void_all or DR['cls'] == 'FAULT'; S, parts, LET = {}, [], None
    for x in ('PUB', 'PUBR', 'PUBQ', 'PUBFM0', 'PUB40', 'PUBFC') + DOSE:
        for s in SEEDS:
            n = nm(x, s); d_ = a.partdir1 if x in P.ARMS else a.partdir2; f = f'{d_}/part_{n}.npz'; os.path.exists(f) or R.stop(f'part {n} missing')
            Q = np.load(f); h = weight(a, n); code = 'f5c82d99b2879caa9fabc1cc32747735' if x in P.ARMS else '8723bc7bd47e335fe33a5003f6596abd' if x == 'PUBFC' else ME() if x in DOSE else '1538202939cf876f3e93274547b5a231'
            str(Q['code']) == code and str(Q['device']) == 'cpu' and int(Q['threads']) == 3 and json.loads(str(Q['names'])) == [n] and str(Q['weight']) == h and str(Q['T']) == a.t_md5 and str(Q['C']) == a.c_md5 or R.stop(f'part {n}: code, device, threads, weight or freeze differ')
            LET = LET or str(Q['letters']); str(Q['letters']) == LET or R.stop('parts were scored on different letters'); S |= json.loads(str(Q['S'])); parts.append((os.path.basename(f), R.md5(f)))
    Pk, L, C = P.letters_p4(); json.dumps(C) == LET or R.stop('letters now differ from the scored ones'); pl = np.array([e['place'] for e in L])
    coin = np.random.default_rng(6464).random(len(L)) < .5; it = lambda q, i: q[0] - q[1]; sw = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1]); bare = lambda q, i: q[1]
    Gx = lambda x, fn, ss=SEEDS: np.array([[fn(S[nm(x, s)][i], i) for i in range(len(L))] for s in ss]); out, J = [], {}
    def line(tag, val, sel=None, word=False):
        k = (np.ones(len(L), bool) if sel is None else sel) & np.isfinite(val).all(0)
        if len(set(pl[k])) < 3: out.append(f'{tag}: under 3 places'); J[tag] = None; return None
        v, lo, hi, n = R.est(val[:, k], pl[k]); w = P.ah(lo, hi) if word else ''; J[tag] = dict(value=v, lo=lo, hi=hi, places=n, letters=int(k.sum()), word=w)
        out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}], {int(k.sum())} letters on {n} places' + (f' -> {w}' if w else '')); return v, lo, hi, w
    def worthline(tag, d, dq, dr):
        keep = np.isfinite(d).all(0) & np.isfinite(dq).all(0) & np.isfinite(dr).all(0); v, B = F.joint([d[:, keep], dq[:, keep], dr[:, keep]], pl[keep]); wv = F.worth(*v); wb = np.array([F.worth(*b) for b in B]); lo, hi = np.nanpercentile(wb, [2.5, 97.5])
        out.append(f'{tag}: {wv:.3f} [{lo:.3f}, {hi:.3f}] of PUBR\'s real letters (PUB 0, PUBQ 1/4, PUBR 1; joint draws){"; ABOVE PUBR" if wv > 1 else ""}'); J[tag] = dict(value=wv, lo=lo, hi=hi, points=v.tolist())
    out.append(f'PARIS4 OVERNIGHT READ 3 ((256) 3): P4B letters {C}; seeds {list(SEEDS)}; T {a.t_md5}, C {a.c_md5}; replay {cls} ({a.replay_md5}); C2 replay {DR["cls"]} ({a.dose_replay_md5}); Read 2 {R.md5(a.read2)}; parts {parts}')
    ca = line('CONTROL (a): PUBR alone INTACT (ii)', Gx('PUBR', it)); cb = line('CONTROL (b): PUBR - PUB, letter and NEAR swapped by a coin', Gx('PUBR', sw) - Gx('PUB', sw))
    ok = bool(ca and ca[1] > 0 and cb and cb[1] <= 0 <= cb[2]); out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); J['controls_pass'] = ok
    line('YARDSTICK (restated): PUBR - PUB (ii)', Gx('PUBR', it) - Gx('PUB', it), word=ok); dq, dr = Gx('PUBQ', it) - Gx('PUB', it), Gx('PUBR', it) - Gx('PUB', it)
    if void_dose: out.append(f'VOID: {"Read 1 replay class FAULT" if void_all else "C2 replay class FAULT"}: C2 / CMOST / CP40 lines are not read.')
    else:
        QS = (('(i)', 'C2', 'PUBFC', 'does more tuned fake ink help? C2 (2 x paint) - C1 (PUBF-C)'), ('(ii)', 'CMOST', 'PUB', 'can tuned fake ink carry most of the training? CMOST - PUB'), ('(iii)', 'CP40', 'PUB40', 'does tuned fake ink add to the 0211 mix? CP40 (C+40) - PUB40'))
        for q, x, y, words in QS:
            d = Gx(x, it) - Gx(y, it); line(f'QUESTION {q} (95 %): {words} (ii)', d, word=ok)
            for j, s in enumerate(SEEDS): line(f'  BESIDE, no word: SEED-SENSITIVE {q}, leave out seed {s}', np.delete(d, j, 0))
            for j, s in enumerate(SEEDS): line(f'  BESIDE, no word: {q} seed {s} alone', d[j:j + 1])
            line(f'  BESIDE, no word: BARE-FIRING {q}, {x} - {y}, mean score on bare NEAR sites', Gx(x, bare) - Gx(y, bare))
        line('BESIDE, no word: CMOST - C1 (ii)', Gx('CMOST', it) - Gx('PUBFC', it)); line('BESIDE, no word: CP40 - C1 (ii), do 40 real letters add to tuned fake ink?', Gx('CP40', it) - Gx('PUBFC', it))
        for x in DOSE: worthline(f'BESIDE, no word: WORTH({x})', Gx(x, it) - Gx('PUB', it), dq, dr)
        for x, k in (('PUBFC', 'C1'), ('C2', 'C2'), ('CMOST', 'CMOST')): line(f'BESIDE, no word: DOSE CURVE, {k} - PUB at paint share {SH[k]["share"]:.4f} of ink px', Gx(x, it) - Gx('PUB', it))
    out.append('HONESTY: Read 3, once, after Read 2; three questions at 95 % each carry about a 14 % family chance of one false alarm; each is its own question, no family word. Dose specs posted ' + FILED[0] + ', before Read 1.')
    print('\n'.join(out)); open(a.out + '.log', 'w').write('\n'.join(out) + '\n'); json.dump(dict(x=J, T=a.t_md5, C=a.c_md5, replay=dict(cls=cls, md5=a.replay_md5), dose_replay=dict(cls=DR['cls'], md5=a.dose_replay_md5), read2=R.md5(a.read2), code=ME(), parts=parts, letters=C), open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in (('roots', 'partdir') if c == 'score' else ('roots', 'partdir1', 'partdir2', 'out'))]
    p.add_argument('--name', default=''); [p.add_argument(f'--{x}', default='') for x in ('read2', 'replay', 'replay-md5', 'dose-replay', 'dose-replay-md5')]; [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
