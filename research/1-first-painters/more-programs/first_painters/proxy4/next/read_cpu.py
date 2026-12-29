"""THE MR2 READING ON CPU, under the test rulesa08467 (readings move to CPU; one device, one run; integrity as a stated tolerance that also audits the MPS readings).
Same letters, same maps (read_avg.py 36ad022f score3, SINGLE and AVG4), same statistics, lines, tags and words as read_mr2.py 9332cc15 (imported unchanged; its pairing patch applies).
Only two things differ from read_mr2:
  (1) Scoring is split into PARTS so it runs as several CPU processes (each 3 threads, read_avg's own setting). 'score' scores the sorted seal names i::n into one part file.
      
      All 16 weights (MB, MX, MR, M2) are scored on CPU; no MPS-saved score enters the lines ((182)(a)).
  (2) INTEGRITY ((182)(b)): for SINGLE and for AVG4, the statistics 'MB / MX / MR alone INTACT (ii)' and 'MX - MB (ii) all faint letters' (value and both interval ends) from the CPU scores
      must each lie within 1e-3 of the same statistics computed by the same code from AVGREAD's saved MPS scores b897bae2. Outside: STOP (no lines; (182)(c): MRREAD / AVGREAD are re-read on CPU).
      Printed beside, not a gate: per weight, the largest per-letter difference of the INTACT score (letter - mean NEAR) between CPU and AVGREAD.

  read_cpu score PACK SPLIT3 SHARES ROOTS MR2_SEAL PARTDIR --part I --of N --test rules F --test rules-md5 M
  read_cpu read  PACK SPLIT3 SHARES MR2_SEAL AVG_SCORES PARTDIR OUT --of N --test rules F --test rules-md5 M"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mr2 as M
R, RA = M.R, M.RA; M.R.md5(os.path.join(H, 'read_mr2.py')) == '9332cc15452f041215145b8a019d7452' or R.stop('read_mr2.py is not 9332cc15'); TOL = 1e-3
ME = lambda: R.md5(os.path.abspath(__file__)); REFS = ('MB', 'MX', 'MR')
def common(a):
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    Z = json.load(open(a.seal)); Z.get('mr_seal') == M.MRSEAL and not Z['dry'] and Z['arms'].get('M2') == 4 and len(Z['weights']) == 16 or R.stop('not the 16-weight MR2 seal of the MR reading seal')
    R.md5(a.split) == Z['split'] or R.stop('other split'); 1 <= a.of <= 8 or R.stop('1..8 parts'); return Z
def score(a):
    Z = common(a); 0 <= a.part < a.of or R.stop('part out of range'); f = f'{a.partdir}/part_{a.part}of{a.of}.npz'; os.path.exists(f) and R.stop('this part is scored once already')
    mine = sorted(Z['weights'])[a.part::a.of]; P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, '| part', a.part, 'of', a.of, ':', mine, flush=True); a.device = 'cpu'
    S = RA.score3(a, P, L, dict(Z, weights={n: Z['weights'][n] for n in mine})); import torch
    np.savez(f, S=json.dumps(S), names=json.dumps(mine), seal=R.md5(a.seal), code=ME(), device='cpu', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T')); print('PART WRITTEN', f, flush=True)
def stats(L, S1, C):
    J, _ = R.lines(L, S1, C); keys = [f'{x} alone INTACT (ii)' for x in REFS] + ['MX - MB (ii) all faint letters']
    return {k: J['lines'].get(k) for k in keys}
def read(a):
    Z = common(a); (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); R.md5(a.avg) == M.AVGSC or R.stop('not AVGREAD scores')
    S, seen, parts = {k: {} for k in RA.OFFS}, [], []
    for i in range(a.of):
        f = f'{a.partdir}/part_{i}of{a.of}.npz'; os.path.exists(f) or R.stop(f'part {i} missing'); Q = np.load(f)
        str(Q['code']) == ME() and str(Q['seal']) == R.md5(a.seal) and str(Q['device']) == 'cpu' or R.stop(f'part {i}: code, seal or device differ')
        nm_ = json.loads(str(Q['names'])); nm_ == sorted(Z['weights'])[i::a.of] or R.stop(f'part {i}: not its share'); seen += nm_; Sq = json.loads(str(Q['S'])); parts.append((f, R.md5(f)))
        for k in S: S[k] |= {n: Sq[k][n] for n in nm_}
    sorted(seen) == sorted(Z['weights']) or R.stop('parts do not cover the 16 weights exactly once')
    F = json.loads(str(np.load(a.avg)['S'])); P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); print('PARTS:', parts, flush=True)
    ref = [n for n in Z['weights'] if n.split('__')[1] in REFS]; worst, out_i = 0.0, []
    for k in ('SINGLE', 'AVG4'):
        sc, sf = stats(L, {n: S[k][n] for n in ref}, C), stats(L, {n: F[k][n] for n in ref}, C)
        for t in sc:
            c, f_ = sc[t], sf[t]; (c and f_) or R.stop(f'{k} {t}: no statistic'); d = max(abs(c[q] - f_[q]) for q in ('value', 'lo', 'hi')); worst = max(worst, d)
            out_i.append(f'INTEGRITY {k} {t}: CPU {c["value"]:+.4f} [{c["lo"]:+.4f}, {c["hi"]:+.4f}] | AVGREAD (MPS) {f_["value"]:+.4f} [{f_["lo"]:+.4f}, {f_["hi"]:+.4f}] | largest difference {d:.2g}')
        for n in ref:
            pl = [abs((p[0] - p[1]) - (q[0] - q[1])) for p, q in zip(S[k][n], F[k][n]) if p is not None and q is not None]
            out_i.append(f'  beside, no gate: {k} {n}: largest per-letter INTACT difference CPU vs AVGREAD {max(pl):.3g} ({sum(x > TOL for x in pl)} of {len(pl)} letters above {TOL:g})')
    print('\n'.join(out_i), flush=True); ok = worst <= TOL
    print(f'INTEGRITY (182)(b): LARGEST STATISTIC DIFFERENCE CPU vs AVGREAD (SINGLE and AVG4; MB / MX / MR alone INTACT (ii), MX - MB (ii); value and interval ends): {worst:.3g}; tolerance {TOL:g} -> ' + ('WITHIN' if ok else 'OUTSIDE'), flush=True)
    ok or R.stop('(182)(c): CPU statistics are outside 1e-3 of AVGREAD; MRREAD / AVGREAD are re-read on CPU before their words are quoted again')
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=R.md5(a.seal), code=ME(), device='cpu', parts=json.dumps(parts), integrity_worst=worst)
    J, out = R.lines(L, S['SINGLE'], C); dec = J['lines'].get('M2 - MX (ii) all faint letters', {}); beats = dec.get('word') == 'AHEAD'
    Jt, ot = M.tags(L, S['SINGLE']); Ja, oa = R.lines(L, S['AVG4'], C)
    out.append(f"(112) DECIDER: M2 (MR2) - MX (ii) all faint letters -> {dec.get('word') or 'no word'}: MR2 {'BEATS' if beats else 'DOES NOT BEAT'} MX" + (" (TAGGED: to the judge before (112))" if beats and (Jt['SPLIT'] or Jt['SEED_SENSITIVE']) else f"; (112)'s bar {'is run' if beats else 'is not run'} for MR2"))
    out += ['TAGS (SINGLE, 95 %):'] + ot + ['BESIDE, NO WORD: the same lines on AVG4 scores (words there are not words):'] + oa
    J |= dict(tags=Jt, avg4=Ja, seal=R.md5(a.seal), code=ME(), read_mr2=R.md5(M.__file__), read_mix=R.md5(R.__file__), read_avg=R.md5(RA.__file__), filed=a.filed_md5, device='cpu', parts=parts, integrity_worst=worst, integrity_lines=out_i, mr2_beats_mx=beats)
    print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    c = sys.argv[1]; p = argparse.ArgumentParser(); p.add_argument('cmd')
    [p.add_argument(x) for x in (('pack', 'split', 'shares', 'roots', 'seal', 'partdir') if c == 'score' else ('pack', 'split', 'shares', 'seal', 'avg', 'partdir', 'out'))]
    p.add_argument('--part', type=int, default=-1); p.add_argument('--of', type=int, required=True); p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); a = p.parse_args()
    score(a) if c == 'score' else read(a) if c == 'read' else R.stop('score | read')
