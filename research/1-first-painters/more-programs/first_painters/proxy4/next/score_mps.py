"""the painter lab, (286) 2 (b1): the SAME scorer (read_mix.score, imported unchanged through the filed read modules) run in fp32 on the Mac GPU (device 'mps'), ONE job at a time, and its agreement test.
  score: one part per weight, as the filed scorer writes it, with device 'mps' and code = this file's md5. --half P4A: weight pins and letters from read_p4r2 4d262088 (Round 2 / mirror, P4A letters);
         --half P4B: from read_p4fu5 (tonight's arms + FU5, P4B letters). The model is stem3.full_precision() (fp32), as on the CPU. The part goes to its own folder (never beside CPU parts).
  compare: an MPS part against the filed CPU part of the same weight: every letter's (letter score, mean NEAR score, each NEAR score) must agree within 1e-4 (absolute); prints the largest difference, the letters within
         1e-4 of failing, and PASS / FAIL. (286) 2 (b1) needs PASS on >= 3 filed parts (PUB, a paint cell, AR) before any MPS part is used, and a read-code change (the checker) to accept device 'mps' with this code md5.

       score_mps.py compare MPS_PART.npz CPU_PART.npz OUT.json"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, hashlib
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); ME = md5f(os.path.abspath(__file__))
def compare(mp, cp, out):
    A, B = np.load(mp), np.load(cp); na, nb = json.loads(str(A['names'])), json.loads(str(B['names'])); na == nb and len(na) == 1 or sys.exit('REFUSED: different weights'); n = na[0]
    str(A['weight']) == str(B['weight']) and str(A['letters']) == str(B['letters']) and str(A['T']) == str(B['T']) and str(A['C']) == str(B['C']) or sys.exit('REFUSED: weight, letters or freeze differ')
    str(A['device']) == 'mps' and str(B['device']) == 'cpu' or sys.exit('REFUSED: need an mps part and a cpu part')
    SA, SB = json.loads(str(A['S']))[n], json.loads(str(B['S']))[n]; len(SA) == len(SB) or sys.exit('REFUSED: letter counts differ'); d, nn, both_none = [], 0, 0
    for a, b in zip(SA, SB):
        if a is None or b is None: (a is None and b is None) or sys.exit('REFUSED: a letter scored on one side only'); both_none += 1; continue
        len(a[2]) == len(b[2]) or sys.exit('REFUSED: NEAR counts differ'); d.append(max([abs(a[0] - b[0]), abs(a[1] - b[1])] + [abs(x - y) for x, y in zip(a[2], b[2])])); nn += 1
    d = np.array(d); worst = float(d.max()) if len(d) else 0.0; ok = bool(worst <= 1e-4)
    R = dict(name=n, letters=int(nn), unscored_both=int(both_none), worst_abs_diff=worst, p99_abs_diff=float(np.percentile(d, 99)) if len(d) else 0.0, near_fail=int((d > .5e-4).sum()), verdict='PASS' if ok else 'FAIL',
             mps_part=md5f(mp), cpu_part=md5f(cp), mps_code=str(A['code']), cpu_code=str(B['code']), code=ME, when=time.strftime('%F %T'))
    json.dump(R, open(out, 'w'), indent=1); print(f'{n}: {nn} letters, worst |diff| {worst:.3e}, p99 {R["p99_abs_diff"]:.3e}, {R["near_fail"]} letters above 0.5e-4 -> {R["verdict"]}', flush=True); print('OUT', out, md5f(out), flush=True)
def score(a):
    _a = sys.argv; sys.argv = [sys.argv[0]]
    if a.half == 'P4A': import read_p4r2 as M; md5f(M.__file__) == '4d262088c11df7123dcd6796a9e78ba2' or sys.exit('REFUSED: read_p4r2'); P, R = M.P, M.R; letters = M.PM.letters_p4m
    else: import read_p4fu5 as M; md5f(M.__file__) == '5564eb45ad1334b8bf7ee2306ed5f999' or sys.exit('REFUSED: read_p4fu5'); P, R = M.P, M.R; letters = P.letters_p4
    sys.argv = _a; P.common(a); n = a.name; h = M.weight(a, n); f = f'{a.partdir}/part_{n}.npz'; os.path.exists(f) and R.stop('scored once already')
    a.go and os.path.exists(a.go) or sys.exit('REFUSED: no gpuq grant (--go)'); import torch; torch.backends.mps.is_available() or sys.exit('REFUSED: no MPS'); Pk, L, C = letters(); print(f'{a.half} letters:', C, '|', n, h, 'device mps', flush=True); a.device = 'mps'
    t0 = time.time(); S = R.score(a, Pk, L, dict(weights={n: h}))
    np.savez(f, S=json.dumps(S), names=json.dumps([n]), weight=h, T=a.t_md5, C=a.c_md5, code=ME, device='mps', threads=torch.get_num_threads(), letters=json.dumps(C), when=time.strftime('%F %T'))
    print('PART WRITTEN', f, md5f(f), f'{time.time() - t0:.0f} s scoring', flush=True)
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'compare': compare(*sys.argv[2:5])
    elif c == 'score':
        p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('--half', required=True, choices=['P4A', 'P4B']); p.add_argument('roots'); p.add_argument('partdir'); p.add_argument('--name', required=True); p.add_argument('--go', required=True)
        [p.add_argument(f'--{x}', required=True) for x in ('t', 't-md5', 'c', 'c-md5', 'test rules', 'test rules-md5', 'p4filed')]; score(p.parse_args())
    else: sys.exit('score | compare')
