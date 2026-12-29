"""lab p4tune: the test rules ee5a3f78 section 2's CONTROL. audit_p4t.py c64e7381 (imported UNCHANGED, md5-pinned; its draw / summary / gate) on route B's XQ3 paint on cell 0B's OWN hosts, where M0's targets came from.
The batch object is train3arms15 ebc6a6be's own pool('XQ3', ...) (MixB(RQ real pool, swapped(L.pool0('S', ...), ink), ts); MODE FE3; F_FE3 = the module's filed 1.36), on T3.world(a, px, a2, '0B', s, sp, True)
exactly as train3arms15's __main__ builds it: no Paris4 kit, no host remap, no strict. Painted slots 12-15, 2 pairs a batch. Seed 511, K 200 -> 800 painted letters (>= 500, (265) 2).
DECISION, (265) 2, fixed before the number: A if the achieved G8 is within +-10 % of M0's 0.110; otherwise B. G6 / G5 / G9 / quartiles / paint share reported (no word).
BESIDE ((the lead / the painter lab), no word): the per-host IQR normaliser ink.iqr, as quartiles over (i) route B's hosts used by ink_0B items (ink.w, before any remap), (ii) HOSTS_P4v3 8c659055's hosts, (iii) HOSTS_P4M 44d5a369's hosts;
  each over distinct hosts and over items (one value per item's host).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); NX = 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, NX]
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{HERE}/audit_p4t.py': 'c64e7381051fd8bc0768ec492a720f51', f'{NX}/train3arms15.py': 'ebc6a6be7d5ffe8c0af8f39e4d5925c3'}
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
HP = {'P4v3': ('LABS/first_painters/data/teach/paris4/g2/HOSTS_P4v3.npz', '8c6590558f6121b47f84a9b612273991'), 'P4M': ('LABS/p4mirror/big/HOSTS_P4M.npz', '44d5a369fed4ccd6b6ce1483e554a3f4')}
import numpy as np
import audit_p4t as AU
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3arms15 as X15; sys.argv = _argv
T3, A, M = X15.T3, X15.A, X15.M
def qs(v): v = np.asarray(v, float); return dict(n=int(len(v)), q25=float(np.percentile(v, 25)), median=float(np.median(v)), q75=float(np.percentile(v, 75)), mean=float(v.mean()))
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('--k', type=int, default=200); p.add_argument('--seed', type=int, default=511); p.add_argument('--smoke', action='store_true'); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); a.smoke or a.k * 4 >= 500 or sys.exit('REFUSED: (265) needs >= 500 painted letters')
    for k_, (f, m) in HP.items(): os.path.exists(f) and md5f(f) == m or sys.exit(f'REFUSED: host table {k_} is not {m}')
    c, s = '0B', a.seed; s in X15.X.SEEDS[c] or sys.exit('REFUSED: seed'); t0 = time.time()
    cg5, px, a2, run = A.frozen(); X15.stem3.add(px, a2); sp = json.load(open(a.split))
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); iqr_rb = {h: float(ink.iqr[h]) for h in set(ink.w)}; items_rb = [float(ink.iqr[h]) for h in ink.w]
    z = X15.pool('XQ3', a2, px, D, TU, W, c, s, src, ink); X15.MODE == 'FE3' and X15.F_FE3 == 1.36 or sys.exit('REFUSED: not FE3 at 1.36')
    print('built XQ3', c, s, 'F_FE3', X15.F_FE3, round(time.time() - t0), 's', flush=True)
    if a.smoke: rows, _ = AU.draw(z, X15, 1, range(12, 16), 2); print('SMOKE: built, 1 batch,', len(rows), 'letters drawn; route B hosts', len(iqr_rb), '(no target computed or printed)', flush=True); sys.exit(0)
    rows, share = AU.draw(z, X15, a.k, range(12, 16), 2); S = AU.summary(rows); M0 = AU.M0; rel = S['G8'] / M0['G8'] - 1; word = 'A' if abs(rel) <= 0.10 else 'B'
    IQ = dict(route_B=dict(hosts=qs(list(iqr_rb.values())), items=qs(items_rb)))
    for k_, (f, m) in HP.items():
        Z = np.load(f, allow_pickle=False); iq = json.loads(str(Z['iqr'])); hs = [str(h) for h in Z['host']]; IQ[k_] = dict(hosts=qs([iq[h] for h in set(hs)]), items=qs([iq[h] for h in hs]))
    O = dict(tool='audit_rb', filed='(265) ee5a3f78 section 2', arm='XQ3', cell=c, seed=s, k=a.k, F_FE3=X15.F_FE3, summary=S, paint_share=share, M0=M0, G8_rel_vs_M0=rel, decision=word, rule='A if |G8 / 0.110 - 1| <= 0.10, else B',
             iqr=IQ, code={'audit_rb.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()} | AU.code(), rows=[{k_: v for k_, v in o.items() if k_ != 'prof'} for o in rows], sec=time.time() - t0)
    json.dump(O, open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
    print('AUDIT_RB XQ3', c, s, 'G5', round(S['G5'], 1), 'G6', round(S['G6'], 4), 'G8', round(S['G8'], 5), f'({rel:+.3f} vs M0)', 'G9sum', round(S['G9_sum'], 4), 'share', round(share['share'], 4), 'DECISION', word,
          'IQR med route B / P4v3 / P4M', [round(IQ[q]['hosts']['median'], 3) for q in ('route_B', 'P4v3', 'P4M')], a.out, flush=True)
