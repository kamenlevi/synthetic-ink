"""lab c6 labcheck.py: the checker's request (03:36, on (274c)): read-only printout of the paint pool's window labels BEFORE (255f) strict (the labels c6s g6_real and audit_c6's BASICS read), on EVERY pool window (a superset of the
200-step audit's host windows): np.unique of the label, per window the count of (lab == 1) XOR (DP.T >= 128) (expected 0) and the share of 255; also which of these windows the first 200 batches' pairs use.
"""
import sys, os, json, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import audit_c6 as AC, numpy as np
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'out')]; p.add_argument('--cfile'); p.add_argument('--r10'); a = p.parse_args(); a.todo, a.steps, a.dry = 'T1R0:511', 19200, False
os.path.exists(a.out) and sys.exit('REFUSED: output exists'); W = AC.World(a); used = set()
W.dial(0.0, W.F, W.F)
for k in range(200):
    for i in range(2): e, _, _ = W.pair(k, i); used.add(str(e['w']))
rows = []
for w, L in W.WL.items():
    T = W.t(w); rows.append(dict(window=w, used_k200=w in used, values=[int(v) for v in np.unique(L)], xor_lab1_T128=int(((L == 1) ^ (T >= 128)).sum()), share255=float((L == 255).mean()), share1=float((L == 1).mean()), px=int(L.size)))
allv = sorted({v for r in rows for v in r['values']}); O = dict(tool='labcheck.py', windows=len(rows), used_k200=len(used), used_all_in_pool=used <= set(W.WL), values_all=allv, xor_total=sum(r['xor_lab1_T128'] for r in rows),
         xor_total_used=sum(r['xor_lab1_T128'] for r in rows if r['used_k200']), share255_range=[min(r['share255'] for r in rows), max(r['share255'] for r in rows)], rows=rows, code=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
json.dump(O, open(a.out, 'w'), indent=1); print('LABCHECK windows', O['windows'], 'used k<200', O['used_k200'], 'values', allv, 'xor total', O['xor_total'], 'xor used', O['xor_total_used'], '255 share', [round(x, 4) for x in O['share255_range']], a.out, hashlib.md5(open(a.out, 'rb').read()).hexdigest())
