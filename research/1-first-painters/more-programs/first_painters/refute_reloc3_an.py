"""REFUTER-3 report-only (dev tag the painter lab-PC-dev3): relocated transplant with the fixed operator (bank c3all + single weighting, replace1w) vs in place,
vs the old relocated transplant (PLACE_Bll, obs replace), and vs the zero-distance fixed operator (ops run on c3all, variant tfix); one real-vs-blank
probe refit on the shared real / blank crops; common units per bin; segment-block bootstrap CIs."""
import json, sys, numpy as np
sys.path.insert(0, 'LABS/first_painters/code')
import refute_reloc_an as M
T = M.load('faintdiag_dev3_tp_replace'); N = M.load('refute_dev3_reloc_c3_1w'); Z = [r for r in M.load('refute_dev3_tpzero_ops_c3') if r['kind'] != 'synth' or r['var'] == 'tfix']
key = lambda r: (r['kind'], r['win'], r['_cy'], r['_cx'])
for X in (N, Z):
    tk = {key(r): r for r in T if r['kind'] != 'synth'}; xs = [r for r in X if r['kind'] != 'synth']
    assert len(xs) == len(tk) and all(np.allclose(r['a3'], tk[key(r)]['a3']) for r in xs), 'real / blank crops differ'
sides = dict(real=[r for r in T if r['kind'] == 'real'], reloc_old=[r for r in T if r['kind'] == 'synth'], reloc_fixed=[r for r in N if r['kind'] == 'synth'],
             zero_fixed=[r for r in Z if r['kind'] == 'synth'])
test = sum(sides.values(), []) + [r for r in T if r['kind'] == 'blank']; sc = M.score(T, test); s = lambda L: [sc[id(r)] for r in L]
same = [(a['win'], a['real_uid'], a['_cy'], a['_cx']) for a in sides['reloc_fixed']]; old = {(a['win'], a['real_uid'], a['_cy'], a['_cx']) for a in sides['reloc_old']}
print('relocated crops at identical centres old vs fixed:', sum(x in old for x in same), '/', len(same))
for st in M.BINS:
    F = [r for r in test if r['st'] == st]; bl = [r for r in F if r['kind'] == 'blank']
    U = {r['real_uid'] for r in sides['reloc_fixed'] if r['st'] == st} & {r['real_uid'] for r in sides['reloc_old'] if r['st'] == st}
    sub = {k: [r for r in v if r['st'] == st and (r.get('real_uid') or r['uid']) in U] for k, v in sides.items()}
    Uz = U & {r['real_uid'] for r in sub['zero_fixed']}
    a = {k: M.auc(s(v), s(bl)) for k, v in sub.items()}
    print(f'\n== {st}: common units {len(U)} (with zero_fixed {len(Uz)}); ' + '  '.join(f'{k} {v:.3f} (n {len(sub[k])})' for k, v in a.items()))
    if len(U) < 3: continue
    for x, y in (('reloc_fixed', 'real'), ('reloc_old', 'real'), ('reloc_fixed', 'reloc_old'), ('zero_fixed', 'real'), ('reloc_fixed', 'zero_fixed')):
        X_, Y_ = sub[x], sub[y]
        if 'zero_fixed' in (x, y): X_ = [r for r in X_ if (r.get('real_uid') or r['uid']) in Uz]; Y_ = [r for r in Y_ if (r.get('real_uid') or r['uid']) in Uz]
        ci = M.boot_diff(F, sc, X_, Y_, tag=f'r3|{st}|{x}|{y}')
        print(f'   {x} - {y}: {M.auc(s(X_), s(bl)) - M.auc(s(Y_), s(bl)):+.3f} CI [{ci[0]:+.3f}, {ci[1]:+.3f}]')
