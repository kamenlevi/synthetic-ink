"""REFUTER-2 report-only (dev tag the painter lab-PC-dev3): zero-distance operator variants (refute_reloc.py --tp-variants) vs in place, per bin,
one real-vs-blank probe (obs v4 fit_lr refit on the dumped 12 features; real / blank identical to the tp_replace run), common units per bin,
segment-block bootstrap CI of AUC(variant vs blank) - AUC(real in place vs blank) on the same blanks. Plus volume fidelity from .vstat.json."""
import json, sys, collections, numpy as np
sys.path.insert(0, 'LABS/first_painters/code')
import refute_reloc_an as M
P = M.P + (sys.argv[1] if len(sys.argv) > 1 else 'refute_dev3_tpzero_ops')
R = json.load(open(P + '.percrop.json'))['rows']; VS = json.load(open(P + '.vstat.json'))
T = M.load('faintdiag_dev3_tp_replace')
key = lambda r: (r['kind'], r['win'], r['_cy'], r['_cx'])
tk = {key(r): r for r in T if r['kind'] != 'synth'}; assert all(np.allclose(r['a3'], tk[key(r)]['a3']) for r in R if r['kind'] != 'synth'), 'real / blank differ from tp_replace'
sc = M.score(R, R); VARS = list(dict.fromkeys(r['var'] for r in R if r['kind'] == 'synth'))
print('R vs Rlp (halo-excluded low-pass residual) max abs err p50/max:', np.round(np.percentile(VS['R_vs_Rlp_maxerr'], [50, 100]), 3) if 'R_vs_Rlp_maxerr' in VS else None)
print('R outside weight support nonzero voxels:', VS['R_outside_wgt_nonzero'], '| cb_background reproduces bank R: max abs err p50/max', np.round(np.percentile(VS['R_vs_bank_maxerr'], [50, 100]), 3))
print('fails per variant:', VS.get('fail'))
fid = collections.defaultdict(list)
for f in VS['fid']: fid[(f['var'], f['st'])].append(f)
for st in M.BINS:
    F = [r for r in R if r['st'] == st]; bl = [r for r in F if r['kind'] == 'blank']; re = [r for r in F if r['kind'] == 'real']
    U = set.intersection(*[{r['real_uid'] for r in F if r['kind'] == 'synth' and r['var'] == v} for v in VARS])
    reU = [r for r in re if r['uid'] in U]; s = lambda L: [sc[id(r)] for r in L]; a0 = M.auc(s(reU), s(bl))
    print(f'\n== {st}: units in place {len({r["uid"] for r in re})}, common to all variants {len(U)}; in place (common units) AUC vs blank {a0:.3f} (all real {M.auc(s(re), s(bl)):.3f}); n blank {len(bl)}')
    print(f'   {"variant":14s} {"AUC":>6s} {"diff":>7s} {"CI95":>17s}  {"n":>4s} | halo rms  mean  frac_changed (median over units)')
    for v in VARS:
        sy = [r for r in F if r['kind'] == 'synth' and r['var'] == v and r['real_uid'] in U]; a = M.auc(s(sy), s(bl))
        ci = M.boot_diff(F, sc, sy, reU, tag=f'ops|{st}|{v}') if len(U) >= 3 else [np.nan, np.nan]
        fz = fid[(v, st)]; med = lambda k: np.median([x[k] for x in fz]) if fz else np.nan
        ex = ''
        if v.startswith('gen'): ex = f" amp p10/50/90 {np.round(np.percentile([r['amp'] for r in sy], [10, 50, 90]), 3)}"
        print(f'   {v:14s} {a:6.3f} {a - a0:+7.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  {len(sy):4d} | {med("rms"):7.3f} {med("mean"):+6.3f} {med("frac_changed"):.3f}{ex}')
