"""loop5: the balanced features on the real-letters mock (mock5), gradient boosting only; the CNN's part of the rehearsal is still to run"""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import round as RD; from read import *; from read import gather
D = f'{HERE}/mock5'; ok = True
for h in ('P4A', 'P4B'):
    fs = [f'{D}/TASKS_{h}_{v}.json' for v in ('near', 'same')]; J = [json.load(open(f)) for f in fs]; tmp = []
    import read as R; L0 = json.load
    R.json = type('J', (), dict(load=staticmethod(lambda f: (lambda j: j | dict(tasks=[t | dict(fam=['gbm']) for t in j['tasks'] if 'gbm' in t['fam']]))(L0(f)))))          # features only
    L, B = gather(fs, dict(gbm=sorted(glob.glob(f'{D}/P_gbm_{h}_*.npz')))); R.json = json
    for fr in RD.FR:
        r = rr(L['gbm', 'RR', fr], B); p, n, s = (Cell(L['gbm', k, fr], B) for k in ('PLANT', 'near', 'same')); d = diff(s, n); c = abs(r['mean'] - .5) <= .03 and p.lo > max(.5, r['mean']) and word_target(n, r) == 'NOT REACHED' and RD.guarded(word_target(s, r), r['mean']) != 'NOT REACHED' and d['hi'] < 0; ok &= bool(c)
        print(f'{h} gbm {fr:6s} RR {r["mean"]:.3f} | planted {p.auc:.3f} [{p.lo:.3f}, {p.hi:.3f}] | near {n.auc:.3f} | same {s.auc:.3f} [{s.lo:.3f}, {s.hi:.3f}] {word_target(s, r)} | same - near {d["d"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]', 'PASS' if c else 'FAIL')
print('FEATURE HALF OF THE REHEARSAL', 'PASS' if ok else 'FAIL')
