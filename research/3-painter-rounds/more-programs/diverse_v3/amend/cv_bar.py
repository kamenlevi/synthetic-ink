"""lab diverse amend/cv_bar.py: the proposed SCALE-FREE reading of (281g) 3's zero-width rows (amendment AMEND_CV_BAR.md, filed before any grade under it; (299) Q2).
For every variety 'noisy' row whose real band is zero-width (b['hi'] == 0), per arm, from the SAME per-letter values dv_grade uses (variety.ROWS extractors, variety.py md5-pinned):
  SD   = variety.gstat('noisy', x)   (the filed statistic)
  MEAN = mean(x) over finite x;  CV = SD / |MEAN|
  absolute bar (filed): D SD <= 1.05 x U SD;  CV bar (proposed): D CV <= 1.05 x U CV; a row whose |U MEAN| < 1e-6 is 'CV undefined' (reported, counts as failing the CV bar).
"""
import os, sys, json, argparse, hashlib
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
import numpy as np
LB = 'LABS/'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); HALF = {'A': 'P4B', 'B': 'P4A'}
p = argparse.ArgumentParser(); p.add_argument('side', choices=['A', 'B']); p.add_argument('views', nargs='+'); p.add_argument('--variety-md5', required=True); p.add_argument('--out'); a = p.parse_args()
vf = f'{LB}/variety/variety.py'; md5f(vf) == a.variety_md5 or sys.exit('REFUSED: variety.py md5'); sys.path.insert(0, f'{LB}/variety'); import variety as VA
B = json.load(open(VA.BANDS)); h = HALF[a.side]; V = []
for f in a.views:
    J = json.load(open(f)); J['side'] == a.side or sys.exit('REFUSED: side'); V += J['views']
arm = np.array([v['arm'] for v in V]); R = []
for name, kind, pap, ext, pex in VA.ROWS:
    if kind != 'noisy' or B['rows'][h][name]['hi'] != 0: continue
    st = {}
    for ar in ('U', 'D'):
        x = np.array([pex(v) for v, m in zip(V, arm == ar) if m], float); xf = x[np.isfinite(x)]
        sdv = float(VA.gstat('noisy', x)); mu = float(xf.mean()) if len(xf) else np.nan; st[ar] = dict(sd=sdv, mean=mu, cv=(sdv / abs(mu)) if abs(mu) >= 1e-6 else None, n=int(len(xf)))
    u, d = st['U'], st['D']; abs_ok = d['sd'] <= 1.05 * u['sd']; cv_ok = (u['cv'] is not None and d['cv'] is not None and d['cv'] <= 1.05 * u['cv'])
    judged = 'CV' if (u['cv'] is not None and u['cv'] <= 1.0) else 'ABS'          # the judge addendum 01:46: U CV > 1 (or undefined) keeps the absolute bar
    amend_ok = cv_ok if judged == 'CV' else abs_ok
    R.append(dict(row=name, U=u, D=d, sd_ratio=d['sd'] / u['sd'], cv_ratio=(d['cv'] / u['cv']) if u['cv'] and d['cv'] is not None else None, abs_pass=bool(abs_ok), cv_pass=bool(cv_ok), judged=judged, amend_pass=bool(amend_ok)))
for r in R: print(f"{r['row']:22s} [{r['judged']}-judged] U mean {r['U']['mean']:.5f} SD {r['U']['sd']:.5f} CV {r['U']['cv'] if r['U']['cv'] is None else round(r['U']['cv'], 3)} | D mean {r['D']['mean']:.5f} SD {r['D']['sd']:.5f} CV {r['D']['cv'] if r['D']['cv'] is None else round(r['D']['cv'], 3)} | amended {'pass' if r['amend_pass'] else 'FAIL'}")
for r in R: print(f"{r['row']:22s} SD D/U {r['sd_ratio']:.3f} {'pass' if r['abs_pass'] else 'FAIL'} | CV D/U {r['cv_ratio'] if r['cv_ratio'] is None else round(r['cv_ratio'], 3)} {'pass' if r['cv_pass'] else 'FAIL'} | mean U {r['U']['mean']:.5f} D {r['D']['mean']:.5f}")
S = dict(abs_all_pass=all(r['abs_pass'] for r in R), cv_all_pass=all(r['cv_pass'] for r in R), amend_all_pass=all(r['amend_pass'] for r in R), cvjudged_all_pass=all(r['cv_pass'] for r in R if r['judged'] == 'CV'), n_rows=len(R), n_cv_judged=sum(r['judged'] == 'CV' for r in R)); print('SUMMARY', S)
if a.out: json.dump(dict(side=a.side, views=[(f, md5f(f)) for f in a.views], rows=R, summary=S, code=md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1)
