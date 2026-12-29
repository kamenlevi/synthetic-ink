"""lab diverse zw_side.py ((281g) 3 / (281i) 3, printed beside, no word): for every zero-width noisy row, U SD and D SD on the fresh draws, D / U, U's own SD ratio fresh / calibration (the bar's
"""
import sys, os, json, hashlib, numpy as np; sys.path.insert(0, 'LABS/variety'); import variety as VA
side, fv, cv, out = sys.argv[1:5]; h = {'A': 'P4B', 'B': 'P4A'}[side]; B = json.load(open(VA.BANDS))
def load(fs): V = []; [V.extend(json.load(open(f))['views']) for f in fs.split(',')]; return V
VF, VC = load(fv), load(cv); R = {}
for name, kind, pap, ext, pex in VA.ROWS:
    b = B['rows'][h][name]
    if kind != 'noisy' or b['hi'] != 0: continue
    def arm(V, a):
        S = [v for v in V if v['arm'] == a]; x = np.array([pex(v) for v in S], float); pl = np.array([v['place'] for v in S]); ok = np.isfinite(x); return x[ok], pl[ok]
    xu, pu = arm(VF, 'U'); xd, pd = arm(VF, 'D'); xc, _ = arm(VC, 'U'); su, sd_, sc = VA.sd(xu), VA.sd(xd), VA.sd(xc)
    rng = np.random.default_rng(59); gi = lambda pl: [np.flatnonzero(pl == p) for p in np.unique(pl)]; iu, idd = gi(pu), gi(pd); r = []
    for _ in range(4000):
        a = np.concatenate([iu[j] for j in rng.integers(0, len(iu), len(iu))]); d = np.concatenate([idd[j] for j in rng.integers(0, len(idd), len(idd))]); r.append(VA.sd(xd[d]) / VA.sd(xu[a]))
    R[name] = dict(U_sd=su, D_sd=sd_, D_over_U=sd_ / su, bar=1.05, within=bool(sd_ <= 1.05 * su), U_fresh_over_cal=su / sc, U_cal_sd=sc, boot99_D_over_U=[float(np.percentile(r, .5)), float(np.percentile(r, 99.5))])
    print(f"{name:20s} U {su:.4f} D {sd_:.4f} D/U {sd_ / su:.3f} ({'within' if sd_ <= 1.05 * su else 'ABOVE'} 1.05) | U fresh/cal {su / sc:.3f} | boot 99 % D/U [{R[name]['boot99_D_over_U'][0]:.3f}, {R[name]['boot99_D_over_U'][1]:.3f}]")
json.dump(dict(side=side, rows=R, fresh=fv, cal=cv, variety=hashlib.md5(open(VA.__file__, 'rb').read()).hexdigest(), code=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()), open(out, 'w'), indent=1)
print(out, hashlib.md5(open(out, 'rb').read()).hexdigest())
