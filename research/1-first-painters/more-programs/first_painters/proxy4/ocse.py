""""""
import sys, os, json; OUT_, N_ = sys.argv[1:]; H = os.path.dirname(os.path.abspath(__file__)); src = open(f'{H}/oc3d.py').read().split('an.NB = int(')[0]; sys.argv = ['oc3d.py', OUT_, N_]; g = dict(__file__=f'{H}/oc3d.py', __name__='oc'); exec(compile(src, f'{H}/oc3d.py', 'exec'), g); F, P, an, np = g['F'], g['P'], g['an'], g['np']; assert an.NB == 4000
q = lambda R: (lambda E: (lambda a, b: (E.ci(a)['se'], E.ci(b)['se'], E.ci(a - b)['se']))(E.gain('HS_R', 0, F.ALL), E.gain('HS_R25', 0, F.ALL)))(F.reader(R, P.J, g['CELLS'])); o = {}
for harsh in (False, True):
    x = np.array([q(g['world'](np.random.default_rng([37, int(harsh), k]), harsh)) for k in range(int(N_))]); n = 'half alike' if harsh else 'twins'
    if not harsh: o['level, network S'], o['level, network L'] = x[:, 0], x[:, 1]
    o[f'R - R25, {n}'] = x[:, 2]
m = {k: float(v.mean()) for k, v in o.items()}; lv, mo = max(m['level, network S'], m['level, network L']), m['R - R25, half alike']; lk = 'level, network S' if m['level, network S'] == lv else 'level, network L'
r = dict(nsim=int(N_), mean_se=m, se_level=lv, se_more=mo, limit_level=1.25 * lv, limit_more=1.25 * mo, tagged_when_noise_is_as_assumed=dict(level=float((o[lk] > 1.25 * lv).mean()), more=float((o['R - R25, half alike'] > 1.25 * mo).mean())), oc3d=P.real3.A.md5f(f'{H}/oc3d.py'), ocse=P.real3.A.md5f(f'{H}/ocse.py')); json.dump(r, open(OUT_, 'w'), indent=1); print(json.dumps(r, indent=1))
