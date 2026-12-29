"""Pool the two minimal exclusion-sweep runs (seeds 7963 / 7964, 60 spots each) into place/COUNTER_HALO.json and print the table.
"""
import hashlib, json, sys
import numpy as np
out, ins = sys.argv[1], sys.argv[2:]; J = [json.load(open(f)) for f in ins]; O = dict(inputs={f: hashlib.md5(open(f, 'rb').read()).hexdigest() for f in ins}, code=hashlib.md5(open(__file__, 'rb').read()).hexdigest(), rows={})
for key in J[0]['rows']:
    rs = [j['rows'][key] for j in J if key in j['rows']]; n = np.array([r['n'] for r in rs], float); m = np.array([r['AW'] for r in rs]); sd = np.array([(r['ci'][1] - r['ci'][0]) / (2 * 1.96) * np.sqrt(r['n']) for r in rs])
    N = n.sum(); mu = float((n * m).sum() / N); var = float((((n - 1) * sd ** 2).sum() + (n * (m - mu) ** 2).sum()) / (N - 1)); se = np.sqrt(var / N)
    lab = float((n * np.array([r['labelled'] for r in rs])).sum() / N); gap = float((n * np.array([r['gap'] for r in rs])).sum() / N)
    O['rows'][key] = dict(AW=mu, ci=[mu - 1.96 * se, mu + 1.96 * se], n=int(N), per_run=[float(x) for x in m], labelled=lab, gap=gap)
    q = O['rows'][key]; r_, k_, t_ = key.split(); print(f'exclusion {r_[1:]:>3s} px, {k_}, stop below {float(t_):.2f} uncovered: AW {mu:+.3f} [{q["ci"][0]:+.3f}, {q["ci"][1]:+.3f}] n {int(N)} (runs {m[0]:+.3f} / {m[-1]:+.3f}) | labelled {100 * lab:.1f}% | gap {100 * gap:.1f}%')
json.dump(O, open(out, 'w'), indent=1)
