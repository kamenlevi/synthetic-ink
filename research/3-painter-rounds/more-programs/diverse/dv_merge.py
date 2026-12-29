""""""
import sys, json, hashlib, os
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
out, fs = sys.argv[1], sys.argv[2:]; os.path.exists(out) and sys.exit(f'{out} exists')
J = [json.load(open(f)) for f in fs]; len({j['side'] for j in J}) == 1 and len({j['dials_file'] for j in J}) == 1 or sys.exit('REFUSED: side / dials differ')
cov = [k for j in J for k in range(j['k0'], j['k1'])]; len(cov) == len(set(cov)) or sys.exit('REFUSED: overlap')
M = {k: v for k, v in J[0].items() if k != 'views'}; M.update(views=[v for j in J for v in j['views']], k0=min(cov), k1=max(cov) + 1, merged_from={os.path.basename(f): md5f(f) for f in fs}, fed=sum((j.get('fed') or [] for j in J), []) or None)
json.dump(M, open(out, 'w'), default=float); print(out, md5f(out), len(M['views']), 'views')
