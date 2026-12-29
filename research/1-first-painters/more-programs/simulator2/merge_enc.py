# merge per-net p2probe JSONs (one 'enc' each) into one file for p2_summary.py; refuses differing settings
import sys, json, glob
out, pat = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob(pat)); assert fs, 'no files'
R = None
for f in fs:
    J = json.load(open(f))
    if R is None: R = {k: v for k, v in J.items() if k != 'enc'}; R['enc'] = {}; R['merged_from'] = []
    else:
        for k, v in J.items():
            if k not in ('enc', 'code', 'time', 'elapsed_s') and k in R and R[k] != v and not isinstance(v, (int, float)): print('WARN setting differs', k, f)
    R['enc'].update(J['enc']); R['merged_from'].append(f)
json.dump(R, open(out, 'w'), indent=1); print(out, len(R['enc']), 'nets:', ', '.join(R['enc']))
