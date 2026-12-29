""""""
import sys, json, hashlib; sys.path.insert(0, 'LABS/match/code'); import clearink as I
H = 'LABS/match'; e = dict(zip('AB', map(float, sys.argv[1:3]))); n = 'INK0' if not any(e.values()) else 'INK'
for s in 'AB':
    t = json.load(open(f'{H}/out/T8_{s}_all.json')); assert -8 <= e[s] <= 8; t['edge_in'] = e[s]; t['version'] = 8; b = json.dumps(t, indent=1).encode(); f = f'{H}/{n}_{s}.json'; open(f, 'wb').write(b); m = hashlib.md5(b).hexdigest(); I.table(f, m); print(f, m)
