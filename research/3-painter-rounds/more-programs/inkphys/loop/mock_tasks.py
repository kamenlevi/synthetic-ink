"""mock on P4A's REAL loop letters only: planted versions stand in for painted letters. No painted crop is opened."""
import sys; sys.path.insert(0, '.'); from common import *
f = {k: f'{HERE}/mock/{k}.npz' for k in ('m0', 'g4', 'g8', 'b3', 'b5', 'g4b3')}; pl = np.load(f['m0'])['place']; n = len(pl); T = []
def half(seed):
    r = np.random.default_rng([4242, seed]); h = np.zeros(n, bool)
    for p in np.unique(pl): j = r.permutation(np.flatnonzero(pl == p)); h[j[:len(j) // 2 + int(len(j) % 2 and r.random() < .5)]] = True
    return h
for s in range(12):
    h = half(s); a, b = np.flatnonzero(~h).tolist(), np.flatnonzero(h).tolist()
    for fr in ('crop', 'window'):
        for k in f:
            if k == 'm0' or s < 4: T.append(dict(id=f'{k}|{fr}|{s}', A=f['m0'], ia=a, B=f[k], ib=b, frame=fr, seed=s, fam=['gbm'] + (['cnn'] if (k == 'm0' and s < 4) or (k in ('g8', 'b5', 'g4b3') and s < 2) else [])))
json.dump(dict(tasks=T), open('mock/TASKS.json', 'w')); print(len(T), sum('cnn' in t['fam'] for t in T), 'cnn')
