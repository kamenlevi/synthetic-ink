"""stand-in round on P4A's REAL loop letters: REAL = one half of the letters, 'painted' = the other half, changed. far = every letter with a 3 px cut; near = half of them; same = unchanged. No painted letter."""
import sys; sys.path.insert(0, '.'); from common import *; r = np.random.default_rng(5); m = {k: dict(np.load(f'mock/{k}.npz')) for k in ('m0', 'b3', 'b3h')}; pl = m['m0']['place']; h = np.zeros(len(pl), bool)
for p in np.unique(pl): j = r.permutation(np.flatnonzero(pl == p)); h[j[:len(j) // 2]] = True
os.makedirs('mockround', exist_ok=True); per = [k for k in m['m0'] if k not in ('names', 'src', 'src_md5', 'n_in')]
def put(n, s, q): o = np.flatnonzero(q); np.savez(f'mockround/F_{n}_P4A.npz', names=m[s]['names'], k=o, pair=o * 0, view=np.array(['a'] * len(o)), **{k: m[s][k][o] for k in per})
put('REAL', 'm0', ~h); put('PLANT', 'b3h', ~h); put('far', 'b3', h); put('near', 'b3h', h); put('same', 'm0', h); print((~h).sum(), h.sum())
