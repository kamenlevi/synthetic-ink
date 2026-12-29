"""writes FILE.npz examples for paintcheck.py from used letters of the CHECK half: example.py ARM N OUTDIR (bare twin = own_t)"""
import sys; from arms import *; arm, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; S, J = letters(); J = [i for i in J if not S.tune[i]]; J = J[::max(1, len(J) // n)][:n]; q = tabs(); D = {k: [] for k in ('host', 'ink', 'bare')}
for i in J: O, k = fakes(S, i, q, (arm, 'own_t')); [D[a].append(np.moveaxis(O[b], -1, 0).astype(np.uint8)) for a, b in (('host', 'near'), ('ink', arm), ('bare', 'own_t'))]
np.savez(f'{out}/EX_{arm}.npz', **{a: np.array(v) for a, v in D.items()}, sd=S.sd[J], place=S.place[J], scale=np.array([S.st[S.win[i]] for i in J]))
