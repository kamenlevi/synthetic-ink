"""t_specks.py DIR: single px of value 0 (natural dark specks of the raw 0139 scan): as frequent in laid ink as in the laid bare twin and in untouched papyrus? By letters' own marks and by place, so that the answer has an error"""
import sys, numpy as np, json
D = sys.argv[1]; v, b, t, m = (np.load(f'{D}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare', 'b_bare')); R = []
for i in range(len(v)):
    V, T_, K = np.array(v[i]), np.array(t[i]), b[i] == 1; far = np.array(b[i]) == 0; R.append([(V == 0)[:, K].sum(), (T_ == 0)[:, K].sum(), K.sum() * 17, (V == 0)[:, far].sum(), far.sum() * 17, (V <= 3)[:, K].sum(), (T_ <= 3)[:, K].sum(), (V <= 3)[:, far].sum()])
R = np.array(R, float); f = lambda a, n: 1e6 * a.sum(-1) / n.sum(-1); g = np.random.default_rng(0); J = g.integers(0, len(R), (2000, len(R))); S = R[J]
for name, a, n in (('value 0, laid ink', 0, 2), ('value 0, laid bare twin', 1, 2), ('value 0, untouched papyrus', 3, 4), ('value 0 to 3, laid ink', 5, 2), ('value 0 to 3, twin', 6, 2), ('value 0 to 3, untouched', 7, 4)): print(f'{name:28s} {1e6 * R[:, a].sum() / R[:, n].sum():7.1f} of a million px  [{", ".join(f"{q:.1f}" for q in np.percentile(f(S[:, :, a], S[:, :, n]), [2.5, 97.5]))}]')
print('crops with any: ink', (R[:, 0] > 0).mean().round(2), 'twin', (R[:, 1] > 0).mean().round(2)); I = json.load(open(f'{D}/INFO.json')); print({k: I.get(k) for k in ('name', 'soft', 'code', 'code2')})
