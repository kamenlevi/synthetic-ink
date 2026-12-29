"""lab learned2 after.py: AFTER Part A was read, decides no word. raw levels, and every arm minus the 'bare' swap (paired)"""
import sys; sys.path.insert(0, 'LABS/learned2/code'); from check import *
Z = [np.load(f'{HERE}/out/CHECK_{s}.npz') for s in AR]; r = np.stack([z['r'] for z in Z]); have, place = Z[0]['have'], Z[0]['place']; assert np.array_equal(np.load(f'{HERE}/out/GROUP.npz')['pk'], np.load(f'{HERE}/out/SITES.npz')['pk']); _, _, pk = letters(); assert np.array_equal(np.load(f'{HERE}/out/GROUP.npz')['pk'], pk); print('order of letters asserted')
D = [np.load(f'LABS/learned/out/DIAG_{s}.npz')['r'] for s in AR]; D = np.stack(D); import importlib; A7 = ['real', 'bare1', 'bare2', 'pasted', 'around', 'seam', 'own_flat', 'coarse', 'fine']
print('levels, per reader: DIAG'); [print(f'  {k:9s}', D[:, :, i].mean(1).round(3)) for i, k in enumerate(A7)]; print('levels: CHECK'); [print(f'  {k:9s}', r[:, :, i].mean(1).round(3)) for i, k in enumerate(ARMS2)]
print('same crops, same reader: largest difference real / bare1 / bare2 / fine=own', [float(np.abs(r[:, :, i] - D[:, :, j]).max().round(4)) for i, j in ((0, 0), (1, 1), (2, 2), (3, 8))])
v, b = boot(np.stack([r[:, :, i] - r[:, :, 4] for i in range(len(ARMS2))]), place, seed=887000); O = {}
for i, k in enumerate(ARMS2):
    if have[:, i].all() and k != 'bare': O[k] = [float(v[i]), float(np.quantile(b[:, i], .025)), float(np.quantile(b[:, i], .975))]; print(f'{k:10s} minus bare swap', np.round(O[k], 3))
json.dump(O, open(f'{HERE}/out/AFTER.json', 'w'), indent=1)
