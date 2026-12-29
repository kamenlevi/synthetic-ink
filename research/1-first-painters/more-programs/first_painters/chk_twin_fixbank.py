"""Two scorer units can share one component: the later unit's save overwrote the npz and dropped its higher k. Recut the missing Rb_k (same sources, same estimator); verify one kept Rb per repaired file; dedupe INDEX."""
import json, importlib.util, numpy as np
S = 'LABS/first_painters/'; T = f'{S}/data/cbank/c3all_blank_chk'; sp = importlib.util.spec_from_file_location('g', f'{S}/code/frozen/gen_9a29850a.py'); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
J = json.load(open(f'{T}/INDEX.json')); U = {(i['name'], i['k']): i for i in J['items']}; assert all(U[(i['name'], i['k'])] == i for i in J['items']); B = {}
for (n, k), i in U.items(): B.setdefault(n, {})[k] = i
ND = json.load(open(f'{S}/data/cbank/c3all/INDEX.json'))['npz_dir']; fix = 0
for n, ks in B.items():
    z = dict(np.load(f'{T}/{n}.npz')); miss = [k for k in ks if f'Rb{k}' not in z]
    if not miss: continue
    c = np.load(f'{ND}/{n}.npz'); w = c['weight'].astype(np.float32); dl = c['dil'] & (w > 0); h, x = dl.shape; sv = np.load(f'{S}/data/d1merged/{ks[0]["win"]}/sv.npy').astype(np.float32)
    def cut(i): y, q = i['y0b'], i['x0b']; return ((sv[:, y:y + h, q:q + x] - g.lowpass_t(sv, dl, y, q, 12.0)) * w[None] * dl[None]).astype(np.float16)
    k0 = next(k for k in ks if f'Rb{k}' in z); assert np.array_equal(cut(ks[k0]), z[f'Rb{k0}'])
    for k in miss: z[f'Rb{k}'] = cut(ks[k]); fix += 1
    np.savez_compressed(f'{T}/{n}.npz', **z)
J['items'] = list(U.values()); J['n'] = len(U); json.dump(J, open(f'{T}/INDEX.json', 'w'), indent=0); print('items', len(U), 'components', len(B), 'recut', fix)
