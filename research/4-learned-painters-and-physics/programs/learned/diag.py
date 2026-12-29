""""""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import proof as P; from proof import *
import torch.nn.functional as F
A7 = ['real', 'bare1', 'bare2', 'pasted', 'around', 'seam', 'own_flat', 'coarse', 'fine']
def low(v):
    r = torch.arange(-6, 7).float(); g = torch.exp(-r ** 2 / 8); g /= g.sum(); q = F.pad(v[:, None], (6,) * 4, mode='reflect'); return F.conv2d(F.conv2d(q, g[None, None, :, None]), g[None, None, None, :])[:, 0]
def arms(c, K, sd):
    r, b1, b2 = [torch.from_numpy(c[q].astype(np.float32)) for q in range(3)]; w = T.taper(torch.from_numpy(sd)[None])[0]; w = w.reshape(1, 96, 96); K = torch.from_numpy(K)
    put = lambda base, new: base + w * (new - base); fl = (r[:, K].mean(1) - .5 * (b1[:, K].mean(1) + b2[:, K].mean(1)))[:, None, None]
    return torch.stack([r, b1, b2, put(b2, r), put(r, b1), put(b2, b1), b2 + w * fl, put(b2, low(r) + b2 - low(b2)), put(b2, low(b2) + r - low(r))]).round().clamp(0, 255)
def score(seed):
    t0 = time.time(); m, px = reader(int(seed)); X, M = T.load('B'); pk = np.random.default_rng(850900).permutation(picked(M))[:200]; Pp = []
    for i in pk:
        a, b = M['st'][i]; x = (arms(np.array(X[i, :3]), M['K'][i], M['sd'][i]) - a) / b
        with torch.no_grad(): p = torch.sigmoid(torch.cat([m(q) for q in x.split(3)])).numpy()
        Pp.append([px.smooth(q)[M['K'][i]].astype(np.float32) for q in p])
    pool = np.sort(np.concatenate([np.concatenate(p[1:3]) for p in Pp])); r = np.array([[(np.searchsorted(pool, q, 'left').mean() + np.searchsorted(pool, q, 'right').mean()) / 2 for q in p] for p in Pp]) / len(pool)
    np.savez(f'{ROOT}/out/DIAG_{seed}.npz', r=r, place=M['place'][pk]); print('DIAG', seed, len(pk), f'{time.time() - t0:.0f} s')
def rd():
    Z = [np.load(f'{ROOT}/out/DIAG_{s}.npz') for s in AR]; r = np.stack([z['r'] for z in Z]); bare = r[:, :, 1:3].mean(2); D = np.stack([r[:, :, a] - bare for a in range(len(A7))]); v, b = boot(D, Z[0]['place'], seed=850950); O = {}
    for i, k in enumerate(A7):
        if k in ('bare1', 'bare2'): continue
        s = b[:, i] / b[:, 0]; q = [float(v[i] / v[0])] + [float(np.quantile(s, z)) for z in (.025, .975)]; O[k] = dict(D1=[float(v[i])] + [float(np.quantile(b[:, i], z)) for z in (.025, .975)], share=q, per_seed=D[i].mean(1).tolist(), says='CARRIES' if q[0] >= .5 and q[1] > .25 else 'NOT' if q[2] < .25 else 'UNCLEAR')
        print(k, np.round(O[k]['D1'], 3), 'share of real', np.round(q, 2), O[k]['says'], np.round(O[k]['per_seed'], 3))
    s = O['seam']; ok = s['D1'][1] <= 0 <= s['D1'][2] or s['share'][2] < .25; print('CONTROL', 'OK' if ok else 'FAILED: NO WORD'); json.dump(dict(control=bool(ok), arms=O), open(f'{ROOT}/out/DIAG_B.json', 'w'), indent=1)
if __name__ == '__main__': rd() if sys.argv[1] == 'read' else score(sys.argv[1])
