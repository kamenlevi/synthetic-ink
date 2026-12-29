"""lab ink0211 noise0211.py (the test page): noise0211.py 0139 | v12 (needs LOCK_NOISE.txt with the checker's PASS naming this file) -> out/NOISE_<set>.npz ; noise0211.py read ; noise0211.py test (made-up papyrus)"""
import os, sys, json, hashlib
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
LB = 'LABS/'; H = f'{LB}/ink0211'; F = 'LABS/first_painters/'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def outlines():
    M = np.load(f'{LB}/fine/big/FM_clearS.npz'); w = M['win'].astype(str); o = []
    for i in np.flatnonzero([x.split('_')[1] == '0139' for x in w]):
        n, L = cv2.connectedComponents((M['sd'][i] <= 0).astype(np.uint8), connectivity=8); c = np.bincount(L[40:88, 40:88][L[40:88, 40:88] > 0], minlength=n); k = L == int(c.argmax()) if n > 1 and c.any() else None
        if k is not None and k.sum() >= 250: y, x = np.nonzero(k); o.append(k[y.min():y.max() + 1, x.min():x.max() + 1])
    return o
def spots(V, M, O, r, want=40, tries=1500):
    """V (17, h, w) float, M cleared px -> (n, 17) inside minus ring"""
    out = []; h, w = M.shape
    for _ in range(tries):
        k = np.rot90(O[r.integers(len(O))], int(r.integers(4))); k = k[:, ::-1] if r.random() < .5 else k; a, b = k.shape[0] + 34, k.shape[1] + 34
        if a > h or b > w: continue
        y, x = int(r.integers(0, h - a + 1)), int(r.integers(0, w - b + 1)); m = M[y:y + a, x:x + b]
        if m[17:-17, 17:-17][k].mean() < .95: continue
        K = np.zeros((a, b), np.uint8); K[17:-17, 17:-17] = k; d = cv2.distanceTransform(1 - K, cv2.DIST_L2, 5); q = (d > 5) & (d <= 16)
        if (m & q).sum() < .6 * q.sum(): continue
        v = V[:, y:y + a, x:x + b]; out.append(v[:, (K > 0) & m].mean(1) - v[:, q & m].mean(1))
        if len(out) >= want: break
    return np.array(out).reshape(-1, 17)
def w0139():
    import importlib; J = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']; d = f'{F}/data/cgen5/pack'; at = json.load(open(f'{d}/STORES.json'))['stores']; W = {w['win']: w for w in json.load(open(f'{d}/MANIFEST_V5.json'))['windows']}
    for n in sorted(x for x in J['train'] if '_0139_' in x): assert n not in J['test']; g, i = at[n]; t = np.asarray(np.load(f'{d}/t_{g}.npy', mmap_mode='r')[i]); P = np.unpackbits(np.load(f'{d}/pap_{g}.npy', mmap_mode='r')[i], axis=-1).astype(bool); M = P & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8); s = np.s_[288:736, 288:736]; yield n, W[n]['comp'], W[n]['seg'], np.asarray(np.load(f'{d}/sv_{g}.npy', mmap_mode='r')[i][:, 288:736, 288:736], np.float32), M[s]
def wv12():
    t = open(f'{H}/LOCK_NOISE.txt').read(); assert '[the checker' in t and 'PASS' in t and md5f(os.path.abspath(__file__)) in t, 'REFUSED: no PASS on file'
    assert md5f(f'{LB}/lab0211/papy2.py') == 'cadf26b5ccd67554f6b908c2f015d1b5', 'papy2.py changed'; a = sys.argv; sys.argv = ['papy2.py', 'none', 'none']; src = open(f'{LB}/lab0211/papy2.py').read().split('rg = np.random.default_rng(128)')[0]; ns = {}; exec(compile(src, 'papy2_head', 'exec'), ns); sys.argv = a
    for w, pl, V, M in ns['v12'](): yield w, str(pl), str(pl), V, M
def run(tag, gen):
    O = outlines(); R, P, S = [], [], []; prof = []
    for j, (n, pl, sg, V, M) in enumerate(gen):
        o = spots(V, M, O, np.random.default_rng([930300, j])); R.append(o); P += [pl] * len(o); S += [sg] * len(o); prof.append([V[l][M].mean() if M.any() else np.nan for l in range(17)])
    np.savez(f'{H}/out/NOISE_{tag}.npz', r=np.concatenate(R), place=np.array(P), seg=np.array(S), prof=np.array(prof)); print(tag, 'windows', len(R), 'spots', len(P), 'places', len(set(P)))
def summ(tag, B=2000):
    Z = np.load(f'{H}/out/NOISE_{tag}.npz'); r, p = Z['r'], Z['place']; v = r[:, 5:8].mean(1); u, ix = np.unique(p, return_inverse=True); g = np.random.default_rng(930310); L = [np.flatnonzero(ix == i) for i in range(len(u))]; sd = lambda q: float(np.std(v[q], ddof=1)); b = [sd(np.concatenate([L[i] for i in g.integers(0, len(u), len(u))])) for _ in range(B)]; q = np.quantile(b, (.025, .975)); wi = float(np.sqrt(np.mean([v[k].var(ddof=1) for k in L if len(k) > 2]))); con = float(np.nanmedian(np.ptp(Z['prof'][:, 1:12], 1)))
    print(f'{tag}: {len(v)} spots, {len(u)} places | mean {v.mean():+.2f} | spread at layers 5-7: {sd(np.arange(len(v))):.2f} grey [{q[0]:.2f}, {q[1]:.2f}], inside one place {wi:.2f} | 6.0 grey is {6 / sd(np.arange(len(v))):.2f} spreads [{6 / q[1]:.2f}, {6 / q[0]:.2f}] | letters needed {(2.8 * sd(np.arange(len(v))) / 6) ** 2:.0f} | sheet contrast {con:.0f} grey, spread = {sd(np.arange(len(v))) / con:.3f} of it [{q[0] / con:.3f}, {q[1] / con:.3f}] | spread by layer', r.std(0).round(1).tolist()); return sd(np.arange(len(v)))
def test():
    g = np.random.default_rng(1); O = outlines(); print('outlines', len(O), 'median px', int(np.median([k.sum() for k in O])))
    def gen(s):
        for j in range(12): yield f'w{j}', f'p{j // 2}', 's', np.stack([100 + s * cv2.GaussianBlur(g.standard_normal((448, 448)).astype(np.float32), (0, 0), 12.) * 42 for _ in range(17)]), np.ones((448, 448), bool)
    for s in (5., 10.): run('test', gen(s)); summ('test')
if __name__ == '__main__': c = sys.argv[1]; run(c, w0139() if c == '0139' else wv12()) if c in ('0139', 'v12') else test() if c == 'test' else [summ(t) for t in ('0139', 'v12')]
