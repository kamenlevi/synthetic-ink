"""Second, different check of shared papyrus between two TRAIN segment pairs (A-B only; no DEV / reserve image opened): take my own windows' blank + ink CT patches; map window pixels to 3-D through tifxyz, find pixels of segment 2 at the same 3-D place, and correlate the CT (layer 14) there. Same papyrus -> high correlation; neighbouring wraps -> about 0."""
import sys, json, io; sys.path.insert(0, 'LABS/TUNERS/code'); src = open('LABS/TUNERS/code/overlap500.py').read().split("def get(s):")[0]; exec(src); from common import windows; from scipy import ndimage as ndi
J = json.load(open(f'{R}/data/OVERLAP_0500P2.json')); PATH = dict(zip(J['segs'], J['path'])); W = windows(); W = {n: w for n, w in W.items() if w['seg'] in PATH}; XY = {}
def grid(s):
    if s not in XY: XY[s] = np.stack([tifffile.imread(io.BytesIO(dl(HOST + PATH[s] + c + '.tif'))) for c in 'xyz'], -1).astype('f4')
    return XY[s]
def pts(n):
    w = W[n]; X = grid(w['seg']); H, Wd = [int(q) for q in w.get('shape', (0, 0))][-2:] if 'shape' in w else (None, None); za = json.loads(dl(HOST + w['sv'].rstrip('/') + '/0/.zarray'))['shape']; fy, fx = (za[1]) / X.shape[0], za[2] / X.shape[1]
    yy, xx = np.mgrid[0:1024:4, 0:1024:4]; cy, cx = (yy + w['y0'] + .5) / fy - .5, (xx + w['x0'] + .5) / fx - .5; P = np.stack([ndi.map_coordinates(X[..., k], [cy, cx], order=1, mode='nearest') for k in range(3)], -1); bad = ndi.map_coordinates((X <= 0).any(-1).astype('f4'), [cy, cx], order=1, mode='nearest') > 0; P[bad] = np.nan; return P, yy, xx, (round(fy, 3), round(fx, 3))
S = np.array(J['ov']); sg = J['segs']; ro = J['role']; res = []
pairs = sorted([(S[i, j], sg[i], sg[j]) for i in range(len(sg)) for j in range(len(sg)) if ro[i] == 'A' and ro[j] == 'B' and S[i, j] >= .05], reverse=True)
C_ = {n: pts(n) for n in W}; im = lambda n: ndi.gaussian_filter(np.load(W[n]['dir'] + '/sv.npy', mmap_mode='r')[13:16].astype('f4').mean(0), 1.)
for o, a, b in pairs:
    for n in [k for k in W if W[k]['seg'] == a]:
        P = C_[n][0]; v = np.isfinite(P).all(-1); t = cKDTree(P[v])
        for m in [k for k in W if W[k]['seg'] == b]:
            Q, yy, xx, _ = C_[m]; u = np.isfinite(Q).all(-1)
            if u.sum() < 100 or v.sum() < 100: continue
            d, i = t.query(Q[u], distance_upper_bound=4.); h = np.isfinite(d)
            if h.sum() < 2000: continue
            ia, ib = im(n), im(m); ya, xa = C_[n][1][v][i[h]], C_[n][2][v][i[h]]; c = np.corrcoef(ia[ya, xa], ib[yy[u][h], xx[u][h]])[0, 1]; r = np.random.default_rng(0).permutation(h.sum()); res.append(c); print(f'{a}(A) {b}(B) seg overlap {o:.2f} | {n[-3:]} {m[-3:]} shared px share of B window {h.mean():.2f} CT corr {c:.2f} shuffled {np.corrcoef(ia[ya, xa][r], ib[yy[u][h], xx[u][h]])[0, 1]:.2f}', flush=True)
print('window pairs sharing papyrus', len(res), 'median CT corr', np.median(res) if res else None, 'scale', {C_[n][3] for n in W})
