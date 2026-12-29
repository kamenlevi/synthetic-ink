"""lab inkphys turn_test.py: does the painter's TURN by itself lower the convexity of the SAME outline? (the judge 06:24:54: same outlines before / after, the same turn on real letters as the control.) Masks only, no painter build, no k draw.
turn = dv.transform(K, 0, s = 1, th, d = 0) of dv.py 583b2956, th ~ U[-30, 30] deg (dial SR of c2off, both sides). convexity = diff2's solidity: px of the largest 8-connected piece / area of the hull through px centres.
FRESH outlines: donors = one item per ink_0B component that none of the 1 200 saved v2 views used (POSTHOC_STEPS read those); real = P4B faint letters by crops.real's rule (shape never read by this lane). P4A real letters beside (turn read on them before).
"""
import os, sys, json, csv, hashlib
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '3'
import numpy as np, cv2
from scipy import ndimage as ndi
cv2.setNumThreads(3); LB = 'LABS/'; HERE = f'{LB}/inkphys/turn1221'; sys.path.insert(0, f'{LB}/diverse_v3'); import dv; sys.path.insert(0, 'LABS/first_painters/code/cgen4'); import cg5; PACK = 'LABS/first_painters/data/cgen5/pack'
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); stop = lambda x: sys.exit('STOP: ' + x)
md5f(dv.__file__).startswith('583b2956') and md5f(cg5.__file__) == 'a749a0a0a68289356a1e8add2cdbb106' or stop('dv.py / cg5'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice')
ITEMS = 'DISK/prizes_renders/the painter lab/a3main/ink_0B'; VIEWS = f'{LB}/diverse_v3/out/VIEWS_V3CAL_B_v2c2off.json'; P4 = 'DISK/paris4_places/build/pack'; C = 48; SR = 30.; BAR = .005; Z0 = np.zeros((160, 160), bool)
def sol(K): ys, xs = np.nonzero(K); return float(len(ys) / max(cv2.contourArea(cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))), 1.))
def tile(K): K = K[np.ix_(K.any(1), K.any(0))]; h, w = K.shape; P = Z0.copy(); y, x = (160 - h) // 2, (160 - w) // 2; P[y:y + h, x:x + w] = K; return P
def painter(K, th): return dv.own_comp(dv.transform(K, Z0, 1., th, 0.)[0])
def sdf(K, th):          # beside: the turn on a signed distance field (cubic), cut at 0
    P = np.pad(K, 40).astype(np.uint8); D = lambda m: cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE); f = (D(P) - D(1 - P)).astype(np.float32); f -= .5 * np.sign(f); ys, xs = np.nonzero(P); A = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), th, 1.)
    return dv.own_comp(cv2.warpAffine(f, A, f.shape[::-1], flags=cv2.INTER_CUBIC, borderValue=-50.) > 0)
def gauss(K, th, s=.7):          # beside: blur s px, then the same linear turn and .5 cut
    P = cv2.GaussianBlur(np.pad(K, 40).astype(np.float32), (0, 0), s); ys, xs = np.nonzero(np.pad(K, 40)); return dv.own_comp(cv2.warpAffine(P, cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), th, 1.), P.shape[::-1], flags=cv2.INTER_LINEAR) >= .5)
def donors():
    """the outline the painter stores for an item (outline_unit.stored's rule, 1 200 of 1 200 hashes equal), rebuilt from the 0139 / 0814 teacher map; one item (lowest index) per component not in the saved views, area inside the v2 dials' range, box <= 138 px"""
    I = np.load(f'{ITEMS}/ITEMS3_0B.npz')['items']; used = {v['comp'] for v in json.load(open(VIEWS))['views'] if v['arm'] == 'D'}; e = np.asarray(json.load(open(f'{LB}/inkphys/out/crops/DIALS_B_c2off_DT0.json'))['dials']['SP']['edges'])
    W = [q for q in json.load(open(f'{PACK}/MANIFEST_V5.json'))['windows'] if q['fold'] == 0 and q['part'] == 'train']; ST = json.load(open(f'{PACK}/STORES.json'))['stores']; win = {}; out = []; miss = 0
    for c0 in np.unique(I[:, 2]):
        if c0 in used: continue
        r = I[np.flatnonzero(I[:, 2] == c0)[0]]; w = int(r[3])
        if w not in win:
            q = W[w]; q['sample'] in ('PHerc0139', 'PHerc0814') or stop('donor from another scroll'); sn, ix = ST[q['win']]; t = np.asarray(np.load(f'{PACK}/t_{sn}.npy', mmap_mode='r')[ix]); ink = t >= 128; l, _ = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); dist, (iy, ix_) = ndi.distance_transform_edt(l == 0, return_indices=True); win[w] = (t, l, np.where((t >= 64) & (dist <= 12), l[iy, ix_], 0))
        t, l, hal = win[w]; sl = (slice(r[4], r[4] + 160), slice(r[5], r[5] + 160)); A = None
        for c in np.unique(l[sl])[1:]:
            k = l[sl] == c
            if k.sum() != r[9]: continue
            M = cg5.dil((hal[sl] == c) | k, cg5.R_APPLY)
            if M.sum() == r[10]: A = dv.own_comp(M & (t[sl] >= 128)); break
        if A is None: miss += 1; continue
        ys, xs = np.nonzero(A)
        if e[0] <= np.log(A.sum()) <= e[-1] and max(np.ptp(ys), np.ptp(xs)) < 138: out.append((tile(A), w))
    print('donor components not rebuilt:', miss, flush=True); return [o[0] for o in out], np.array([o[1] for o in out])
def real(half):          # crops.real's rule, masks only (the CT is read for its < 1 % empty test alone)
    st = json.load(open(f'{P4}/STORES.json'))['stores']; sv = np.load(f'{P4}/sv_0.npy', mmap_mode='r'); T = np.load(f'{P4}/t_0.npy', mmap_mode='r'); PP = np.load(f'{P4}/pap_0.npy', mmap_mode='r'); K_, G = [], []
    for wn in sorted({r['win'] for r in csv.DictReader(open(f'{LB}/p4build/PLACES_P4.tsv'), delimiter='\t') if r['half'] == half}):
        i = st[wn][1]; t = np.asarray(T[i]); pap = np.unpackbits(np.asarray(PP[i]), axis=-1).astype(bool)[:, :t.shape[1]]; ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); vz = (np.asarray(sv[i]) == 0).mean(0)
        for c in range(1, n + 1):
            K = (lab == c) & pap
            if K.sum() < 100 or np.median(t[lab == c]) >= 208 or vz[K].mean() >= .01: continue
            ys, xs = np.nonzero(K)
            if ys.min() < C or xs.min() < C or ys.max() >= t.shape[0] - C or xs.max() >= t.shape[1] - C or np.ptp(ys) > 88 or np.ptp(xs) > 88: continue
            K_.append(tile(dv.own_comp(K))); G.append(wn)
    return K_, np.array(G)
def ci(x, g, n=4000, seed=1):
    x = np.asarray(x); u, j = np.unique(g, return_inverse=True); s = np.bincount(j, x); m = np.bincount(j); r = np.random.default_rng(seed).integers(0, len(u), (n, len(u))); b = s[r].sum(1) / m[r].sum(1); se = float(b.std()); return dict(n=len(x), groups=len(u), mean=float(x.mean()), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), se=se, mde80=2.8 * se)
def main(mode):
    S = dict(donor=donors(), real_P4B=real('P4B'), real_P4A=real('P4A')); print({k: (len(v[0]), len(set(v[1].tolist()))) for k, v in S.items()}, flush=True)
    if mode == 'count': return
    f = f'{HERE}/out/TURN_TEST.json'; os.path.exists(f) and stop('exists: one reading'); out = dict(code=md5f(os.path.abspath(__file__)), dv=md5f(dv.__file__)); rng = np.random.default_rng(122101)
    for nm, (K, g) in S.items():
        th = rng.uniform(-SR, SR, len(K)); a = np.array([sol(k) for k in K]); p = np.array([sol(painter(k, t)) for k, t in zip(K, th)]) - a; q = rng.random(len(K)) < .25; o = dict(before=float(a.mean()), turn=ci(p, g), turn0=float(max(abs(sol(painter(k, 0.)) - x) for k, x in zip(K, a))), turn90=float(max(abs(sol(painter(k, 90.)) - x) for k, x in zip(K, a))), turned_quarter=ci(np.where(q, p, 0.), g))
        o['beside_share_lower'] = float((p < 0).mean()); o['beside_by_angle'] = {f'{l}-{h}': float(p[(abs(th) >= l) & (abs(th) < h)].mean()) for l, h in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 30.1)) if ((abs(th) >= l) & (abs(th) < h)).any()}
        for n_, fn in (('sdf', sdf), ('gauss.7', gauss)): o[f'beside_{n_}'] = ci(np.array([sol(fn(k, t)) for k, t in zip(K, th)]) - a, g); o[f'beside_{n_}_no_turn'] = float(np.mean([sol(fn(k, 0.)) - x for k, x in zip(K, a)]))
        o['controls'] = bool(o['turn0'] == 0 and o['turn90'] < 1e-9 and o['turned_quarter']['hi'] < 0); out[nm] = o; print(nm, json.dumps(o, indent=0).replace('\n', ' '), flush=True)
    D, R = out['donor'], out['real_P4B']; c = lambda o: o['turn']['hi'] < 0; out['WORD'] = w = 'NO WORD (control)' if not (D['controls'] and R['controls']) else 'TURN COST SHOWN' if c(D) and c(R) and D['turn']['mean'] <= -BAR and R['turn']['mean'] <= -BAR else 'NO TURN COST OF THIS SIZE' if D['turn']['lo'] > -BAR and R['turn']['lo'] > -BAR else 'NOT SHOWN'; print('WORD', w); json.dump(out, open(f, 'w'), indent=1); print(f, md5f(f))
if __name__ == '__main__': sys.argv[1:] in (['count'], ['read']) or sys.exit(__doc__); main(sys.argv[1])
