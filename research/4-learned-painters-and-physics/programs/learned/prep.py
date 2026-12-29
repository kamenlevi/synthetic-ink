"""lab learned prep.py: crops for the learned painter. Real faint training-side letters + 2 bare sites each (same outline, same window).

GUARD 1: a window is used only if DONORS_<side>.tsv lists it, PLACES_P4.tsv puts it in the side's training half, and md5(place + 'V4FIT') is even; anything else stops the run."""
import os, sys, csv, json, hashlib, resource
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; from scipy import ndimage as ndi
cv2.setNumThreads(1); C = 48; REACH = 11; KSEED = 850000
L = 'LABS/'; KITS = 'LABS/first_painters/data/teach/paris4/kits'
SIDE = {'A': ('kit_P4A', 'P4B'), 'B': ('kit_P4B', 'P4A')}
even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
def stop(m): sys.exit('REFUSED: ' + m)
def sdist(K):
    """signed distance to the outline, px: > 0 outside, < 0 inside"""
    K = K.astype(np.uint8); o = cv2.distanceTransform(1 - K, cv2.DIST_L2, cv2.DIST_MASK_PRECISE); i = cv2.distanceTransform(np.pad(K, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; return o - i
def donors(side):
    R = list(csv.DictReader(open(f'{L}/loop_r4/DONORS_{side}.tsv'), delimiter='\t')); PL = {r['win']: r for r in csv.DictReader(open(f'{L}/p4build/PLACES_P4.tsv'), delimiter='\t')}; half = SIDE[side][1]
    for r in R:
        q = PL.get(r['window']) or stop(f"{r['window']} is not in PLACES_P4"); q['half'] == half or stop(f"{r['window']} is not in {half}"); q['place'] == r['place'] and even(r['place']) or stop(f"{r['window']}: odd or wrong place")
    return R
def main(side, out):
    R = donors(side); kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; W = {q['win']: q for q in json.load(open(f'{kit}/MANIFEST_V5.json'))['windows']}
    sv, T, PB = (np.load(f'{kit}/{n}_0.npy', mmap_mode='r') for n in ('sv', 't', 'pap')); by = {}
    for r in R: by.setdefault(r['window'], []).append(r)
    set(by) <= set(W) or stop('a donor window is not in the kit'); f = f'{out}/X_{side}.npy'; os.path.exists(f) and stop(f'{f} exists')
    X = np.lib.format.open_memmap(f + '.tmp', 'w+', np.uint8, (len(R), 3, 17, 2 * C, 2 * C)); Ks, Hs, OK, meta, st_ = [], [], [], [], []; drop = dict(edge_or_big=0, no_bare=0, empty=0); n = 0
    for wi, w in enumerate(sorted(by)):
        W[w].get('mask') and stop(f'{w} has masked strips'); i = st[w][1]; v = np.array(sv[i]); t = np.array(T[i]); P = np.unpackbits(np.array(PB[i]), axis=-1).astype(bool)[:, :t.shape[1]]
        a, m, b = np.percentile(v[:, ::8, ::8][:, P[::8, ::8]], [25, 50, 75]); lab, _ = ndi.label((t >= 128) & P); vz = (v == 0).mean(0); soft = t >= 64; free = ~soft & P & (vz < .5); H, WW = t.shape
        for r in by[w]:
            c = lab[int(r['y']), int(r['x'])]; k = lab == c; c > 0 and int(k.sum()) == int(r['area']) or stop(f'{w}: donor letter not found again')
            ys, xs = np.nonzero(k); cy, cx = (ys.min() + ys.max() + 1) // 2, (xs.min() + xs.max() + 1) // 2
            if np.ptp(ys) > 2 * C - 12 or np.ptp(xs) > 2 * C - 12 or cy < C or cx < C or cy + C > H or cx + C > WW: drop['edge_or_big'] += 1; continue
            if vz[k].mean() >= .01: drop['empty'] += 1; continue
            s0 = (slice(cy - C, cy + C), slice(cx - C, cx + C)); K = k[s0]; near = sdist(K) <= REACH; other = ndi.binary_dilation((lab[s0] > 0) & ~K, iterations=3)
            g = np.random.default_rng([KSEED, n, wi, int(r['area'])]); used = []; ker = near.astype(np.uint8)
            for _ in range(4000):          # a bare site: K + 11 px wholly free, 24 px or more from the letter's own centre box, the two sites 24 px apart
                y, x = int(g.integers(C, H - C + 1)), int(g.integers(C, WW - C + 1))
                if any(max(abs(y - q), abs(x - p)) < 24 for q, p in used + [(cy, cx)]): continue
                if free[y - C:y + C, x - C:x + C][near].all(): used.append((y, x))
                if len(used) == 2: break
            if len(used) < 2: drop['no_bare'] += 1; continue
            sl = [s0] + [(slice(y - C, y + C), slice(x - C, x + C)) for y, x in used]
            for j, q in enumerate(sl): X[n, j] = v[(slice(None),) + q]
            hide = np.stack([soft[q] | ~P[q] for q in sl]); Ks.append(K); Hs.append(hide); OK.append(near & P[s0] & ~other); meta.append((w, r['place'], int(r['area']), [(cy, cx)] + used)); st_.append((m, max(b - a, 1))); n += 1
    X.flush(); del X
    if n < len(R):          # shrink without loading: copy row by row
        A = np.load(f + '.tmp', mmap_mode='r'); B = np.lib.format.open_memmap(f + '.tmp2', 'w+', np.uint8, (n,) + A.shape[1:])
        for q in range(n): B[q] = A[q]
        B.flush(); del A, B; os.remove(f + '.tmp'); os.rename(f + '.tmp2', f)
    else: os.rename(f + '.tmp', f)
    np.savez_compressed(f'{out}/M_{side}.npz', K=np.stack(Ks), hide=np.stack(Hs), ok=np.stack(OK), st=np.array(st_, np.float32), win=np.array([m[0] for m in meta]), place=np.array([m[1] for m in meta]), area=np.array([m[2] for m in meta]), yx=np.array([m[3] for m in meta]))
    wins = sorted({m[0] for m in meta}); pl = {m[0]: m[1] for m in meta}; open(f'{out}/../LIST_939{side}.tsv', 'w').write('window\tplace\thalf\tside\n' + ''.join(f'{w}\t{pl[w]}\t{SIDE[side][1]}\t{side}\n' for w in wins))
    print('side', side, 'listed', len(R), 'used', n, 'windows', len(wins), 'places', len(set(pl.values())), 'dropped', drop, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
if __name__ == '__main__': main(*sys.argv[1:3])
