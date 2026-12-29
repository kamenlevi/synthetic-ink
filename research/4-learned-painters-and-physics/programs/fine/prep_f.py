"""lab fine prep_f.py: crops of real training-side letters + 3 bare spots of the same outline in the same window (near, far 1, far 2). Data guard = lab learned's prep.donors (listed donor, right half, even place).
"""
import os, sys, json, resource
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, 'LABS/learned/code'); import prep as P; from prep import sdist, donors, stop, KITS, SIDE
import numpy as np, cv2; from scipy import ndimage as ndi
cv2.setNumThreads(1); C = 64; REACH = 11; OUT = 'LABS/fine/big'
def rows(f):
    """one row at a time by plain reads: no mapped file pages, so memory stays small"""
    A = np.load(f, mmap_mode='r'); off, sh, dt = A.offset, A.shape[1:], A.dtype; del A; n = int(np.prod(sh)); return lambda i: np.fromfile(f, dt, n, offset=off + i * n * dt.itemsize).reshape(sh)
def pack(b, shape):
    """raw bytes -> .npy, copied in 16 MB pieces"""
    assert os.path.getsize(b + '.bin') == int(np.prod(shape))
    with open(b + '.tmp', 'wb') as o, open(b + '.bin', 'rb') as f:
        np.lib.format.write_array_header_1_0(o, dict(descr='|u1', fortran_order=False, shape=shape))
        while (q := f.read(1 << 24)): o.write(q)
    os.replace(b + '.tmp', b + '.npy'); os.remove(b + '.bin')
def main(side):
    R = donors(side); kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; W = {q['win']: q for q in json.load(open(f'{kit}/MANIFEST_V5.json'))['windows']}
    sv, T, PB = (rows(f'{kit}/{n}_0.npy') for n in ('sv', 't', 'pap')); raw = open(f'{OUT}/F_{side}.bin', 'wb'); by = {}
    for r in R: by.setdefault(r['window'], []).append(r)
    set(by) <= set(W) or stop('a donor window is not in the kit'); Ks, Hs, OT, TT, meta, st_, prof = [], [], [], [], [], [], {}; drop = dict(edge_or_big=0, no_bare=0, empty=0); n = 0
    for wi, w in enumerate(sorted(by)):
        W[w].get('mask') and stop(f'{w} has masked strips'); i = st[w][1]; v = sv(i); t = T(i); Pp = np.unpackbits(PB(i), axis=-1).astype(bool)[:, :t.shape[1]]
        a, m, b = np.percentile(v[:, ::8, ::8][:, Pp[::8, ::8]], [25, 50, 75]); lab, _ = ndi.label((t >= 128) & Pp); vz = (v == 0).mean(0); soft = t >= 64; free = ~soft & Pp & (vz < .5); H, WW = t.shape; prof[w] = v[:, free].mean(1) if free.any() else np.full(17, np.nan)
        for r in by[w]:
            c = lab[int(r['y']), int(r['x'])]; k = lab == c; c > 0 and int(k.sum()) == int(r['area']) or stop(f'{w}: donor letter not found again')
            ys, xs = np.nonzero(k); cy, cx = (ys.min() + ys.max() + 1) // 2, (xs.min() + xs.max() + 1) // 2
            if np.ptp(ys) > 2 * C - 24 or np.ptp(xs) > 2 * C - 24 or cy < C or cx < C or cy + C > H or cx + C > WW: drop['edge_or_big'] += 1; continue
            if vz[k].mean() >= .01: drop['empty'] += 1; continue
            s0 = (slice(cy - C, cy + C), slice(cx - C, cx + C)); K = k[s0]; near = sdist(K) <= REACH; other = ndi.binary_dilation((lab[s0] > 0) & ~K, iterations=3)
            g = np.random.default_rng([890000, n, wi, int(r['area'])]); ker = near.astype(np.uint8)
            F = cv2.erode(free.astype(np.uint8), ker, anchor=(C, C), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool); F[:C] = 0; F[H - C + 1:] = 0; F[:, :C] = 0; F[:, WW - C + 1:] = 0
            q = np.argwhere(F); d = np.maximum(abs(q[:, 0] - cy), abs(q[:, 1] - cx)); q, d = q[d >= 24], d[d >= 24]
            if not len(q): drop['no_bare'] += 1; continue
            used = [tuple(q[np.argmin(d + g.random(len(d)))])]
            for _ in range(2):
                e = np.min([np.maximum(abs(q[:, 0] - y), abs(q[:, 1] - x)) for y, x in used], 0); o = np.flatnonzero(e >= 32)
                if not len(o): break
                used.append(tuple(q[g.choice(o)]))
            if len(used) < 3: drop['no_bare'] += 1; continue
            sl = [s0] + [(slice(y - C, y + C), slice(x - C, x + C)) for y, x in used]; assert all(free[z][near].all() for z in sl[1:])
            raw.write(np.stack([v[(slice(None),) + z] for z in sl]).tobytes()); Ks.append(K); Hs.append(np.stack([soft[z] | ~Pp[z] for z in sl])); OT.append(other); TT.append(t[s0]); meta.append((w, r['place'], int(r['area']), float(np.median(t[k])), [(cy, cx)] + [tuple(int(z) for z in u) for u in used])); st_.append((m, max(b - a, 1))); n += 1
    raw.close(); pack(f'{OUT}/F_{side}', (n, 4, 17, 2 * C, 2 * C)); wins = np.array([m[0] for m in meta])
    np.savez_compressed(f'{OUT}/FM_{side}.npz', K=np.stack(Ks), hide=np.stack(Hs), other=np.stack(OT), t=np.stack(TT), st=np.array(st_, np.float32), win=wins, place=np.array([m[1] for m in meta]), area=np.array([m[2] for m in meta]), tmed=np.array([m[3] for m in meta]), yx=np.array([m[4] for m in meta]), prof=np.stack([prof[w] for w in wins]))
    print('side', side, 'listed', len(R), 'used', n, 'windows', len(set(wins)), 'places', len(set(m[1] for m in meta)), 'dropped', drop, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), 'near dist median', np.median([max(abs(m[4][1][0] - m[4][0][0]), abs(m[4][1][1] - m[4][0][1])) for m in meta]))
if __name__ == '__main__': main(sys.argv[1])
