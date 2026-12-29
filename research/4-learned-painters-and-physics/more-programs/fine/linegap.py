"""lab fine linegap.py: teacher map only, no CT. (1) every faint letter of FM_<side>: on a text LINE / in a true GAP / unknown, by LEARNED2's lines2.py rule (fc77ee30: the line pattern comes from the window's other half).
"""
import sys, json, csv; sys.path.insert(0, 'LABS/fine/code'); from prep_f import *
side = sys.argv[1]; R = donors(side); pl = {r['window']: r['place'] for r in R}; kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; T = rows(f'{kit}/t_0.npy'); PB = rows(f'{kit}/pap_0.npy'); M = np.load(f'{OUT}/FM_{side}.npz'); k33 = np.ones(33) / 33; tag = np.full(len(M['win']), 'unknown', '<U7'); out = []
def runs(b): e = np.diff(np.r_[0, b.astype(int), 0]); return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))
for w in sorted(pl):
    t = T(st[w][1]); pap = np.unpackbits(PB(st[w][1]), axis=-1).astype(bool)[:, :t.shape[1]]; mk = t >= 128; W = t.shape[1]; hs = W // 2; where = np.zeros(t.shape, np.uint8)
    for a, b in ((slice(0, hs - 64), slice(hs + 64, W)), (slice(hs + 64, W), slice(0, hs - 64))):
        d = np.convolve(np.pad(mk[:, a].mean(1), 16, mode='edge'), k33, 'valid'); L = [q for q in runs(d >= .25) if q[1] - q[0] >= 24]
        for q in L: where[q[0]:q[1], b] = 1
        for (y0, y1), (z0, z1) in zip(L[:-1], L[1:]):
            g_ = runs(d[y1:z0] <= .01)
            if g_ and 64 <= z0 - y1 <= 480:
                u, v = max(g_, key=lambda r: r[1] - r[0])
                if v - u >= 64: where[y1 + max(u, 32):min(y1 + v, z0 - 32), b] = 2
    nm = ('unknown', 'line', 'gap')
    for i in np.flatnonzero(M['win'] == w): tag[i] = nm[where[tuple(M['yx'][i, 0])]]
    lab, n = ndi.label(mk & pap); ar = np.bincount(lab.ravel(), minlength=n + 1); ids = [c for c in np.flatnonzero(ar >= 120) if c]
    if not ids: continue
    med = ndi.median(t, lab, ids); box = ndi.find_objects(lab)
    for c, m in zip(ids, med):
        if m >= 208: s = box[c - 1]; q = np.argwhere(lab[s] == c); y, x = q[len(q) // 2] + [s[0].start, s[1].start]; out.append((w, pl[w], int(ar[c]), int(y), int(x), int(m), nm[where[y, x]]))
np.save(f'{OUT}/LINEGAP_{side}.npy', tag); f = f'LABS/fine/CLEAR_LIST_{side}.tsv'; open(f, 'w').write('window\tplace\tarea\ty\tx\tt_median\tline_or_gap\n' + ''.join('\t'.join(map(str, r)) + '\n' for r in out)); A = np.array([r[2] for r in out])
print(side, 'faint letters', {k: int((tag == k).sum()) for k in nm}, 'places', {k: len(set(M['place'][tag == k])) for k in nm}, '| clear', len(out), 'windows', len({r[0] for r in out}), 'places', len({r[1] for r in out}), 'median area', int(np.median(A)), {k: sum(r[6] == k for r in out) for k in nm}, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
