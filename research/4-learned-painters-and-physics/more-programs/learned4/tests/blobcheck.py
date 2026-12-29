"""lab learned4 blobcheck.py FOLDER: is any laid stroke out of a patch of joined ink over 60,000 px? Counted afresh on the PUBLIC label maps of 0139's further windows (part213/<window>.npz t), joined at >= 128 (the second column, >= 1, says nothing: 100 = unknown in these maps joins everything), corners counting as joined, at the middle of every used mark moved back by the window's own shift; the old cuts by marks_l.py's way with corners joined."""
import sys, json, numpy as np; from scipy import ndimage as ndi; H = 'LABS/'; D = sys.argv[1]; A = np.load(H + '/ink139/big/META.npz'); B = np.load('DISK/LAB_LEARNED4/N139/META.npz'); n0 = len(A['win']); L = np.load(D + '/letters.npy'); q = np.unique(L[:, 2]); S = np.ones((3, 3)); P = 'LABS/first_painters/data/cgen5/pack'; st = json.load(open(P + '/STORES.json'))['stores']
def look(t, pts):
    out = []
    for th in (128, 1):
        lab, n = ndi.label(t >= th, S); c = np.bincount(lab.ravel()); c[0] = 0; row = []
        for y, x in pts: w = lab[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]; row.append(int(c[w].max()) if w.size else 0)
        out.append(row)
    return np.array(out).T
R = {}
for w in np.unique(B['win'][q[q >= n0] - n0]):
    k = [i for i in q if i >= n0 and B['win'][i - n0] == w]; nm = str(w)[8:]; mv = np.load(f'DISK/LAB_LEARNED4/N139/w/{nm}.npz')['move']; t = np.load(f'DISK/prizes_renders/FOOD/part213/{nm}.npz')['t']; t = t if t.max() > 1 else t * 255
    best = None
    for sg in (1, -1):
        r = look(t, [tuple(int(v) for v in np.array(B['yx'][i - n0][0]) + sg * np.array(mv)) for i in k]); hit = (r[:, 0] > 0).sum()
        if best is None or hit > best[0]: best = (hit, r)
    for i, r in zip(k, best[1]): R[i] = (r[0], r[1], int(B['area'][i - n0]))
for w in np.unique(A['win'][q[q < n0]]):
    k = [i for i in q if i < n0 and A['win'][i] == w]; i0, r0 = st[str(w)]; t = np.asarray(np.load(f'{P}/t_{i0}.npy', mmap_mode='r')[r0]); r = look(t, [tuple(A['yx'][i][0]) for i in k])
    for i, v in zip(k, r): R[i] = (v[0], v[1], -1)
Q = np.array([R[i] for i in q]); new = Q[:, 2] >= 0; print('used cuts', len(q), '| new', int(new.sum()), 'old', int((~new).sum()), '| middle not on ink', int((Q[:, 0] == 0).sum())); print('joined at 128: largest', Q[:, 0].max(), 'over 60,000:', int((Q[:, 0] > 60000).sum()), '| joined at 1: largest', Q[:, 1].max(), 'over 60,000:', int((Q[:, 1] > 60000).sum())); d = Q[new]; print('new: my stored size against joined at 128, ratio 5/50/95 %', np.percentile(d[:, 2] / np.maximum(d[:, 0], 1), [5, 50, 95]).round(3).tolist())
b = q[(Q[:, :2] > 60000).any(1)]; print('marks to look at:', [(int(i), Q[list(q).index(i)].tolist()) for i in b][:20], 'laid strokes from them', int(np.isin(L[:, 2], b).sum()), 'pairs', len(set(L[np.isin(L[:, 2], b), 0].tolist())))
