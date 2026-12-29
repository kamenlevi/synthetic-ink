"""lab fine ruler.py: measure YOUR paint exactly as real clear ink was measured. Same spots, same bare controls, same regions, same rows as read_clear.py.
YOU PAINT ON: hosts = big/F_clear<side>.npy[i, 1] (uint8 17 x 128 x 128, the near bare spot of patch i). Outline: big/FM_clear<side>.npz 'sd'[i] (distance to the letter's edge in px, <= 0 = ink; 'bad' = px not to use, 'win', 'place', 'tmed'). [i, 0] is the real letter, [i, 2] and [i, 3] two far bare spots.
GIVE BACK: an .npz with idx (n,) and X (n, 17, 128, 128) uint8 painted hosts. Take every patch, or a random share; never a picked one.
    python -I ruler.py measure SIDE my_paint.npz out_prefix [WORKER NW]    -> out_prefix_SIDE_<w>.npz  (about 60 ms CPU a patch, up to 3 workers)
    python -I ruler.py read SIDE out_prefix                                -> table: real (letter - near) against paint (painted - near), on the same patches
gap = real - paint, paired by patch, places redrawn 2 000 x. OK = the gap's interval holds 0. An OK on few patches means little: look at the interval's width. Matching these rows is necessary, not proof of training value.
SIDE RULE (the judge 22:33:44): a dial VALUE for side A may come only from side A's patches, B from B's."""
import sys, glob, os; sys.path.insert(0, 'LABS/fine/code'); av = sys.argv[1:]; sys.argv = sys.argv[:1]
from meas import measure, SDB; import numpy as np, read_clear as R
BIG = 'LABS/fine/big'; box = np.zeros((128, 128), bool); box[32:96, 32:96] = True; BOTH = ('sdmean', 'sdfine', 'sdmid')
def run(side, f, pre, w=0, nw=1):
    M = dict(np.load(f'{BIG}/FM_clear{side}.npz')); sd, bad = M['sd'], M['bad']; A = np.load(f'{BIG}/F_clear{side}.npy', mmap_mode='r'); z = np.load(f); I, X = z['idx'], z['X']; assert X.shape[1:] == (17, 128, 128) and X.dtype == np.uint8 and len(set(I.tolist())) == len(I); O = {}
    for j in range(len(I))[w::nw]:
        i = I[j]; q = np.where(box, sd[i], 999.); far = X[j] != A[i, 1]
        if far[:, sd[i] > 24].any(): O.setdefault('_far', []).append(i)
        for k, v in measure(np.concatenate([np.array(A[i]), X[j:j + 1]]), q <= 0, q, bad[i]).items(): O.setdefault(k, []).append(v)
    n = len(O.pop('_far', [])); np.savez(f'{pre}_{side}_{w}.npz', idx=I[w::nw], place=M['place'][I[w::nw]], **{k: np.stack(v) for k, v in O.items()}); print(side, w, len(I[w::nw]), 'patches; painted beyond 24 px on', n)
def read(side, pre):
    p = [np.load(f) for f in sorted(glob.glob(f'{pre}_{side}_*.npz'))]; Z = {k: np.concatenate([q[k] for q in p]) for k in p[0].files}; P = R.props(Z); B = R.Boot(Z['place']); t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'; L = []
    for k, v in P.items():
        r, d, g = B(v[:, 0] - v[:, 1]), B(v[:, 4] - v[:, 1]), B(v[:, 0] - v[:, 4]); L.append((abs(r[3]), abs(g[0]) / max(float(np.nanstd(v[:, 1])), 1e-9), g[1] <= 0 <= g[2], k, r, d, g))
    for l in range(17):
        f = lambda a: .5 * np.log(Z['fine'][:, a, 0, l] / Z['fine'][:, 1, 0, l]); m = lambda a: Z['mean'][:, a, 0, l] - Z['mean'][:, 1, 0, l]
        if l == 0: print('layer | brightness real | paint | gap || FINE log ratio real | paint | gap')
        print(f'{l:2d} | {t(B(m(0)))} | {t(B(m(4)))} | {t(B(m(0) - m(4)))} || {t(B(f(0)))} | {t(B(f(4)))} | {t(B(f(0) - f(4)))}')
    print(f'\nside {side}, {len(Z["place"])} patches, {len(set(Z["place"]))} places. Rows by size of the gap in sd of single bare spots; * = real itself differs from bare here (|z| >= 3)\nproperty | layers | real | paint | gap | size | verdict')
    for a, s, ok, k, r, d, g in sorted(L, key=lambda o: -o[1]): print(f"{'*' if a >= 3 else ' '} {k[0]:56s} | {k[1]:5s} | {t(r)} | {t(d)} | {t(g)} | {s:.2f} | {'OK' if ok else 'GAP'}")
def test():
    """the real letter handed in as 'paint' must give gap 0 everywhere; the untouched host must give paint 0 everywhere"""
    d = sys.argv[0] and 'LABS/fine/out'; A = np.load(f'{BIG}/F_clearA.npy', mmap_mode='r'); I = np.random.default_rng(893000).choice(len(A), 24, False)
    for nm, arm in (('real', 0), ('host', 1)):
        np.savez(f'{d}/RT_{nm}.npz', idx=I, X=np.array(A[np.sort(I)])[np.argsort(np.argsort(I)), arm]); run('A', f'{d}/RT_{nm}.npz', f'{d}/RTO_{nm}'); z = np.load(f'{d}/RTO_{nm}_A_0.npz'); P = R.props(z); print('PASS' if all(np.allclose(np.nan_to_num(v[:, 4] - v[:, arm]), 0, atol=1e-5) for v in P.values()) else 'FAIL', nm, 'handed in as paint reads as itself in all', len(P), 'rows')
if __name__ == '__main__':
    if av[0] == 'measure': run(av[1], av[2], av[3], *map(int, av[4:6]))
    elif av[0] == 'read': read(av[1], av[2])
    else: test()
