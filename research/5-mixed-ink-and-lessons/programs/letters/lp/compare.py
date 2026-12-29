"""compare.py (lab letters): what does REAL ink look like in PUB's maps (0139's 128 clean windows, taught pieces only, REAL213_PUB51?.npz) against the made lessons (ground.py)? Four counts: ground's grain, edge profile, light per mark, label shift. Cells of 8 px; map values in window spreads."""
import os, sys, glob; os.environ['OMP_NUM_THREADS'] = '1'; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, ground as G; from scipy import ndimage as ndi
def real():
    import json; H = set(json.load(open(f'{G.ME}/out/lp/FAR213.json'))['held']); o = []
    for f in sorted(glob.glob(f'{G.ME}/out/lp/REAL213_PUB51?.npz')):
        z = np.load(f)
        for q in z.files:
            if q[0] == 'z' and int(q[1:]) not in H:
                v = z[q].astype(np.float32); i, b = z['i' + q[1:]] / 255., z['b' + q[1:]] / 255.
                if np.isfinite(v).mean() > .4: a, ok = G.fill(v); o.append((a, ok, i, b))
    return o
def profile(L):
    """L = (normalised map, ink bool, known bool): mean value by distance from the ink's edge (minus = inside), each window's own bare level (6 to 10 cells away) taken off"""
    P = []
    for z, ink, known in L:
        if ink.sum() < 60 or (known & ~ink).sum() < 800: continue
        d = np.where(ink, -ndi.distance_transform_edt(ink) + .5, ndi.distance_transform_edt(~ink) - .5); far = known & (d >= 6) & (d < 12)
        if far.sum() < 100: continue
        P.append([(z[k].mean() - z[far].mean()) if (k := known & (d >= a) & (d < a + 1)).sum() > 15 else np.nan for a in range(-4, 9)])
    return np.nanmean(P, 0), np.nanstd(P, 0), len(P)
def marks(L):
    """light of single marks: mean inside a mark less a ring 2 to 5 cells away, in window spreads -> mean, share below 0, spread over mean, and how alike the light is inside one mark"""
    o = []
    for z, ink, known in L:
        l, n = ndi.label(ink)
        for i, s in enumerate(ndi.find_objects(l), 1):
            s = tuple(slice(max(q.start - 6, 0), q.stop + 6) for q in s); m = l[s] == i
            if m.sum() < 30: continue
            d = ndi.distance_transform_edt(~m); r = known[s] & ~ink[s] & (d > 2) & (d < 6)
            if r.sum() >= 30: o.append((z[s][m].mean() - z[s][r].mean(), z[s][m].std(), z[s][r].std(), m.sum()))
    return np.array(o)
def grain(L):
    """share of a map's swing by wave length, on cells far from ink: swing left after blurs of 1, 2, 4, 8 cells, of the whole"""
    o = []
    for z, far in L:
        if far.sum() < 1500: continue
        q = np.where(far, z - z[far].mean(), 0); w = far.astype(np.float32); s0 = q[far].std(); o.append([s0] + [(cv2.GaussianBlur(q, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), .2))[far].std() / s0 for s in (1, 2, 4, 8)])
    return np.array(o)
def main():
    R = real(); A = [(G.norm(z, ok), i > .5, ok & ((i > .5) | (b > .98))) for z, ok, i, b in R]; ink, bare = G.Ink('teach'), G.Bare('teach'); r = np.random.default_rng(5); print('real windows', len(R), 'with ink', sum(a[1].sum() > 60 for a in A)); M = {}
    for s in (.5, 1, 2): q = [G.make(ink, bare, r, 1, s) for _ in range(150)]; M[s] = [(v[0], v[2] == 1, v[2] < 2) for v in q]
    print('raw log-odds, 1/25/50/75/99 %: real maps far from ink', np.percentile(np.concatenate([z[ok & (b > .98) & (cv2.dilate((i > .02).astype(np.uint8), np.ones((9, 9))) == 0)] for z, ok, i, b in R]), [1, 25, 50, 75, 99]).round(2), '| turned-round ground', np.percentile(np.concatenate([z[ok & ~u] for z, ok, u, _ in bare.W]), [1, 25, 50, 75, 99]).round(2))
    a, b = grain([(z, k & (cv2.dilate(i.astype(np.uint8), np.ones((7, 7))) == 0)) for z, i, k in A]), grain([(G.norm(z, ok), ok & ~u) for z, ok, u, _ in bare.W]); print('grain (swing in window spreads; share left after a blur of 1, 2, 4, 8 cells): real', len(a), a.mean(0).round(2), '| ground', len(b), b.mean(0).round(2))
    print('distance from the ink edge, cells   ', list(range(-4, 9))); p, s, n = profile(A); print(f'real  ({n} windows)', p.round(2)); [print(f'made {k} ', profile(v)[0].round(2)) for k, v in M.items()]
    for t, L in [('real', A)] + [(f'made {k}', v) for k, v in M.items()]: q = marks(L); print(f'{t:9s} marks {len(q)}: light {q[:, 0].mean():.2f}, spread between marks {q[:, 0].std():.2f}, below 0 {np.mean(q[:, 0] < 0):.2f}; swing inside a mark {q[:, 1].mean():.2f}, beside it {q[:, 2].mean():.2f}; size {np.median(q[:, 3]):.0f} cells')
    best = {}
    for y in range(-3, 4):
        for x in range(-3, 4): best[y, x] = np.mean([np.corrcoef(np.roll(z, (y, x), (0, 1))[k & (i | ~i)], i[k])[0, 1] for z, i, k in A if i.sum() > 60])
    q = sorted(best, key=best.get)[::-1][:3]; print('the map fits the labels best when moved by (cells down, right)', [(k, round(best[k], 3)) for k in q], 'unmoved', round(best[0, 0], 3)); print('PART DONE compare')
if __name__ == '__main__': main()
