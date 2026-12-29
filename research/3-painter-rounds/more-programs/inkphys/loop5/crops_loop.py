"""lab inkphys loop/crops_loop.py: same-code crops of real faint letters and painted letters, one half at a time. Changes against crops.py 40b4cdd4: a painted letter is put back into its whole host window, so no crop has padding; both sides
use the same rules for papyrus, teacher ink, margin, size and empty CT; 'bare' and 'other' come from the same teacher map on both sides.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from scipy import ndimage as ndi
import cv2
def cut(v, y, x): return v[..., y - C:y + C, x - C:x + C]
def own(K): nc, cc, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); return cc == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if nc > 2 else K.astype(bool)
def fits(K, vz):          # the shared admission rule
    ys, xs = np.nonzero(K); H, W = K.shape
    if len(ys) < 100 or np.ptp(ys) > 88 or np.ptp(xs) > 88 or ys.min() < C or xs.min() < C or ys.max() >= H - C or xs.max() >= W - C or vz[K].mean() >= .01: return None
    y, x = int(round(ys.mean())), int(round(xs.mean())); return (y, x)
def save(out, D): D = {k: np.array(v) for k, v in D.items()}; np.savez(out, **D); print(len(D['X']), 'crops', len(set(D['win'].tolist())), 'windows', len(set(D['place'].tolist())), 'places ->', out, md5f(out), flush=True)
def real(half, which, out):
    allow_final(which); T = table(); P = Pack(); D = {k: [] for k in ('X', 'K', 'bare', 'other', 'win', 'place')}; left = 0
    for w in sorted(x for x, r in T.items() if r[0] == half):
        if T[w][2] != which: left += 1; continue
        v, t, pap = P.win(w); ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); vz = (v == 0).mean(0); bare = (t < 64) & pap
        for c in range(1, n + 1):
            K = (lab == c) & pap
            if K.sum() < 100 or np.median(t[lab == c]) >= 208: continue
            q = fits(K, vz)
            if q is None: continue
            o = ndi.binary_dilation((lab > 0) & (lab != c), iterations=3)
            for k, a in (('X', cut(v, *q)), ('K', cut(own(K), *q)), ('bare', cut(bare, *q)), ('other', cut(o, *q)), ('win', w), ('place', T[w][1])): D[k].append(np.array(a) if k in ('X', 'K', 'bare', 'other') else a)
    print('windows of the other set, not opened:', left); save(out, D)
def paint(half, which, ver, k0, k1, out):
    allow_final(which); V = json.load(open(ver)); side = SIDE[half]; T = table(); md5f(V['dir'] + '/dv.py') == V['dv_md5'] and md5f(V['dials'][side]) == V['dials_md5'][side] or stop('version md5')
    sys.path.insert(0, V['dir']); a = sys.argv; sys.argv = [a[0]]; import dv, dv_measure as DM; sys.argv = a; os.path.dirname(os.path.abspath(dv.__file__)) == os.path.realpath(V['dir']) or stop('wrong dv.py imported')
    P = DM.Painter(side, V['dials'][side]); P.set('D'); Q = Pack(); D = {k: [] for k in ('X', 'K', 'bare', 'other', 'win', 'place', 'k', 'pair', 'view', 'comp', 'tr')}; n = dict(wrong_half=0, other_set=0, refused=0); cache = {}
    for k in range(k0, k1):
        for i in (0, 1):
            e = P.pair(k, i); w = str(e['w']); r = T.get(w)
            if r is None or r[0] != half: n['wrong_half'] += 1; continue
            if r[2] != which: n['other_set'] += 1; continue
            if w not in cache:
                if len(cache) > 40: cache.pop(next(iter(cache)))
                v, t, pap = Q.win(w); ink = t >= 128; cache[w] = (v, ndi.binary_dilation(ndi.binary_closing(ink, iterations=3) & ink, iterations=3), (t < 64) & pap, pap)
            v, tink, tb, pap = cache[w]; ty, tx = e['tyx']; sl = (slice(ty, ty + 160), slice(tx, tx + 160)); np.array_equal(v[(slice(None),) + sl], np.asarray(e['B'])) or stop(f'host tile differs {k} {i}'); ea, eb = (np.asarray(e[q], bool) for q in ('ea', 'eb'))
            full = lambda m: (lambda z: (z.__setitem__(sl, m), z)[1])(np.zeros(v.shape[1:], bool))
            for vw, K, u in (('a', e['Ka'], e['ua']), ('b', e['Kb'], e['ub'])):
                K = np.asarray(K, bool); W = v.copy(); W[(slice(None),) + sl] = u; Ko = full(own(K)); q = fits(Ko & pap, (W == 0).mean(0)) if (s_ := {'a': e['s'], 'b': e['sb']}[vw]) is not None and s_ >= 0 else None
                if q is None: n['refused'] += 1; continue
                near = full(ndi.binary_dilation(K, iterations=3)); nb = np.zeros_like(ea); [np.logical_or(nb, np.asarray(q[0], bool), out=nb) for q in e['NB']]; o = (tink | full(ndi.binary_dilation((K & ~own(K)) | nb, iterations=3))) & ~full(own(K)); n['with_painted_neighbour'] = n.get('with_painted_neighbour', 0) + bool(nb.any()); d = e['dv']          # revision 5: the pair's second letter is not painted in this view, so its place is bare papyrus here, not 'other ink'; the painted neighbours (NB) ARE ink in this view and are masked, as real neighbours are
                for key, a in (('X', cut(W, *q)), ('K', cut(Ko, *q)), ('bare', cut(tb & ~near, *q)), ('other', cut(o, *q)), ('win', w), ('place', r[1]), ('k', k), ('pair', i), ('view', vw), ('comp', int(P.comp[d['ia'] if vw == 'a' else d['jb']])), ('tr', d['tra'] if vw == 'a' else d['trb'])): D[key].append(np.array(a) if key in ('X', 'K', 'bare', 'other') else a)
        if k % 100 == 99: print('k', k, len(D['X']), n, flush=True)
    print(n); save(out, D)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; os.path.exists(a[-1]) and stop('exists: ' + a[-1]); real(*a[1:]) if a[0] == 'real' else paint(a[1], a[2], a[3], int(a[4]), int(a[5]), a[6])
