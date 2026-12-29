"""relist_p4.py read | page | write (lab million, 22 Dec): longer letter list for Lector's pool 'half' (pack1 part 1, the 180 windows of half P4A that kit_P4B holds). RULE = lab real3's relist.py, fixed before any number: a piece = joined ink of the pack's label b1, cut by a 192 px grid, 72 px rim off; a letter piece if it holds 1,000 ink px or more and its joined mark 60,000 or less; windows under 500 inner ink px or 5,000 bare px stay out; strength = middle of the raw map over the piece, cuts 208 and 226. Pieces out of joined marks over 60,000 px are counted apart ('big') and NOT added.
No new label: every added px is ink in b1 already. The raw map (kit_P4B, t_0.npy) serves for the strength alone.
CHECK that can fail: Paris 4's ink shows in the strength of the fine pattern (3 to 7 px), not in brightness (big_p4.py). So for old pieces, added pieces, and the SAME SHAPES laid on bare papyrus of the same window: swing against the bare papyrus 8 to 80 px beside, %, and grey, by five depths; spread by redrawing windows.
write -> half/m0.npz beside this program (T9 stands under its floor), keys w0_ e0_ q0_ (food3g.py's word 'letters'), old pieces first, same order."""
import os, sys, json; os.environ['OMP_NUM_THREADS'] = '1'; import numpy as np, cv2, hashlib; from scipy import ndimage as ndi; cv2.setNumThreads(1)
P = 'DISK/Prizes/freegpu/pack1'; KIT = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; H = os.path.dirname(os.path.abspath(__file__)); G = [(0, 4), (4, 8), (8, 11), (11, 14), (14, 17)]; W = 1024
m = np.load(f'{P}/m0.npz'); KEY = {int(k[2:]): v for k, v in json.load(open('DISK/Prizes/freegpu/pack1_KEY.json'))['names'].items() if k.startswith('1:')}
def read():
    ST = json.load(open(f'{KIT}/STORES.json'))['stores']; allowed = set(open('LABS/million/out/ALL180.txt').read().split()); n = len(KEY); assert n == 180 and set(KEY.values()) == allowed, 'other windows than the 180'; old = {}; r = np.random.default_rng(5); R, Q = [], []; same = 0; cell = (np.arange(W)[:, None] // 192) * 1000 + np.arange(W)[None] // 192; inn = np.zeros((W, W), bool); inn[72:-72, 72:-72] = True
    for c in range(3):
        q, e = m[f'q1_{c}'], m[f'e1_{c}']; [old.setdefault(int(w), []).append(q[e[j]:e[j + 1]]) for j, w in enumerate(m[f'w1_{c}'])]
    for i in range(n):
        if i % 8 == 0: V = np.load(f'{P}/v1.npy', mmap_mode='r'); B = np.load(f'{P}/b1.npy', mmap_mode='r'); t_ = np.load(f'{KIT}/t_0.npy', mmap_mode='r')
        x = np.array(B[i]); t = x == 1; ink = t & inn
        if ink.sum() < 500 or ((x == 0) & inn).sum() < 5000: continue
        T = np.array(t_[ST[KEY[i]][1]]); assert T[t].min() >= 128, f'row {i}: ink of the pack lies under 128 in the raw map'; same += 1; v = np.array(V[i]); v = v.transpose(2, 0, 1) if v.shape[-1] == 17 else v
        M = [v[a:b].mean(0, dtype=np.float32) for a, b in G]; S = [np.abs(cv2.GaussianBlur(f, (0, 0), 1.) - cv2.GaussianBlur(f, (0, 0), 2.5)) for f in (v[(a + b) // 2].astype(np.float32) for a, b in G)]; X = np.stack(M + S); L = cv2.connectedComponents(t.astype(np.uint8), connectivity=8)[1]; big = np.bincount(L.ravel()); lab, _ = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); u = np.where(ink, lab.astype(np.int64) * 1000000 + cell, 0).ravel(); z = np.zeros(W * W, bool); [z.__setitem__(q, True) for q in old.get(i, [])]; far = cv2.distanceTransform((x != 1).astype(np.uint8), cv2.DIST_L2, 5); ok = (x == 0) & (far >= 8); ii = np.flatnonzero(ink); ii = ii[np.argsort(u[ii], kind='stable')]
        def con(y, c, w=None):
            y0, y1, c0, c1 = max(0, y.min() - 80), y.max() + 81, max(0, c.min() - 80), c.max() + 81; K = np.ones((min(y1, W) - y0, min(c1, W) - c0), np.uint8); K[y - y0, c - c0] = 0; d = cv2.distanceTransform(K, cv2.DIST_L2, 5); rg = (d <= 80) & (d >= 8) & ok[y0:y1, c0:c1]
            if rg.sum() < 2000: return np.full(10, np.nan)
            a, b = X[:, y, c].mean(1), X[:, y0:y1, c0:c1][:, rg].mean(1); return np.r_[a[:5] - b[:5], 100 * (a[5:] / b[5:] - 1)]
        for q in np.split(ii, np.flatnonzero(np.diff(u[ii])) + 1):
            j = int(big[L.ravel()[q]].max())
            if len(q) < 1000: continue
            y, c = np.divmod(q, W); ct = np.full(10, np.nan)
            for _ in range(60):
                a, e_ = y + int(r.integers(-y.min(), W - y.max())), c + int(r.integers(-c.min(), W - c.max()))
                if ok[a, e_].all(): ct = con(a, e_); break
            R.append((i, len(q), j, float(np.median(T.ravel()[q])), z[q].mean() > .5, *con(y, c), *ct)); Q.append(q.astype(np.int32))
        if i % 30 == 0: print(i, len(R), flush=True)
    np.savez(f'{H}/HALF.npz', R=np.array(R, float), e=np.cumsum([0] + [len(q) for q in Q]), q=np.concatenate(Q)); print(same, 'windows, ink of the pack is 128 or more in the raw map in all;', len(R), 'pieces', flush=True)
def page():
    R = np.load(f'{H}/HALF.npz')['R']; g = np.random.default_rng(0); had, big = R[:, 4] > 0, R[:, 2] > 60000; st = (R[:, 3] >= 208).astype(int) + (R[:, 3] >= 226)
    def line(n, k, at=5):
        q = R[k]; q = q[np.isfinite(q[:, at])]; u = np.unique(q[:, 0]); by = [q[q[:, 0] == w][:, at:at + 10] for w in u]; mid = q[:, at:at + 10].mean(0); e = 2 * np.std([np.concatenate([by[a] for a in g.integers(0, len(u), len(u))]).mean(0) for _ in range(400)], 0); print(f'{n:34s} {k.sum():5d} pieces, {len(u):3d} windows | grey', ' '.join(f'{a:+.1f}({b:.1f})' for a, b in zip(mid[:5], e[:5])), '| swing %', ' '.join(f'{a:+.0f}({b:.0f})' for a, b in zip(mid[5:], e[5:])))
    print('layers 0-3 4-7 8-10 11-13 14-16, two errors in brackets')
    for c, n in enumerate(('faint', 'middle', 'strong')): line(f'{n}, in the old list', had & (st == c) & ~big); line(f'{n}, added', ~had & (st == c) & ~big); line(f'{n}, added: same shape on bare', ~had & (st == c) & ~big, 15)
    line('out of marks over 60,000, old', had & big); line('out of marks over 60,000, new', ~had & big); line('  same shape on bare', ~had & big, 15); k = ~had & ~big; print('ink px: old list', int(R[had, 1].sum()), 'added', int(R[k, 1].sum()), 'left out (big)', int(R[~had & big, 1].sum()))
def write(only="", d=f"{H}/half"):
    z = np.load(f'{H}/HALF.npz'); R, e, q = z['R'], z['e'], z['q']; B = np.load(f'{P}/b1.npy', mmap_mode='r'); o = {}; add = [[], [], []]; keep = [int(a) for a in only.split(',')] if only else [0, 1, 2]
    for j, r in enumerate(R):
        c = int(r[3] >= 208) + int(r[3] >= 226)
        if not r[4] and r[2] <= 60000 and c in keep: add[c].append((int(r[0]), q[e[j]:e[j + 1]]))
    for c in range(3):
        L = sorted(add[c], key=lambda a: (a[0], a[1][0])); assert all((np.asarray(B[w]).ravel()[x] == 1).all() for w, x in L); w0, e0, q0 = (m[f'{k}1_{c}'] for k in 'weq'); o[f'w0_{c}'] = np.r_[w0, [w for w, _ in L]].astype(np.int32); o[f'e0_{c}'] = np.r_[e0, e0[-1] + np.cumsum([len(x) for _, x in L])].astype(np.int64); o[f'q0_{c}'] = np.concatenate([q0] + [x for _, x in L]).astype(np.int32); assert np.array_equal(o[f'w0_{c}'][:len(w0)], w0) and np.array_equal(o[f'q0_{c}'][:e0[-1]], q0) and o[f'e0_{c}'][-1] == len(o[f'q0_{c}'])
        for w in set(w for w, _ in L): u = np.concatenate([x for v, x in L if v == w]); assert len(np.unique(u)) == len(u), 'a px twice'
    os.makedirs(d, exist_ok=True); f = f'{d}/m0.npz'; assert not os.path.exists(f), 'there already'; np.savez_compressed(f, **o); print('old', [len(m[f'w1_{c}']) for c in range(3)], 'added', [len(a) for a in add], hashlib.md5(open(f, 'rb').read()).hexdigest(), round(os.path.getsize(f) / 1e6), 'MB')
def door(f):
    """the list through food3g.py's own class for pools; every added piece looked up in the pack's label and in the raw map, without HALF.npz"""
    import resource; sys.path.insert(0, 'LABS/scale128/atra'); import food3g as F; d = dict(dir=P, i=1, name='half', own=False, soft=True); q = F.Listed(dict(d, letters=f)); o = F.Plain(d); ST = json.load(open(f'{KIT}/STORES.json'))['stores']; bad = np.zeros(6, int); n = 0; per = {}
    for c in range(3):
        (w0, e0, _), (w, e, x) = o.hits[c], q.hits[c]
        for j in range(len(w0), len(w)): per.setdefault(int(w[j]), []).append((c, x[e[j]:e[j + 1]]))
    for k, i in enumerate(sorted(per)):
        if k % 20 == 0: B = np.load(f'{P}/b1.npy', mmap_mode='r'); t = np.load(f'{KIT}/t_0.npy', mmap_mode='r')
        b = np.array(B[i]).ravel(); T = np.array(t[ST[KEY[i]][1]]).ravel(); L = cv2.connectedComponents((b == 1).astype(np.uint8).reshape(W, W), connectivity=8)[1].ravel(); z = np.bincount(L)
        for c, x in per[i]: md = np.median(T[x]); y, a = np.divmod(x, W); n += 1; bad += [(b[x] != 1).any(), len(x) < 1000, z[L[x]].max() > 60000, c != int(md >= 208) + int(md >= 226), min(y.min(), a.min()) < 72 or max(y.max(), a.max()) >= W - 72, (T[x] < 128).any()]
    print(n, 'added pieces in', len(per), 'windows; faults: not ink, under 1,000 px, mark over 60,000, wrong strength, in the rim, raw map under 128:', bad.tolist(), '| pieces before', o.n, 'now', q.n, f'| peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB')
if __name__ == "__main__": dict(read=read, page=page, write=write, door=door)[sys.argv[1]](*sys.argv[2:])
