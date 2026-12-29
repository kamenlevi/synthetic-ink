"""lab million bank.py: every clear public ink mark of half P4A of Paris 4 (kit_P4B, 180 training windows, no judge window) as a bank for a maker of letters. Reads the kit only; writes maps, never papyrus.
OUT/BANK_P4A.npz: ink (packed; clear marks, scan above 0 in all 17 layers), old (packed; the part of it inside lab endless's 547 cuts), low (share of surely bare px, 4 x 4 px), sd4 (px to the edge of any clear mark, x 8, negative inside, on every 4th px), q (middle, spread of each window's scan), wins, place, seg
OUT/BANK_P4A.tsv: one line a mark: scroll, piece, window, place, y, x, px, strength (middle grey of the public ink map), layer (0 to 16) where ink lies highest over its window's bare papyrus, how high (in spreads), brightest layer of the mark
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, time, hashlib, numpy as np, cv2; cv2.setNumThreads(1)
LB = 'LABS/'; OUT = f'{LB}/million/out'; KIT = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; OLD = f'{LB}/endless/BANK_P4.npz'; CAP, RIM = 12, 6


def signed(K):
    d = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); p = np.pad(np.asarray(K, bool), 1); return (d(~p) - d(p))[1:-1, 1:-1]


def make():
    t0 = time.process_time(); S = json.load(open(f'{KIT}/STORES.json'))['stores']; test = set(json.load(open(f'{KIT}/SPLIT_P4.json'))['cells']['P4B']['test']); assert not test & set(S), 'a judge window is in the kit'
    M = {w['win']: w for w in json.load(open(f'{KIT}/MANIFEST_V5.json'))['windows']}; T, P, V = (np.load(f'{KIT}/{k}_0.npy', mmap_mode='r') for k in ('t', 'pap', 'sv')); z = np.load(OLD); W = sorted(S, key=lambda w: S[w][1]); assert [S[w][1] for w in W] == list(range(len(W))); I, O, L, D, Q, R = [], [], [], [], [], []
    for r, w in enumerate(W):
        t, p, v = np.array(T[r]), np.unpackbits(np.array(P[r]), axis=-1).astype(bool), np.array(V[r]); full = (v > 0).all(0); lo, md, hi = np.percentile(v[:, ::8, ::8][:, p[::8, ::8]], [25, 50, 75]); q = (md, max(hi - lo, 1)); al = (t <= 64) & p & full & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8); bm = v[:, al].mean(1) if al.any() else np.full(17, md)
        n, C, st, ce = cv2.connectedComponentsWithStats(((t >= 128) & p).astype(np.uint8), connectivity=8); K = np.zeros(t.shape, bool)
        for i in range(1, n):
            x, y, a, b, k = st[i]
            if k < 120: continue
            c = C[y:y + b, x:x + a] == i; s = float(np.median(t[y:y + b, x:x + a][c]))
            if s < 208: continue
            c &= full[y:y + b, x:x + a]
            if c.sum() < 120: continue
            K[y:y + b, x:x + a] |= c; m = v[:, y:y + b, x:x + a][:, c].mean(1); u = (m - bm) / q[1]; R.append(('PHercParis4', M[w]['seg'], w, M[w]['comp'], int(ce[i][1]), int(ce[i][0]), int(c.sum()), s, int(u.argmax()), round(float(u.max()), 3), int(m.argmax())))
        o = np.zeros(t.shape, bool)
        for y, x in z['yx'][z['win'].astype(str) == w]: o[max(y - 120, 0):y + 120, max(x - 120, 0):x + 120] = True
        I.append(np.packbits(K, axis=-1)); O.append(np.packbits(K & o, axis=-1)); L.append(np.rint(cv2.resize(al.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)); D.append((np.clip(signed(K)[2::4, 2::4], -CAP, RIM) * 8).round().astype(np.int8)); Q.append(q)
    np.savez(f'{OUT}/BANK_P4A.npz', ink=np.array(I), old=np.array(O), low=np.array(L), sd4=np.array(D), q=np.array(Q, np.float32), wins=np.array(W), place=np.array([str(M[w]['comp']) for w in W]), seg=np.array([M[w]['seg'] for w in W]))
    open(f'{OUT}/BANK_P4A.tsv', 'w').write('scroll\tpiece\twindow\tplace\ty\tx\tpx\tstrength\tlayer_of_ink\thow_high\tbrightest_layer\n' + ''.join('\t'.join(map(str, r)) + '\n' for r in R)); print('marks', len(R), f'{time.process_time() - t0:.0f} core s')


def check():
    z, e = np.load(f'{OUT}/BANK_P4A.npz'), np.load(OLD); pc = lambda a: int(np.unpackbits(a).sum()); print('ink px', pc(z['ink']), "inside lab endless's cuts", pc(z['old']), 'MB', os.path.getsize(f'{OUT}/BANK_P4A.npz') >> 20, 'md5', hashlib.md5(open(f'{OUT}/BANK_P4A.npz', 'rb').read()).hexdigest()); a = {w: i for i, w in enumerate(z['wins'].astype(str))}
    j = [a[w] for w in e['wins'].astype(str)]; print("scales against lab endless's, largest gap", float(np.abs(z['q'][j] - e['q']).max()), '| places the same', bool((z['place'][j] == e['wplace'].astype(str)).all()), '| places', len(set(z['place'].tolist())), 'pieces', len(set(z['seg'].tolist())), 'windows with clear ink', int((z['ink'].reshape(len(a), -1).max(1) > 0).sum()))
    R = [l.split('\t') for l in open(f'{OUT}/BANK_P4A.tsv').read().splitlines()[1:]]; n = np.array([int(r[6]) for r in R]); s = np.array([float(r[7]) for r in R]); y = np.array([int(r[8]) for r in R]); print('strength 208 to 226:', int((s < 226).sum()), 'marks,', int(n[s < 226].sum()), 'px; above:', int((s >= 226).sum()), 'marks,', int(n[s >= 226].sum()), 'px | layer of ink, marks a layer', np.bincount(y, minlength=17).tolist(), '| biggest marks px', sorted(n.tolist())[-5:], 'the 10 biggest hold', f'{np.sort(n)[-10:].sum() / n.sum():.0%}', '| px a piece', {p: int(sum(k for k, r in zip(n, R) if r[1] == p)) for p in sorted({r[1] for r in R})})


if __name__ == '__main__': make() if sys.argv[1] == 'make' else check()
