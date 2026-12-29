"""lab endless join139.py: join.py's maker with 0139's ink and papyrus, labels moved onto the ink window by window (lab ink139's OFFSET_0139.json). Only the 47 windows the checker lists for clear letters. Never mixed with Paris 4 (the judge 11:5x).
"""
import sys, json; sys.path[:0] = ['LABS/endless/code']; import join as J, numpy as np, cv2, time, os
I9 = 'LABS/ink139'; STOCK = 'LABS/checks/work/ext2b/LIST_764.tsv'; BANK = f'{J.HERE}/BANK_0139.npz'; G, N = J.G, J.N


def bank():
    sys.path.insert(0, f'{J.LB}/fine/code'); import scroll as S; t0 = time.process_time(); ok = {l.split('\t')[0] for l in open(STOCK).read().splitlines()[1:] if '\tPHerc0139\t' in l}; mv = json.load(open(f'{I9}/out/OFFSET_0139.json'))['windows']; Z = np.load(f'{I9}/big/META.npz'); win, yx, place = Z['win'].astype(str), Z['yx'][:, 1].astype(int), Z['place'].astype(str); W = {w: s for w, sc, m, s in S.windows() if sc == 'PHerc0139' and w in ok and w in mv and w in set(win)}; K, keep, low, q, src = [], [], [], [], []
    for w in sorted(W):
        s = W[w]; t, P = S.tp(s); a, b = mv[w]['move']; H, X = t.shape; m = np.full_like(t, 100); m[:H - a, :X - b] = t[a:, b:]; al = (m <= 64) & (t <= 64) & (cv2.distanceTransform((m < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8) & P; low.append(np.rint(cv2.resize(al.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)); V = np.load(f'{S.PK}/sv_{s[0]}.npy', mmap_mode='r')[s[1]]; lo, md, hi = np.percentile(np.asarray(V[:, ::8, ::8])[:, P[::8, ::8]], [25, 50, 75]); q.append((md, max(hi - lo, 1))); src.append((f'{S.PK}/sv_{s[0]}.npy', int(s[1]))); C = np.pad(cv2.connectedComponents((m >= 128).astype(np.uint8), connectivity=8)[1], G)
        for i in np.flatnonzero(win == w):
            y, x = yx[i] + G; c = C[y, x]
            if c: K.append(C[y - G // 2:y + G // 2, x - G // 2:x + G // 2] == c); keep.append(i)
    far = [J.signed(k) for k in K]; sd = np.stack([np.clip(d, -J.CAP, J.RIM) * 8 for d in far]).round().astype(np.int8); W = sorted(W)
    np.savez(BANK, sd=sd, sd4=np.stack([cv2.resize(d.astype(np.float32) / 8, (G // 4, G // 4), interpolation=cv2.INTER_AREA) for d in sd]), idx=np.array(keep), win=win[keep], place=place[keep], yx=yx[keep], wins=np.array(W), row=np.arange(len(W)), q=np.array(q, np.float32), low=np.array(low), wplace=np.array([place[win == w][0] for w in W]), store=np.array([a for a, _ in src]), srow=np.array([b for _, b in src])); print('0139: letters', len(keep), 'windows', len(W), 'places', len(set(place[keep])), f'{time.process_time() - t0:.0f} core s')


class Maker139(J.Maker):
    def __init__(s): super().__init__(BANK); z = np.load(BANK); f = {a: np.load(a, mmap_mode='r') for a in set(z['store'].astype(str))}; s.V = [f[a][b] for a, b in zip(z['store'].astype(str), z['srow'])]


def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); M = Maker139(); Z = np.load(f'{I9}/big/META.npz'); X = np.load(f'{I9}/big/X_MOVED.npy', mmap_mode='r'); g = np.random.default_rng(3); a, b = [], []
    for j in range(0, M.n, 12): i = M.idx[j]; a.append((np.moveaxis(M.px(M.w[j], *(M.yx[j] - 64), 0), -1, 0) == X[i]).all()); b.append(((M.sd[j][56:184, 56:184] <= 0) == (Z['sd'][i] <= 0)).mean())
    say(f"the donors' px are lab ink139's moved crops ({len(a)} letters)", all(a)); say(f'their outlines too ({min(b):.3f} of px the same at least)', min(b) > .98); R = []; t = time.process_time()
    for k in range(12):
        sd, _ = M.shape(g); v, y, x, H = M.bare_px(int(g.integers(len(M.wins))), sd < J.RIM, 0, g); h = np.moveaxis(H, -1, 0).astype(np.uint8); i, c, o = M.make(h, tuple(M.q[v]), sd, k, place=(M.wplace[v],)); far = sd >= J.RIM; R.append((o['empty'] / (sd < J.RIM).sum(), (i[:, far] == h[:, far]).all() and (c[:, far] == h[:, far]).all(), all(M.place[p[0]] != M.wplace[v] and M.wplace[p[6]] != M.wplace[v] for p in o['pieces']), len(o['pieces'])))
    R = np.array(R, float); say(f'outlines filled, at most {R[:, 0].max():.1%} empty', R[:, 0].max() < .03); say('untouched from 6 px outside on', R[:, 1].all()); say("no piece, inked or bare, from the host's place", R[:, 2].all()); print(f'{(time.process_time() - t) / 12:.2f} core s a letter, {R[:, 3].mean():.1f} pieces; {sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': bank() if sys.argv[1] == 'bank' else test()
