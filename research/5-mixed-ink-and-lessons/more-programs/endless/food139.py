"""lab endless food139.py, version 4 (without 15 cuts of patches; bare pieces and spots only where the label map was read, lab real3 15:51, scan139.py): made letters out of 0139's own ink on 0139's own bare papyrus, with bare twins, as food for Atra v9 in the form of scale128/atra/v9.py ('ready'). Maker join2.py d4a3f163 (cap 24, fine 1), bank join139.py (213 letters, 22 windows of the checker's donor list, labels moved onto the ink). No Paris 4, no 0211.
A crop = 17 x 256 x 256 px of one window's papyrus with 1 to 4 new letters on its bare spots. Its twin = the SAME crop with the bare twins in the same outlines. Labels: inside the outlines 1 (ink crop) or 0 (twin), everywhere else 255 = nothing learned.
No piece, inked or bare, from the crop's own place. Outlines end 8 px before the edge of their 128 px box, rounded, so no stroke is cut off hard. The pieces come from the half of 60 drawn donors whose ink was used least so far.

DIR: v.npy, b.npy (ink), v_bare.npy, b_bare.npy (twins, same order), pair.npy = 0..n-1, WHAT.npz (window, corner, donors, areas, bare windows), SOURCE.json"""
import pickle, sys, os, time, json, hashlib; sys.path.insert(0, 'LABS/endless/code'); import numpy as np, join2 as J, join139 as J9
HR = 'LABS/endless'; md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); assert md5(J.__file__) == 'd4a3f1631fd527d0bced9622b75bf3ed'; OK = {l.split('\t')[0] for l in open(J9.STOCK).read().splitlines()[1:] if '\tPHerc0139\t' in l}


class M139(J.Maker):
    def __init__(s): super().__init__(J9.BANK); z = np.load(J9.BANK); f = {a: np.load(a, mmap_mode='r') for a in set(z['store'].astype(str))}; s.V = [f[a][b] for a, b in zip(z['store'].astype(str), z['srow'])]; s.low = np.load(f'{HR}/out/LOW_0139.npz')['low']; assert set(s.wins) <= OK and set(s.win) <= OK; s.size = (s.sd <= 0).sum((1, 2)).astype(float)

    drop = np.load(f'{HR}/out/DROP_0139.npy'); good = ~np.isin(np.arange(213), drop)  # 15 cuts of 5 marks over 60,000 px: patches run together, no letters (the judge 14:20:33, the checker 14:54:21)

    def scale(s, Z, w, q):
        """RAW GREY, no scaling (lab million 13:43:54, measured here on 0139 by air139.py): air is 40 to 48 and papyrus 94 to 119 in every window, so windows are equally bright; the window's middle only follows its share of air, and join2.py's rule put air anywhere from 14 to 74"""
        return Z.astype(np.float32)


def outline(M, r):
    """a new outline inside its 128 px box: 8 px free at the edge, corners rounded"""
    for _ in range(60):
        sd, _ = M.shape(r); m = sd <= 0; m[:8] = m[-8:] = False; m[:, :8] = m[:, -8:] = False; m = J.blur(m.astype(np.float32), 4.) > .5; m[:7] = m[-7:] = False; m[:, :7] = m[:, -7:] = False
        if .05 <= m.mean() <= .5: return J.signed(m)
    raise AssertionError('no outline')


def crop(M, k, used):
    """crop k; used = ink px taken so far from each donor (changed here)"""
    r = np.random.default_rng([970000, k])
    for _ in range(400):
        w = int(r.integers(len(M.wins))); y, x = (4 * int(v) for v in r.integers(0, (1024 - 256) // 4 + 1, 2)); L = M.low[w][y // 4:y // 4 + 64, x // 4:x // 4 + 64] / 255.; box = []
        for oy in (0, 128):
            for ox in (0, 128):
                l = L[oy // 4:oy // 4 + 32, ox // 4:ox // 4 + 32]
                if l.mean() < .2: continue
                for _ in range(6):
                    sd = outline(M, r); d = J.cv2.resize((sd < J.RIM).astype(np.float32), (32, 32), interpolation=J.cv2.INTER_AREA)
                    if (d * l).sum() >= .97 * d.sum(): box.append((oy, ox, sd)); break
        if not box: continue
        H = M.px(w, y, x, 0, 256)
        if all((H[oy:oy + 128, ox:ox + 128] > 0).all(-1)[sd < J.RIM].all() for oy, ox, sd in box): break
    else: raise AssertionError('no bare spot')
    pl = M.wplace[w]; V, T = (np.moveaxis(H, -1, 0).astype(np.uint8).copy() for _ in 'ab'); B, C = (np.full((256, 256), 255, np.uint8) for _ in 'ab'); q = M.q[w]; don, area, bw, left = [], [], [], []
    for oy, ox, sd in box:
        free = np.flatnonzero((M.place != pl) & M.good); c = r.choice(free, 60, replace=False); c = c[np.argsort(used[c] / M.size[c], kind='stable')][:30]; P, _ = M.cover(sd, r, 24, only=c, cap=24); I, Z = [], []
        for p in P: v = M.w[p[0]]; a, b = M.corner(p); I.append(M.scale(M.px(v, a, b, p[3]), v, q)); u, _, _, z = M.bare_px(v, p[4], p[3], r, avoid=[pl]); bw.append(int(u)); Z.append(M.scale(z, u, q))
        A = [p[4] for p in P]; (Ci, Li), (Cb, Lb) = M.join(I, A, fine=1.), M.join(Z, A, fine=1.); K = (sd <= 0) & (Li >= 0) & (Lb >= 0); s = (slice(oy, oy + 128), slice(ox, ox + 128)); h = H[s]; V[(slice(None), *s)] = M.lay(h, Ci, Li, sd); T[(slice(None), *s)] = M.lay(h, Cb, Lb, sd); B[s][K] = 1; C[s][K] = 0; left.append(1 - K.sum() / (sd <= 0).sum())
        for j, p in enumerate(P): n = int(((Li == j) & (sd <= 0)).sum()); don.append(int(p[0])); area.append(n); used[p[0]] += n
    return dict(v=V, t=T, b=B, c=C, H=H, win=M.wins[w], y=y, x=x, n=len(box), don=don, area=area, bw=bw, place=pl, left=max(left), box=box)


def make(n, d):
    g = f'{HR}/GO_FOOD139.txt'; os.path.exists(g) and any('[the judge]' in l and '0139' in l for l in open(g)) or sys.exit('REFUSED: no line of the judge for 0139'); not os.path.exists(f'{d}/v.npy') or sys.exit('REFUSED: the folder is full'); os.makedirs(d, exist_ok=True); M = M139(); used = np.random.default_rng(970001).random(M.n); st = f'{d}/tmp_state.pkl'; go = os.path.exists(st); mm = lambda f, s: np.lib.format.open_memmap(f'{d}/tmp_{f}.npy', 'r+' if go else 'w+', np.uint8, s); O = dict(v=mm('v', (n, 17, 256, 256)), b=mm('b', (n, 256, 256)), v_bare=mm('v_bare', (n, 17, 256, 256)), b_bare=mm('b_bare', (n, 256, 256))); R = []; t0 = time.process_time()
    if go: used, R = pickle.load(open(st, 'rb')); print('goes on at crop', len(R), flush=True)  # every crop hangs on its number and on 'used' alone, so a restart gives the same folder
    for k in range(len(R), n):
        x = crop(M, k, used); O['v'][k], O['b'][k], O['v_bare'][k], O['b_bare'][k] = x['v'], x['b'], x['t'], x['c']; R.append({q: x[q] for q in ('win', 'y', 'x', 'n', 'don', 'area', 'bw')})
        if k % 25 == 24: [a.flush() for a in O.values()]; pickle.dump((used, R), open(st + '.new', 'wb')); os.replace(st + '.new', st)
        if k % 50 == 49: print(k + 1, 'crops', sum(z['n'] for z in R), 'letters', f'{time.process_time() - t0:.0f} core s', flush=True)
    for a in O.values(): a.flush()
    pad = lambda k: np.array([(z[k] + [-1] * 80)[:80] for z in R]); assert max(len(z['don']) for z in R) <= 80; np.savez(f'{d}/WHAT.npz', win=np.array([z['win'] for z in R]), yx=np.array([(z['y'], z['x']) for z in R]), n=np.array([z['n'] for z in R]), don=pad('don'), area=pad('area'), bare=pad('bw')); np.save(f'{d}/pair.npy', np.arange(n)); json.dump(dict(scroll='PHerc0139', maker=md5(J.__file__), code=md5(__file__), bank=md5(J9.BANK), donor_list=md5(J9.STOCK), crops=n, letters=sum(z['n'] for z in R)), open(f'{d}/SOURCE.json', 'w'))
    for k in O: os.replace(f'{d}/tmp_{k}.npy', f'{d}/{k}.npy')
    os.remove(st); count(d)


def count(d):
    M = M139(); z = np.load(f'{d}/WHAT.npz'); u = np.zeros(M.n); i, a = z['don'], z['area']; np.add.at(u, i[i >= 0], a[i >= 0]); W = set(z['win'].astype(str)) | {str(M.win[j]) for j in np.unique(i[i >= 0])} | {str(M.wins[j]) for j in np.unique(z['bare'][z['bare'] >= 0])}; assert W <= OK, W - OK; assert not u[~M.good].any(), 'a patch gave ink'; print(f'{len(z["n"])} crops, {z["n"].sum()} letters, {len(W)} windows, all in the donor list; each ink px used {u.sum() / M.size[M.good].sum():.1f} times on average, of the most used donor {(u / M.size).max():.1f}; worth {u.sum() ** 2 / (u ** 2).sum():.0f} equal cuts of {M.good.sum()}; none from a mark over 60,000 px')


def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); M = M139(); u = np.zeros(M.n); t = time.process_time(); D = [crop(M, k, u) for k in range(8)]; dt = (time.process_time() - t) / sum(x['n'] for x in D); mv = lambda a: np.moveaxis(a, -1, 0); E = []
    for x in D:
        f = np.ones((256, 256), bool)
        for oy, ox, sd in x['box']: f[oy:oy + 128, ox:ox + 128] &= sd >= 6
        h = mv(x['H']); E.append(((x['v'][:, f] == h[:, f]).all() and (x['t'][:, f] == h[:, f]).all(), not ({M.place[i] for i in x['don']} | {M.wplace[v] for v in x['bw']}) & {x['place']}, (x['v'][:, x['b'] == 1] > 0).all() and (x['t'][:, x['c'] == 0] > 0).all(), ((x['b'] == 1) == (x['c'] == 0)).all() and set(np.unique(x['b'])) == {1, 255} and set(np.unique(x['c'])) == {0, 255}, all((sd[[0, -1]] >= 6).all() and (sd[:, [0, -1]] >= 6).all() for _, _, sd in x['box']), (x['v'][:, x['b'] == 1] != x['t'][:, x['b'] == 1]).mean() > .7))
    [say(t_, all(e[i] for e in E)) for i, t_ in enumerate(('crop and twin: untouched from 6 px outside every outline', "no piece from the crop's own place", 'no black px under a label', 'the same px labelled, 1 in the ink crop, 0 in the twin', 'no stroke reaches the edge of its box', 'ink and bare twin differ'))]; say(f'at most {max(x["left"] for x in D):.1%} of an outline without a label', max(x['left'] for x in D) < .05); say('no ink from a mark over 60,000 px', M.n == 213 and all(M.good[x['don']].all() for x in D)); say('every outline lies on papyrus where the label map was read', all((J.cv2.resize((sd < J.RIM).astype(np.float32), (32, 32), interpolation=J.cv2.INTER_AREA) * (M.low[list(M.wins).index(x['win'])][(x['y'] + oy) // 4:(x['y'] + oy) // 4 + 32, (x['x'] + ox) // 4:(x['x'] + ox) // 4 + 32] / 255.)).sum() >= .96 * (sd < J.RIM).sum() / 16 for x in D for oy, ox, sd in x['box'])); say('the same number gives the same crop', (crop(M, 0, np.zeros(M.n))['v'] == D[0]['v']).all())
    B = [(mv(x['H'][oy:oy + 128, ox:ox + 128]), x['v'][:, oy:oy + 128, ox:ox + 128], x['t'][:, oy:oy + 128, ox:ox + 128], sd) for x in D for oy, ox, sd in x['box']]; np.savez('DISK/Prizes/ENDLESS/PC_139.npz', host=np.array([b[0] for b in B], np.uint8), ink=np.array([b[1] for b in B]), bare=np.array([b[2] for b in B]), sd=np.array([b[3] for b in B], np.float32)); import resource; print(f'{dt:.2f} core s a letter with twin, {np.mean([x["n"] for x in D]):.1f} letters a crop; {sum(ok)} of {len(ok)} PASS; peak GB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f}'); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': test() if sys.argv[1] == 'test' else make(int(sys.argv[2]), sys.argv[3]) if sys.argv[1] == 'make' else count(sys.argv[2])
