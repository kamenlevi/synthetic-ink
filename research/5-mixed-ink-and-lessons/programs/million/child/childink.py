"""childink.py (lab million, 22 Dec, order lab scale128 20:00:01, the lead 19:57:35): whole real marks of OTHER scrolls on 0211's passed ground, each with its bare twin, for the first child alone, on this Mac alone. lab learned4's own programs lay them, unchanged (food_v11.py 6cd66f14, v11ink.py 11b2959e); only its bank of marks is another one, and its square is 256 px instead of 128, so that whole letters go in.
SECOND VERSION (20:55): the first (7c7c503f, folders MILLION_*) took marks up to 160 px and laid three quarters compact blobs, one of them cut off straight; void.
  bank SRC                       SRC = P4 (Lector's pool 'half': pack1 part 1, 180 windows of half P4A) or 0009B (atra9/new0009b) -> BANK_SRC.npz + X on T9
     a mark: joined ink of the pack's label, 1,000 to 60,000 px, whole (16 px off the window's border, nothing closed at its edge), longest side 236 px, clear or middle (median of the ink map 208 or more), no closed or strong px that isn't its own ink within 2 px, and A STROKE: px at least 1.6 times the square of its widest place (a round blob has .8, a square 1). Two bare spots of the same window, called bare by the pack under the whole outline and 6 px round it, the two whose layers 11 to 16 are most like the mark's own ring (my finding of 16:55: else a false clue below the sheet).
     P4 is a finer scan: mark and spots go through lab scale128's filter (v9b.soften, a .8, c 1.25) first; 0009B is scanned like 0211 and stays as it is.
  make SRC front|behind PAIRS SEED   -> DISK/Prizes/READERWORK11/MILLION2_<SRC>_<side>/. Front takes every second mark of the bank, behind the others: no mark lies in both.
  look SRC side                  own check from the raw files, not from the bank"""
import os, sys, json, hashlib, resource
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1); LB = 'LABS/'; H = os.path.dirname(os.path.abspath(__file__)); T9 = 'DISK/Prizes'; N, W, MARG, SIDE, FORM = 256, 1024, 16, 236, 1.6; md5 = lambda f: hashlib.file_digest(open(f, 'rb'), 'md5').hexdigest(); GR = dict(front=f'{T9}/READERWORK11/INK0211_ground', behind=f'{T9}/READERWORK11/INK0211_ground_behind'); GMD = dict(front='df0894a816700d8db17d3d92a208a3a0', behind='a14812246000d3c7ea8e23f24c30c117'); XB = lambda s: f'{T9}/MILLION/child/X2_{s}.npy'
sys.path.insert(0, f'{LB}/learned4/code')
LEFT = ('PLACE',)          # 0009B's one weak piece (lab food 20:26:16: the best reader gets .58 there), left out before any count
def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
class Src:
    """a source pack: scan, label, ink map, names"""
    def __init__(s, n):
        s.n = n
        if n == 'P4':
            P = f'{T9}/freegpu/pack1'; K = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; s.f = dict(v=f'{P}/v1.npy', b=f'{P}/b1.npy', t=f'{K}/t_0.npy'); key = {int(k[2:]): v for k, v in json.load(open(f'{T9}/freegpu/pack1_KEY.json'))['names'].items() if k.startswith('1:')}; s.win = [key[i] for i in range(len(key))]; ST = json.load(open(f'{K}/STORES.json'))['stores']; s.row = [ST[w][1] for w in s.win]; ok = set(open(f'{LB}/million/out/ALL180.txt').read().split()); assert set(s.win) == ok and len(s.win) == 180; s.who = [f'half_{w}' for w in s.win]
        else:
            P = f'{T9}/atra9/new0009b'; s.f = dict(v=f'{P}/v.npy', b=f'{P}/b0.npy', t=f'{P}/y0.npy'); J = json.load(open(f'{P}/names.json')); s.win = [w['name'] for w in J]; s.row = list(range(len(J))); s.who = [f"u_0009B_{w['seg']}_{w['y0']}_{w['x0']}" for w in J]
        s.open()
    def open(s): s.v, s.b, s.t = (np.load(s.f[k], mmap_mode='r') for k in 'vbt'); s.last = s.v.shape[-1] == 17
    def scan(s, i, y0, y1, x0, x1): a = np.array(s.v[i, y0:y1, x0:x1] if s.last else s.v[i, :, y0:y1, x0:x1]); return a.transpose(2, 0, 1) if s.last else a
def soft(a):
    """the finer scans' filter on a piece with 16 px to spare on every side; a hole takes 5 px round it along"""
    import torch, importlib.util as iu; torch.set_num_threads(1)
    if not hasattr(soft, 'm'): sys.path.insert(0, f'{LB}/scale128/atra'); p = iu.spec_from_file_location('v9b', f'{LB}/scale128/atra/v9b.py'); soft.m = iu.module_from_spec(p); sys.modules['v9b'] = soft.m; p.loader.exec_module(soft.m)
    q = soft.m.soften(torch.from_numpy(a.astype(np.float32))[None], .8, 1.25)[0].numpy(); h = cv2.dilate((a == 0).any(0).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0; q = np.clip(np.rint(q), 1, 255).astype(np.uint8); q[:, h] = 0; return q
def gaps(a): m = a.max(0) > 0; return ~m | (cv2.morphologyEx((a.min(0) == 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)          # the packs' own rule (pack24.py's seen): a hole is a gap of 3 x 3 px or more; a single px of grey 0 is dark papyrus
def fill(a): h = gaps(a); a = np.where(a == 0, 1, a).astype(np.uint8); a[:, h] = 0; return a          # so 0 means a hole and nothing else, as LEARNED4's programs take it
def cut(S, i, y, x):
    if S.n != 'P4': return fill(S.scan(i, y, y + N, x, x + N))
    y0, y1, x0, x1 = max(y - MARG, 0), min(y + N + MARG, W), max(x - MARG, 0), min(x + N + MARG, W); return soft(fill(S.scan(i, y0, y1, x0, x1)))[:, y - y0:y - y0 + N, x - x0:x - x0 + N]
def form(K): return float(K.sum() / (2 * cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, 5).max()) ** 2)
def wall(S, i, b, T):
    """px that would cut a mark: strong in the map but not ink in the label, or shut"""
    w = (T >= 128) & (b != 1); return w | np.unpackbits(np.load(f'{T9}/atra9/new0009b/shut.npy', mmap_mode='r')[i], axis=-1).astype(bool) if S.n == '0009B' else w
def touch(K): return cv2.dilate(K.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~K
def bank(src):
    S = Src(src); g = np.random.default_rng([20261222, 40]); o = {k: [] for k in ('form', 'sd', 'bad', 'win', 'yx', 'area', 'med', 'row', 'at')}; why = {}; os.makedirs(os.path.dirname(XB(src)), exist_ok=True); part = open(XB(src) + '.part', 'wb'); no = lambda k: why.__setitem__(k, why.get(k, 0) + 1)
    for i in range(len(S.win)):
        if i % 8 == 0: S.open()
        if peak() > 1.4: sys.exit(f'STOP: {peak():.1f} GB')
        if any(p in S.who[i] for p in LEFT): no('window of a left-out piece'); continue
        b = np.array(S.b[i]); T = np.array(S.t[S.row[i]]); n, L, st, _ = cv2.connectedComponentsWithStats((b == 1).astype(np.uint8), connectivity=8); deep = None; wl = wall(S, i, b, T)
        for j in range(1, n):
            x, y, w, h, m = st[j]
            if m < 1000: continue
            if m > 60000: no('over 60,000 px'); continue
            if min(x, y) < 16 or x + w > W - 16 or y + h > W - 16: no('cut by the window'); continue
            if max(w, h) > SIDE: no(f'longer than {SIDE} px'); continue
            med = float(np.median(T[y:y + h, x:x + w][L[y:y + h, x:x + w] == j]))
            if med < 208: no('faint'); continue
            G_ = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]; k_ = L[G_] == j
            if (wl[G_] & touch(k_)).any(): no('closed or strong px at its edge'); continue
            fm = form(k_)
            if fm < FORM: no('a blob, no stroke'); continue
            y0, x0 = int(np.clip(y + h // 2 - N // 2, 0, W - N)), int(np.clip(x + w // 2 - N // 2, 0, W - N)); K = L[y0:y0 + N, x0:x0 + N] == j; assert K.sum() == m; sd = np.where(K, -cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5), cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5)).astype(np.float32); bb = b[y0:y0 + N, x0:x0 + N]
            other = cv2.dilate(((bb == 1) & ~K).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0; V = cut(S, i, y0, x0)
            if (V[:, sd <= 10] == 0).any(): no('a layer missing'); continue
            if deep is None: q = S.scan(i, 0, W, 0, W); hole = gaps(q)[::4, ::4]; q = q[:, ::4, ::4]; deep = cv2.blur(q[11:17].mean(0, dtype=np.float32), (13, 13)); bare = b == 0
            ring = (sd > 6) & (sd <= 16) & ~other; want = deep[np.clip((y0 + np.nonzero(ring)[0]) // 4, 0, 255), np.clip((x0 + np.nonzero(ring)[1]) // 4, 0, 255)].mean(); u = sd <= 6; uy, ux = np.nonzero(u); s = uy % 3 + ux % 3 == 0; c = []
            for _ in range(1500):
                a, e = int(g.integers(0, W - N + 1)), int(g.integers(0, W - N + 1))
                if bare[a + uy[s], e + ux[s]].all() and bare[a + uy, e + ux].all() and not hole[(a + uy) // 4, (e + ux) // 4].any(): c.append((abs(deep[(a + uy) // 4, (e + ux) // 4].mean() - want), a, e))
            c.sort(); p = []
            for d, a, e in c:
                if all(abs(a - q[1]) + abs(e - q[2]) > 60 for q in p): p.append((d, a, e))
                if len(p) == 2: break
            if len(p) < 2: no('no two bare spots'); continue
            Z = [V] + [cut(S, i, a, e) for _, a, e in p]
            if any((z[:, u] == 0).any() for z in Z): no('a layer missing in a spot'); continue
            part.write(np.stack(Z).astype(np.uint8).tobytes()); [o[k].append(v) for k, v in dict(form=fm, sd=sd, bad=other, win=S.who[i], yx=[y0, x0], area=m, med=med, row=i, at=[[a, e] for _, a, e in p]).items()]
        if i % 30 == 0: print(i, len(o['win']), f'{peak():.2f} GB', flush=True)
    part.close(); q = np.memmap(XB(src) + '.part', np.uint8, 'r', shape=(len(o['win']), 3, 17, N, N)); X = np.lib.format.open_memmap(XB(src), 'w+', np.uint8, q.shape)
    for a in range(len(q)): X[a] = q[a]
    X.flush(); open(XB(src) + '.part', 'wb').close(); np.savez_compressed(f'{H}/BANK2_{src}.npz', **{k: np.array(v) for k, v in o.items()}, x_md5=md5(XB(src)), src=json.dumps({k: [f, md5(f)] for k, f in S.f.items()})); print(src, len(X), 'marks in', len(set(o['win'])), 'windows; left out', why, '| X', md5(XB(src)), f'{os.path.getsize(XB(src)) / 1e9:.2f} GB, peak {peak():.2f} GB')
def lay(src, side):
    """LEARNED4's modules with my bank in place of theirs"""
    import v11ink as V, food_v11 as F; assert md5(V.__file__) == '11b2959e0d704412433b5f75cb32b806' and md5(F.__file__) == '6cd66f143afeaf9a57a31088dc27b455'; V.N = N
    class Bank(V.Bank):
        def __init__(s):
            z = np.load(f'{H}/BANK2_{src}.npz'); assert str(z['x_md5']) == md5(XB(src)); s.X = np.load(XB(src), mmap_mode='r'); s.sd, s.bad, s.win, s.area = z['sd'], z['bad'], z['win'].astype(str), z['area']; s.n = len(s.win); s.mark = np.array([f'{w}_{a}_{b}' for w, (a, b) in zip(s.win, z['yx'])]); s.place = s.win.copy(); s.mid = np.unique(s.mark, return_inverse=True)[1]; assert len(set(s.mid)) == s.n; s.use = np.zeros(s.n, int); s.ok = [i for i in range(s.n) if i % 2 == ('front', 'behind').index(side) and s.fine(i)]; print(len(s.ok), 'of', (s.n + (side == 'front')) // 2, f'marks usable for {side}', flush=True)
        def letter(s, i): return np.asarray(s.X[i][0])
        def spot(s, i, j): return np.asarray(s.X[i][j])
    V.Bank = Bank; return V, F
def make(src, side, pairs, seed):
    V, F = lay(src, side); out = f'{T9}/READERWORK11/MILLION2_{src}_{side}'; assert json.load(open(GR[side] + '/INFO.json'))['x_md5'] == GMD[side]; F.make(GR[side], out, pairs, seed); I = json.load(open(out + '/INFO.json')); z = np.load(f'{H}/BANK2_{src}.npz'); L = np.load(out + '/letters.npy'); u = np.bincount(L[:, 2].astype(int)); name = dict(P4='Paris 4', **{'0009B': 'PHerc 0009B'})[src]
    I.update(name=os.path.basename(out), what=f"whole real marks of {name} (public labels) laid by lab learned4's program on {side} ground of 0211, each with its bare twin; columns of letters.npy: pair, ground crop, mark in the bank, bare spot, turn, y, x, ink px", seed=int(seed), square=N, side=side, ground_x_md5=GMD[side], ground_y_md5=md5(GR[side] + '/y.npy'), filter='v9b.soften a .8 c 1.25 before laying' if src == 'P4' else None, donor_files=json.loads(str(z['src'])), bank=dict(meta=md5(f'{H}/BANK2_{src}.npz'), x=str(z['x_md5'])), marks=[f"{z['win'][k]} y{z['yx'][k][0]} x{z['yx'][k][1]} {int(z['area'][k])}px" for k in np.flatnonzero(u)], price=f'nothing taught with it is ever scored on {name}; never leaves this Mac'); I['code']['childink'] = md5(os.path.abspath(__file__)); json.dump(I, open(out + '/INFO.json', 'w'), indent=1); print(out, 'INFO', md5(out + '/INFO.json'), 'x', I['x_md5'], 'y', I['y_md5'], '| marks used', int((u > 0).sum()), 'most', u.max(), f'| peak {peak():.2f} GB')
def look(src, side):
    out = f'{T9}/READERWORK11/MILLION2_{src}_{side}'; S = Src(src); I = json.load(open(out + '/INFO.json')); z = np.load(f'{H}/BANK2_{src}.npz'); X, Y, P, L, C = (np.load(f'{out}/{k}.npy', mmap_mode='r' if k == 'x' else None) for k in ('x', 'y', 'pair', 'letters', 'src')); GX, GY, GS = np.load(GR[side] + '/x.npy', mmap_mode='r'), np.load(GR[side] + '/y.npy', mmap_mode='r'), np.load(GR[side] + '/src.npy'); FL = (lambda a: a, lambda a: a[..., ::-1, :], lambda a: a[..., ::-1], lambda a: a[..., ::-1, ::-1]); bad = {}; no = lambda k, v: bad.__setitem__(k, bad.get(k, 0) + int(v)); D, own, zero = [], [], []
    for i in range(0, len(X), 2):
        q = L[L[:, 0] == i // 2].astype(int); k = q[0, 1]; g, gy = np.array(GX[k]), np.array(GY[k]); a, b, ya, yb = np.array(X[i]), np.array(X[i + 1]), Y[i], Y[i + 1]; seen = (g > 0).all(0); ink = np.zeros((256, 256), bool); no('ground name', C[i] != GS[k] or C[i + 1] != GS[k])
        for _, _, m, j, f, y, x, px in q:
            lab = np.array(S.b[z['row'][m]]); y0, x0 = z['yx'][m]; n, J = cv2.connectedComponents((lab == 1).astype(np.uint8), connectivity=8); w = J[y0:y0 + N, x0:x0 + N]; c = np.unique(w[z['sd'][m] <= 0]); no('bank outline is not one joined mark of the label', len(c) != 1 or c[0] == 0 or (J == c[0]).sum() != (z['sd'][m] <= 0).sum()); lt = np.array(S.t[S.row[z['row'][m]]]); M_ = J == c[0]; no('closed or strong px at the mark', (wall(S, int(z['row'][m]), lab, lt) & touch(M_)).any()); no('no stroke', form(M_) < FORM); no('faint mark', np.median(lt[M_]) < 208); no('mark under 1,000 or over 60,000', not 1000 <= (J == c[0]).sum() <= 60000); K = FL[f](w == c[0]); s = z['at'][m][j - 1]; no('spot under the outline not bare in the label', (lab[s[0]:s[0] + N, s[1]:s[1] + N][z['sd'][m] <= 0] != 0).any()); ink[y:y + N, x:x + N] |= K; v = S.scan(z['row'][m], y0, y0 + N, x0, x0 + N).astype(np.float32); r = (z['sd'][m] > 6) & (z['sd'][m] <= 16) & ~z['bad'][m]; own.append(v[:, z['sd'][m] <= 0].mean(1) - v[:, r].mean(1))
        no('ink label outside the marks', ((ya == 1) & ~ink).any()); no('ink label missing', (ink & seen & (ya != 1)).any()); d = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5); far = d > 6.5; no('ground changed beyond 6 px', (a[:, far] != g[:, far]).any() or (b[:, far] != g[:, far]).any()); no('ink in the twin', (yb == 1).any()); no('twin not bare under the ink', (yb[ya == 1] != 0).any()); f2 = d > 13; no("label beyond 13 px not the ground's", (ya[f2] != np.where(seen, gy, 255)[f2]).any() or (yb[f2] != np.where(seen, gy, 255)[f2]).any()); no('6 to 11 px round the mark not unknown', (ya[(d > 0) & (d < 11)] != 255).any()); no('ink on closed or unknown ground', (gy[ink] != 0).any()); no('bare label in a hole', (ya[~seen] != 255).any() or (yb[~seen] != 255).any()); no('same crop', np.array_equal(a, b)); D.append(((a.astype(np.float32) - b)[:, ya == 1]).mean(1)); r = (d > 6) & (d <= 16) & seen; zero.append(a[:, ya == 1].mean(1) - a[:, r].mean(1))
    no('md5s', md5(out + '/x.npy') != I['x_md5'] or md5(out + '/y.npy') != I['y_md5'] or md5(GR[side] + '/x.npy') != GMD[side]); no('pair numbers', (P[::2] != np.arange(1, len(P), 2)).any() or (P[1::2] != -1).any()); u = np.bincount(L[:, 2].astype(int)); no('a mark more than twice', u.max() > 2); e = lambda A: ' '.join(f'{p:+.1f}({2 * q:.1f})' for p, q in ((np.mean([v[a:b].mean() for v in A]), np.std([v[a:b].mean() for v in A]) / len(A) ** .5) for a, b in ((0, 4), (4, 8), (8, 11), (11, 14), (14, 17))))
    print('faults', bad, '| ALL 0' if not any(bad.values()) else '| FAULTS'); print(len(X) // 2, 'pairs,', len(L), 'marks laid,', (u > 0).sum(), 'different, most', u.max()); print('grey by layers 0-3 4-7 8-10 11-13 14-16, two errors\n  ink less twin', e(D), '\n  ink less its surroundings, laid', e(zero), '\n  the same marks in their own place, raw', e(own), f'\npeak {peak():.2f} GB')
if __name__ == '__main__': dict(bank=bank, make=make, look=look)[sys.argv[1]](*sys.argv[2:])
