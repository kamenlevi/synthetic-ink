"""nt3.py (lab ownink, 24 Dec, evening): does made ink WITH THE REAL MARK teach the winner's net? The inner numbers of nt.py, on windows of PHerc 0139 that neither count before has judged.
  nt3.py pool      every stroke on the ten sheets the net never learned: crop, height, side -> nt3/pool.json
  nt3.py cut       real crops, 200 bare hosts a side, six kinds of made ink on each host and its untouched twin -> nt3/ARM.npy, ARM_l.npy
  nt3.py check | dry | card SECONDS"""
import os, sys, json, time; H = 'LABS/ownink'; sys.path[:0] = [H, f'{H}/made']; os.environ.setdefault('OMP_NUM_THREADS', '1'); import numpy as np, own as O; from scipy.spatial import cKDTree as Tree; N = f'{H}/nt3'; BIG = 'DISK/Prizes/OWNINK/NT3'; T = 128; GEO = 'LABS/TUNERS/data/geom'; LOW, HIGH = 5136, 5324; M_ = {}; HOSTS = 200
def pts(n, y, x):
    """scan coordinates (last = height) of px y, x of a window"""
    s = n['seg']
    if s not in M_: z = np.load(f'{GEO}/PHerc0139_{s}.npz'); M_[s] = z['X'].astype('f4'), [int(v) for v in z['canvas']]
    X, c = M_[s]; i = np.clip(((n['y0'] + y) * X.shape[0] / c[0]).astype(int), 0, X.shape[0] - 1); j = np.clip(((n['x0'] + x) * X.shape[1] / c[1]).astype(int), 0, X.shape[1] - 1); return X[i, j]
g8 = np.arange(4, 1024, 8); gy, gx = (a.ravel() for a in np.meshgrid(g8, g8, indexing='ij'))
def crop3(n, y, x, size=T): g = np.arange(4, size, 12); a, b = (q.ravel() for q in np.meshgrid(g, g, indexing='ij')); q = pts(n, y + a, x + b); return q[(q > 0).all(-1)]
side = lambda q: None if len(q) < 60 else 'low' if q[:, 2].max() <= LOW else 'high' if q[:, 2].min() >= HIGH else None
def windows():
    """clean sheets; second: windows whose PAPYRUS is out of bounds by place, whatever pack shows it: the 30 judge windows of NT2 and the nine windows of these sheets INKPHYSICS holds shut (LIST79)"""
    R = json.load(open(f'{H}/pool3.json')); shut = {('new139up', q[0]) for q in json.load(open(f'{H}/../inkphysics/out/LIST79.json'))}; out = lambda r: r['judge'] or (r['p'], r['i']) in shut; return [r for r in R if not out(r)], [r for r in R if out(r)]
def names(): return {p: json.load(open(f'{O.A}/{p}/names.json')) for p in ('y139a', 'y139b', 'y139c', 'y139d', 'new139up')}
def pool():
    t = time.time(); os.makedirs(f'{BIG}/r', exist_ok=True); W, old = windows(); NM = names(); spent = Tree(np.concatenate([(lambda q: q[(q > 0).all(-1)])(pts(NM[r['p']][r['i']], gy, gx)) for r in old])); rows = []; kept = []; why = dict(view=0, bare=0, height=0, spent=0, twice=0)
    for r in W:
        if r['marks'] == 0 and r['ink'] < 600: continue
        w = O.Win(r['p'], r['i']); n = NM[r['p']][r['i']]; g = np.random.default_rng([31, r['i'], len(r['p']), ord(r['p'][-1])])
        for p in O.pieces(w):
            at = None
            for _ in range(12):
                a = O.view(p, g)
                if a is not None and (O.inner(w.b[a[0]:a[0] + T, a[1]:a[1] + T]) == 0).sum() >= 1500: at = a; break
            if at is None: why['view'] += 1; continue
            q = crop3(n, *at); s = side(q)
            if s is None: why['height'] += 1; continue
            if np.isfinite(spent.query(q, distance_upper_bound=12)[0]).any(): why['spent'] += 1; continue
            c = np.median(pts(n, p.at[:, 0], p.at[:, 1]), 0)
            if kept and Tree(np.array(kept)).query(c)[0] < 25: why['twice'] += 1; continue
            kept.append(c); rows.append(dict(p=r['p'], i=r['i'], w=r['w'], y=int(at[0]), x=int(at[1]), k=int(p.k), n=int(p.n), side=s, even=r['even'], open=r['open'], z=[int(q[:, 2].min()), int(q[:, 2].max())]))
    json.dump(rows, open(f'{N}/pool.json', 'w')); print('POOL', len(rows), 'strokes; left out', why, f'{time.time() - t:.0f} s')
    for s in ('low', 'high'): q = [r for r in rows if r['side'] == s]; print(s, len(q), 'strokes,', len({(r['p'], r['i']) for r in q}), 'windows, windings', {w: sum(r['w'] == w for r in q) for w in sorted({r['w'] for r in q})}, '; on even sheets', sum(r['even'] for r in q), 'in', len({(r['p'], r['i']) for r in q if r['even']}), 'windows; new to INKPHYSICS\' open list', len({(r['p'], r['i']) for r in q if not r['open']}), 'windows')
KINDS = dict(both=('both', 1.), film=('film', 1.), nf=('nf', 1.), seam=('seam', 1.), fmov=('film+moved', 1.), lot=('lot', None))          # lot: the food's form: film + loosened or smooth patches, by lot, dose from a third to full
def ready(k, V, L): np.save(f'{BIG}/{k}.tmp.npy', V); os.replace(f'{BIG}/{k}.tmp.npy', f'{BIG}/{k}.npy'); np.save(f'{BIG}/{k}_l.npy', L)
def real():
    """every stroke of the pool once: its crop; other ink in the crop is unknown when it teaches (_l), known when it judges (_j)"""
    R = json.load(open(f'{N}/pool.json')); V = np.zeros((len(R), 17, T, T), np.uint8); L, J = np.zeros((len(R), T, T), np.uint8), np.zeros((len(R), T, T), np.uint8); last = None
    for i, r in enumerate(R):
        if last != (r['p'], r['i']): w = O.Win(r['p'], r['i']); O.pieces(w); last = (r['p'], r['i'])
        c = np.s_[r['y']:r['y'] + T, r['x']:r['x'] + T]; V[i] = w.cut(r['y'], r['x']); J[i] = w.b[c]; L[i] = np.where((w.b[c] == 1) & (w.lab[c] != r['k']), 255, w.b[c])
    np.save(f'{BIG}/real_j.npy', J); ready('real', V, L); print('REAL CUT', len(R), flush=True)
def spots(r, s, NM, spent, g, most=10):
    """one window, looked at once: up to `most` bare squares of 176 px on side s, 100 voxels apart, with the sheet's face found on .8 of the middle"""
    import face2
    w = O.Win(r['p'], r['i']); n = NM[r['p']][r['i']]; ink = O.edt(w.b != 1) if (w.b == 1).any() else np.full(w.b.shape, 999.); ok = (w.b == 0) & (ink > 24); C = np.pad(ok.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1); e = np.arange(0, 1024 - 176 + 1, 8); f = (C[np.ix_(e + 176, e + 176)] - C[np.ix_(e, e + 176)] - C[np.ix_(e + 176, e)] + C[np.ix_(e, e)]) / 176 ** 2; at = np.argwhere(f > .97) * 8; out = []
    for y, x in at[g.permutation(len(at))[:60]]:
        q = crop3(n, y, x, 176)
        if side(q) != s or any(np.linalg.norm(np.median(q, 0) - o[2]) < 100 for o in out) or np.isfinite(spent.query(q, distance_upper_bound=12)[0]).any(): continue
        P = np.array(w.v[:, y:y + 176, x:x + 176])
        if np.isfinite(face2.half(P, 78.)[0])[40:136, 40:136].mean() < .8: continue
        out.append((int(y), int(x), np.median(q, 0), P, np.array(w.b[y:y + 176, x:x + 176]), (int(q[:, 2].min()), int(q[:, 2].max()))))
        if len(out) == most: break
    return out
def outline(g, face):
    """an outline of its own that no letter has (strokes.py, INKPHYSICS), 24 px off the edge, 900 to 5,500 px in the 96 px that count, face found on .8"""
    import strokes as ST
    for _ in range(20):
        o = ST.one(g, 360) > 0; h, k = o.shape; ya, xa = int(g.integers(max(24, 88 - h // 2 - 24), max(25, 88 - h // 2 + 25))), int(g.integers(max(24, 88 - k // 2 - 24), max(25, 88 - k // 2 + 25))); z = np.zeros((176, 176), bool); o = o[:max(0, 152 - ya), :max(0, 152 - xa)]; z[ya:ya + o.shape[0], xa:xa + o.shape[1]] = o; v = O.inner(z[24:152, 24:152])
        if 900 <= v.sum() <= 5500 and face[z].mean() >= .8: return z
def hosts(s):
    """HOSTS bare pieces of 176 px on one side, at most 4 a window, 100 voxels apart, 24 px or more from ink, off the judge papyrus of NT2"""
    import made as MD, form as FM, face2; t = time.time(); W, old = windows(); NM = names(); spent = Tree(np.concatenate([(lambda q: q[(q > 0).all(-1)])(pts(NM[r['p']][r['i']], gy, gx)) for r in old])); g = np.random.default_rng([77, s == 'high']); W = [r for r in W if r['bare'] > 60000 and r['z'] and (r['z'][0] <= LOW - 150 if s == 'low' else r['z'][1] >= HIGH + 150)]; Q = [(r, spots(r, s, NM, spent, g)) for r in W]; print(s, len(W), 'windows looked at,', sum(len(q) > 0 for _, q in Q), 'with room,', sum(min(len(q), 4) for _, q in Q), f'places at most 4 a window, {time.time() - t:.0f} s', flush=True)
    pick, seen = [], []
    for cap in (4, 5, 6, 8):          # more than 4 a window only where the side has too little room
        if len(pick) == HOSTS: break
        for turn in range(10):
            for j in g.permutation(len(Q)):
                r, q = Q[j]
                if len(pick) == HOSTS or turn >= len(q) or sum(k[0] is r for k in pick) >= cap or (seen and Tree(np.array(seen)).query(q[turn][2])[0] < 100): continue
                m = outline(g, np.isfinite(face2.half(q[turn][3], 78.)[0]))
                if m is not None: pick.append((r, q[turn], m)); seen.append(q[turn][2])
        print(s, len(pick), 'hosts at most', cap, 'a window', flush=True)
    print(s, len(pick), 'hosts in', len({(k[0]['p'], k[0]['i']) for k in pick}), 'windows', f'{time.time() - t:.0f} s', flush=True); assert len(pick) == HOSTS; A = {k: (np.zeros((HOSTS, 17, T, T), np.uint8), np.full((HOSTS, T, T), 255, np.uint8)) for k in (*KINDS, 'twin')}; rec = []; c = np.s_[24:152, 24:152]
    for i, (r, (y, x, _, P, lab, z), m) in enumerate(pick):
        dose = float(g.uniform(1 / 3, 1)); sd = int(g.integers(1 << 30)); patch = bool(g.random() < .5); ch = {}
        for k, (kind, d) in KINDS.items(): kd = ('nf' if patch else 'both') if kind == 'lot' else kind; e = dose if d is None else d; V, o = FM.seam(P, m, pick[(i + 1) % HOSTS][1][3]) if kd == 'seam' else FM.lay(P, m, e, np.random.default_rng(sd)) if kd == 'nf' else MD.lay(P, m, e, np.random.default_rng(sd), kd); A[k][0][i] = V[:, 24:152, 24:152]; A[k][1][i] = np.where(lab != 0, 255, o)[c]; ch[k] = round(float(np.abs(V.astype(int) - P)[:, m].mean()), 3)
        A['twin'][0][i] = P[:, 24:152, 24:152]; A['twin'][1][i] = np.where(lab != 0, 255, 0)[c]; rec.append(dict(p=r['p'], i=r['i'], w=r['w'], y=y + 24, x=x + 24, side=s, dose=round(dose, 3), lot='nf' if patch else 'both', px=int(m.sum()), change=ch, z=z))
        if i % 25 == 24: print(s, i + 1, 'laid', f'{time.time() - t:.0f} s', flush=True)
    np.savez_compressed(f'{N}/outlines_{s}.npz', m=np.packbits(np.array([k[2] for k in pick]))); [ready(f'{k}_{s}', *A[k]) for k in A]; json.dump(rec, open(f'{N}/hosts_{s}.json', 'w')); print('HOSTS CUT', s, f'{time.time() - t:.0f} s')
arms = lambda: ['real'] + [f'{k}_{s}' for k in ('twin', 'both', 'fmov', 'seam', 'lot', 'nf', 'film') for s in ('low', 'high')]
E9 = 'LABS/inkphysics/big/CARD/epoch9.safetensors', 'ffffbf4fcb2f1eb91940a6899366cd0d22b2ea03987270d07dPLACE_B205dbd91145'          # the winner's first release: learned only 0814, 0841, 0009B (its maker's README); read only, never copied off this Mac
def net_of(net, dev):
    """lab copy's inner.py with the winner's net ('soft') or its first release ('e9'), and a check of it: stored answers of the processor, largest gap"""
    sys.path[:0] = ['LABS/copy', 'LABS/checks/work/runon/studio']; import inner as I
    if net == 'soft': n = I.Inner(dev); return n, lambda: I.control(n)
    import hashlib, studio; assert net == 'e9' and hashlib.sha256(open(E9[0], 'rb').read()).hexdigest() == E9[1], "not the maker's file"; studio.WEIGHTS = E9[0]; n = I.Inner(dev); z = f'{N}/CTL_e9.npz'
    def check(): q = np.load(z); e = max(float(np.abs(n(q['v'][i:i + 1], False)[0] - q['p'][i:i + 1]).max()) for i in range(len(q['v']))); print('control windows of epoch 9, largest gap', round(e, 5), flush=True); return e
    return n, check
def control9():
    """four real crops through epoch 9 on the processor: what the card has to give again"""
    import torch; torch.set_num_threads(1); n, _ = net_of('e9', 'cpu'); v = np.array(np.load(f'{BIG}/real.npy', mmap_mode='r')[[5, 300, 600, 900], :16]); p = np.concatenate([n(v[i:i + 1], False)[0] for i in range(4)]); np.savez(f'{N}/CTL_e9.npz', v=v, p=p); print('CONTROL9 STORED', p.shape, 'chances from', p.min().round(3), 'to', p.max().round(3))
def card(sec, net='soft', out=None):
    """on the graphics card, only inside the queue's turn (ntcard3.sh): nt.card with a choice of net; answers -> r (soft) or r_e9. Goes on where it stopped"""
    import nt, glob; t = time.time(); assert os.path.exists(f'{N}/GO.txt'), 'REFUSED: no pass stored in nt3/GO.txt'; R = out or f"{BIG}/{'r' if net == 'soft' else 'r_e9'}"; os.makedirs(R, exist_ok=True); n, check = net_of(net, 'mps'); assert check() < .01, 'control windows off, nothing read'; c = 0; full = False; D = json.load(open(f'{N}/READ.json'))
    for a in arms():
        V = np.load(f'{BIG}/{a}.npy', mmap_mode='r'); I = np.array(D['real']) if a == 'real' else np.arange(D['hosts'])
        for i in range(0, len(I), 10):
            f = f'{R}/{a}_{i:04d}.npz'
            if os.path.exists(f): continue
            if time.time() - t > sec: full = True; break
            v = np.stack([V[k, :16] for k in I[i:i + 10]]); q = [n(v[j:j + 4]) for j in range(0, len(v), 4)]; r = np.concatenate([x[1] for x in q]); assert np.isfinite(r).all(), (a, i); nt.put(f + '.wait', r, np.concatenate([x[0] for x in q])); c += len(v)
        print(time.strftime('%T'), a, len(I), round((time.time() - t) / max(c, 1), 3), 's a window', flush=True)
        if full: break
        if a == 'real':                      # A2: the look after a quarter, one number, one way to stop
            import ntcount3 as C; y = C.look(sorted(glob.glob(f'{R}/real_[0-9][0-9][0-9][0-9].npz*'))); print(time.strftime('%T'), f'LOOK: 200 other real strokes less 38 {y:+.4f}', flush=True)
            if y <= .003: print('HOPELESS BY A2: the yardstick itself sees nothing, the card goes back'); break
    assert check() < .01, 'control windows off AFTER, the .wait files stay unnamed'; W = glob.glob(f'{R}/*.npz.wait'); [os.replace(f, f[:-5]) for f in W]; print('NT3 CARD', net, 'STOPPED BY ITS CLOCK, goes on in a second turn' if full else 'DONE', c, 'windows', round(time.time() - t), 's')
def dry(): import nt; nt.N, nt.arms = BIG, arms; nt.dry()
if __name__ == '__main__': a = sys.argv; hosts(a[2]) if a[1] == 'hosts' else card(int(a[2]), a[3]) if a[1] == 'card' else dict(pool=pool, real=real, dry=dry, control9=control9)[a[1]]()
