"""fetch28.py (lab depth, 24 Dec 2026): all 28 layers of 48 open places of PHerc 0139 (512 px, 9.362 um), from the public store, for planted depth errors. Only places of the open pack y139a; px the pack shuts are set to 0 in all 28 layers before anything is kept; the pack's own 17 layers must come back byte for byte. No label is made here, the pack's b0 is cut alongside.  -> pub/P139_<i>.npz (v28, b, seg, y, x)"""
import os, sys, json, time; sys.dont_write_bytecode = True; os.environ.setdefault('OMP_NUM_THREADS', '1'); LB = 'LABS/'; sys.path[:0] = [f'{LB}/real3b', f'{LB}/scrolls/code', f'{LB}/realp4/code']; import numpy as np, getyes2 as Y; from concurrent.futures import ThreadPoolExecutor as TP
H = os.path.dirname(os.path.abspath(__file__)); D = 'DISK/Prizes/atra9/y139a'; N, W, K = 48, 512, 28; t0 = time.time()
J = json.load(open(f'{D}/names.json')); v = np.load(f'{D}/v.npy', mmap_mode='r'); b = np.load(f'{D}/b0.npy', mmap_mode='r'); g = np.random.default_rng(1224); by = {}
for i in g.permutation(len(J)): by.setdefault(J[i]['seg'], []).append(int(i))
order = [q[k] for k in range(max(map(len, by.values()))) for q in by.values() if k < len(q)]; pick = []          # round robin over the segments
for i in order:
    if len(pick) == N: break
    s = np.asarray(b[i][::8, ::8]); best = None
    for y in range(0, 513, 128):
        for x in range(0, 513, 128):
            c = s[y // 8:y // 8 + 64, x // 8:x // 8 + 64]; a, z = (c == 1).mean(), (c == 0).mean(); q = min(a, z)
            if best is None or q > best[0]: best = (q, y, x)
    if best[0] >= .12: pick.append((i, best[1], best[2]))
print(len(pick), 'places on', len({J[p[0]]['seg'] for p in pick}), 'segments', round(time.time() - t0), 's', flush=True); M = {}; bad = 0
with TP(48) as ex:
    for n, (i, y, x) in enumerate(pick):
        f = f'{H}/pub/P139_{n:02d}.npz'
        if os.path.exists(f): continue
        q = J[i]; assert q['canvas'] == 'new render -t2'; w = (q['seg'], q['y0'], q['x0']); p = Y.path('0139', q['seg'], 'layers-zarr', Y.CFG['0139']['ren'], '-t2.zarr'); m = M.get(p) or M.setdefault(p, Y.meta(p)); assert m['shape'][0] == K, m['shape']; first = q['first_layer']; a = Y.layers17(p, m, q['Y'] + y, q['X'] + x, ex, 0, W, K); o = np.asarray(v[i, :, y:y + W, x:x + W]); shut = (o == 0).all(0); a[:, shut] = 0; same = np.array_equal(a[first:first + 17], o)
        if not same: bad += 1; print(n, w, 'NOT the pack\'s layers, left out', flush=True); continue
        np.savez(f + '.tmp.npz', v28=a, b=np.asarray(b[i, y:y + W, x:x + W]), first=first, seg=q['seg'], win=i, y=y, x=x); os.replace(f + '.tmp.npz', f)
        if n % 8 == 0: print(n, round(time.time() - t0), 's', Y.NB[0] // 10**6, 'MB', flush=True)
print('FETCH DONE', len(os.listdir(f'{H}/pub')), 'places, refused', bad, Y.NB[0] // 10**6, 'MB', round(time.time() - t0), 's')
