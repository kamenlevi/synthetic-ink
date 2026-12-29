"""check_pack.py: p4pack.py's scan and label code against windows that today's readers already learn from (half P4A = kit_P4B, training half). Local files only."""
import sys, json, os, time, resource, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import p4pack as P; from concurrent.futures import ThreadPoolExecutor
T9 = 'DISK/paris4_places'; K = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; M = json.load(open(K + '/MANIFEST_V5.json'))['windows']; ST = json.load(open(K + '/STORES.json'))['stores']; ok = 0; T = np.load(K + '/t_0.npy', mmap_mode='r'); Sv = np.load(K + '/sv_0.npy', mmap_mode='r')
segs = sorted({w['seg'] for w in M}); pick = [[w for w in M if w['seg'] == s][k] for s in segs for k in (1, -2)][:int(sys.argv[1])]
with ThreadPoolExecutor(4) as ex:
    for w in pick:
        s = w['seg']; z = json.load(open(f'{T9}/meta/{s}/zarray2.json')); _, H2, W2 = z['shape']; oy, ox = w['y0'] * P.R, w['x0'] * P.R; t0 = time.time()
        def get(k, a, b):
            f = f"{T9}/ct/{s}/{k[2:]}"
            if not os.path.exists(f): return None
            with open(f, 'rb') as g: g.seek(a); return g.read(b - a)
        v, miss = P.scan('x', oy, ox, H2, W2, ex, get); t1 = time.time(); same = P.md5b(v) == w['md5_sv17']; q = np.abs(v.astype(int) - Sv[ST[w['win']][1]].astype(int)); print(w['win'], 'scan', 'SAME md5' if same else f'max gap {q.max()}, px differing {(q > 0).mean():.5f}', 'missing files', miss, f'{t1 - t0:.1f} s', flush=True)
        d = f'{T9}/teacher/{s}/ink-detection'; f = f'{d}/{os.listdir(d)[0]}'
        def gt(k, a, b):
            with open(k, 'rb') as g: g.seek(a); return g.read(b - a)
        try: tif = P.Tif(f, gt)
        except SystemExit as e: print('  label: not tiled deflate here:', e); ok += same; continue
        st = 1024 * 9.362 / 2.4; n = tif; t = P.shrink(n, oy * 4, ox * 4, 9.362 / 2.4, 9.362 / 2.4, ex); m = T[ST[w['win']][1]]; q = np.abs(t.astype(int) - m.astype(int)); print('  label: map size', tif.H, tif.W, 'level 2 x 4 =', H2 * 4, W2 * 4, '| max gap', q.max(), 'mean', q.mean().round(4), 'ink px differing', int(((t >= 128) != (m >= 128)).sum()), 'of', int((m >= 128).sum()), f'{time.time() - t1:.1f} s', flush=True); ok += same
print(ok, 'of', len(pick), 'scans byte for byte the same; peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
