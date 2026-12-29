"""dry_real1.py DIR: a made-up public bucket for REAL1's dry run on this Mac, and the list and masks that go with it. No download. The made-up pieces are stitched from windows that today's pack holds (cell 0B's training half), so the fetch can be proven against the pack.
DIR/bucket (served by python's own http.server), DIR/TRAIN_0139.json, DIR/MASKS_0139.npz -> then mklist_real1.py, mkkit_real1.py and pod_real1.py run on them exactly as for the real thing."""
import sys, os, json, re, numpy as np, cv2, tifffile
F = 'LABS/first_painters/'; P = f'{F}/data/cgen5/pack'; out = sys.argv[1]; M = json.load(open(f'{P}/MANIFEST_V5.json'))['windows']; st = json.load(open(f'{P}/STORES.json'))['stores']; half = set(json.load(open(f'{F}/data/proxy4/grounds/full255/SPLIT3.json'))['cells']['0B']['train']); S = {s['seg']: s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['sample'] == 'PHerc0139'}
sv, t, pap = (np.load(f'{P}/{x}_0.npy', mmap_mode='r') for x in ('sv', 't', 'pap')); K = [q for q in M if q['win'] in half and q['sample'] == 'PHerc0139' and q['labels'] == 'full']; row = lambda q: st[q['win']][1]
by = {}; [by.setdefault(q['seg'], []).append(q) for q in K if q['y0'] <= 5120 and q['x0'] <= 9216]; segs = sorted(by, key=lambda s: -len(by[s]))[:4]; allw = {(q['seg'], q['y0'], q['x0']) for q in M}; r = np.random.default_rng(5); T, Z = [], {}
for s in segs:
    H, X = 6 * 1024 + 200, 10 * 1024 + 77; full = np.zeros((28, H, X), np.uint8); tm = np.zeros((H, X), np.uint8); use = {(q['y0'], q['x0']): q for q in by[s]}; free = [(y, x) for y in range(0, H - 1023, 1024) for x in range(0, X - 1023, 1024) if (s, y, x) not in allw]
    new = [free[i] for i in r.permutation(len(free))[:4]]
    for (y, x), q in list(use.items()) + [(c, K[int(r.integers(len(K)))]) for c in new]: full[6:23, y:y + 1024, x:x + 1024] = sv[row(q)]; tm[y:y + 1024, x:x + 1024] = t[row(q)]
    root = f"{out}/bucket/{S[s]['sv'].rstrip('/')}"; os.makedirs(root + '/0', exist_ok=True); json.dump(dict(zarr_format=2, shape=[28, H, X], chunks=[28, 128, 128], dtype='|u1', compressor=None, filters=None, order='C', fill_value=0, dimension_separator='/'), open(root + '/0/.zarray', 'w'))
    for i in range(-(-H // 128)):
        for j in range(-(-X // 128)):
            c = full[:, i * 128:i * 128 + 128, j * 128:j * 128 + 128]
            if c.any(): d = np.zeros((28, 128, 128), np.uint8); d[:, :c.shape[1], :c.shape[2]] = c; os.makedirs(f'{root}/0/0/{i}', exist_ok=True); open(f'{root}/0/0/{i}/{j}', 'wb').write(d.tobytes())
    f = f"{out}/bucket/{S[s]['t1']}"; os.makedirs(os.path.dirname(f), exist_ok=True); tifffile.imwrite(f, cv2.resize(tm, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    for k, (y, x) in enumerate(new + [free[-1]]): m = np.ones((1024, 1024), bool); m[:int(r.integers(0, 500))] = False; m[:, 900:] = False; T.append(dict(seg=s, y0=y, x0=x, spot=f'{s[-6:]}_{k}')); Z[f'{s}_{y}_{x}'] = np.packbits(m, axis=-1)
json.dump(T, open(f'{out}/TRAIN_0139.json', 'w')); np.savez_compressed(f'{out}/MASKS_0139.npz', **Z); print('MADE UP', len(segs), 'pieces,', len(T), 'windows listed (one a piece is empty),', sum(len(by[s]) for s in segs), 'known windows inside')
