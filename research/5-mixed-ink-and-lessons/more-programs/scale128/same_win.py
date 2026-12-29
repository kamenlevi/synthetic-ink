"""same_win.py (lab scale128): does kg/win.py (one neutral file for the free cards) write the same bytes as the checked road, realp4/code/p4pack.py c2898bbe 'fetch' followed by kg/marks.py 'pack'? A made-up bucket with two pieces, closed cells, a second map, missing files, a window with too few marks and one with too little papyrus. Nothing is downloaded. Never goes up.
  python same_win.py"""
import sys, os, json, hashlib, tempfile, shutil, struct, zlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [f'{H}/../kg', 'LABS/realp4/code']
import numpy as np, cv2, p4pack as P, win as X, marks as M
md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); md(P.__file__) == 'c2898bbe' or md(P.__file__).startswith('c2898bbe') or sys.exit('another p4pack.py'); g = np.random.default_rng(11); d = tempfile.mkdtemp(dir=os.environ.get('TMPD')); root = 'PHercParis4/segments/'; NS, BLOCK = P.NS, P.BLOCK; files, base, L = {}, {}, []
def tif(a):
    t = 1024; ny, nx = -(-a.shape[0] // t), -(-a.shape[1] // t); Q = [zlib.compress(np.pad(a[i * t:(i + 1) * t, j * t:(j + 1) * t], ((0, t - min(t, a.shape[0] - i * t)), (0, t - min(t, a.shape[1] - j * t)))).tobytes(), 1) for i in range(ny) for j in range(nx)]; o = 8; off = []
    for p in Q: off.append(o); o += len(p)
    n = len(Q); A = struct.pack(f'<{n}I', *off); B = struct.pack(f'<{n}I', *map(len, Q)); E = [(256, 4, 1, a.shape[1]), (257, 4, 1, a.shape[0]), (258, 3, 1, 8), (259, 3, 1, 32946), (322, 4, 1, t), (323, 4, 1, t), (324, 4, n, o), (325, 4, n, o + len(A))]; return b'II' + struct.pack('<HI', 42, o + len(A) + len(B)) + b''.join(Q) + A + B + struct.pack('<H', len(E)) + b''.join(struct.pack('<HHI', *q[:3]) + (struct.pack('<HH', q[3], 0) if q[1] == 3 else struct.pack('<I', q[3])) for q in E) + bytes(4)
masks, pieces = {}, []
for k, seg in enumerate(('20990101', '20990102')):
    H2, W2 = BLOCK + 60, 3 * BLOCK + 17 * k; H0, W0 = H2 * 4, W2 * 4; base[seg] = cv2.resize(g.integers(0, 255, (H2 // 6 + 1, W2 // 6 + 1)).astype(np.uint8), (W2, H2), interpolation=cv2.INTER_CUBIC); z = (1., 1.07)[k]; m = np.zeros((int(H0 * z), int(W0 * z)), np.uint8); s = np.zeros((int(H0 * 1.31), int(W0 * 1.31)), np.uint8)
    for i in range(400 if k == 0 else 260):
        y, x = int(g.integers(0, m.shape[0] - 400)), int(g.integers(0, m.shape[1] - 400)); a, b = (int(q) for q in g.integers(12, 330, 2)); cv2.ellipse(m, (x + a // 2, y + b // 2), (max(a // 2, 4), max(b // 2, 4)), float(g.integers(0, 180)), 0, 360, int(g.integers(120, 256)), -1)
        if i % 3 == 0: cv2.circle(s, (int(x * 1.31 / z), int(y * 1.31 / z)), int(g.integers(5, 90)), int(g.integers(100, 256)), -1)
    if k: m[:, -4 * BLOCK:] = 0          # its last window has no marks
    files[f'{root}{seg}/a.tif'] = tif(cv2.GaussianBlur(m, (0, 0), 3)); files[f'{root}{seg}/b.tif'] = tif(s); sh = (H0 // 320 + 1, W0 // 80 + 1); op, fr = np.ones(sh, bool), g.random(sh) > .06
    if k == 0: fr[:, -int(BLOCK / 20 * .9):] = False          # its last window shows too little that may be used
    masks[f'{seg}|open'], masks[f'{seg}|free'] = np.packbits(op, axis=-1), np.packbits(fr, axis=-1); pieces.append(dict(seg=seg, sv=f'{root}{seg}/v.zarr', new=f'{root}{seg}/a.tif', sec=f'{root}{seg}/b.tif' if k == 0 else None, canvas=[H0, W0], level2=[H2, W2])); L += [dict(win=f'w{k}{x}', p=k, by=0, bx=x) for x in range(3)]
np.savez(f'{d}/M.npz', **masks); L = [L[i] for i in (3, 0, 4, 2, 1, 5)]; [w.update(rank=10 + i) for i, w in enumerate(L)]; J = dict(masks=dict(file='M.npz', md5=md(f'{d}/M.npz')), faint=False, pieces=pieces, windows=L); json.dump(J, open(f'{d}/A.json', 'w')); json.dump({**J, 'host': 'none', 'root': root}, open(f'{d}/B.json', 'w')); prof = np.exp(-((np.arange(NS) - 54) / 18.) ** 2)
def fake(k, a, e):
    if k in files: return files[k][a:e]
    s = k.split('/')[2]; i, j = map(int, k.split('/')[-2:])
    if (i * 7 + j * 3) % 29 == 5: return None          # a file that isn't there
    q = np.zeros((128, 128), np.float32); c = base[s][i * 128:i * 128 + 128, j * 128:j * 128 + 128]; q[:c.shape[0], :c.shape[1]] = c; return np.clip(np.rint(prof[:, None, None] * q), 0, 255).astype(np.uint8).tobytes()[a:e]
P.fetch(f'{d}/A.json', md(f'{d}/A.json'), f'{d}/s', fake, 2); F = json.load(open(f'{d}/s/FETCHED.json')); M.pack(f'{d}/s', f'{d}/o', 1); X.get(f'{d}/B.json', md(f'{d}/B.json'), f'{d}/n', fake, 2); S = json.load(open(f'{d}/n/sums.json')); a, b = np.load(f'{d}/o/m0.npz'), np.load(f'{d}/n/m0.npz'); same = {f: md(f'{d}/o/{f}') == md(f'{d}/n/{f}') for f in ('v0.npy', 'b0.npy')}; same['m0.npz'] = a.files == b.files and all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a.files)
f = {r['rank'] - 10: r for r in F['windows']}; same['what was left out'] = all(bool(f[i]['why']) == isinstance(S['windows'][str(i)], str) for i in f); same['md5 of scans and maps'] = all(S['windows'][str(i)][:2] == [r['md5_sv17'], r['md5_t']] and abs(S['windows'][str(i)][3] - r['ink']) < 1e-9 and S['windows'][str(i)][5] == r['missing'] for i, r in f.items() if not r['why']); shutil.rmtree(d)
print({r['win']: r['why'] or 'kept' for r in F['windows']}, '| marks', S['marks'], '| missing files', sum(r.get('missing', 0) for r in F['windows'])); print('SAME BYTES BOTH WAYS' if all(same.values()) else 'NOT THE SAME', same, 'win.py', md(X.__file__), 'marks.py', md(M.__file__)); sys.exit(0 if all(same.values()) else 1)
