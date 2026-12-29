""""""
import hashlib, io, json, os, re, sys, zipfile; import cv2, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); kit, ink, out = sys.argv[1:4]; md5 = lambda b: hashlib.md5(b).hexdigest(); rd = lambda p: open(p, 'rb').read(); os.makedirs(out, exist_ok=True); F = {}
sp = json.loads(rd(f'{kit}/SPLIT3.json')); tr = set(sp['cells']['1B']['train']); te = set(sp['cells']['1B']['test']); M = json.loads(rd(f'{kit}/A3_MANIFEST_V5.json')); st = json.loads(rd(f'{kit}/A3_STORES.json'))['stores']; full = [w['win'] for w in M['windows'] if w['fold'] == 1 and w['part'] == 'train']; W = [w for w in M['windows'] if w['win'] in tr]; names = [w['win'] for w in W]; assert len(names) == len(tr) == 58 and not tr & te and all(w['fold'] == 1 and w['part'] == 'train' for w in W)
I = np.load(f'{ink}/ink_1B/ITEMS3_1B.npz')['items']; s = {full[i] for i in I[:, 3]}; assert s <= tr; src = [n for n in full if n in s]
L = np.load(f'{kit}/LABELS_A3.npz'); at = [st[n][1] for n in names]; o, t = L['o_1'], L['t_1']; off = np.cumsum([0] + [int(o[i + 1] - o[i]) for i in at]); np.savez(f'{out}/LABELS_1B.npz', o=off, t=np.concatenate([t[o[i]:o[i + 1]] for i in at]), pap=L['pap_1'][at])
F['MANIFEST_V5.json'] = json.dumps({'windows': W}); F['STORES.json'] = json.dumps({'stores': {n: ['1', k] for k, n in enumerate(names)}, 'files': {}}); F['SPLIT_1B.json'] = json.dumps(dict(cell='1B', train=sorted(tr), src=src, from_split=md5(rd(f'{kit}/SPLIT3.json')))); J = json.loads(rd(f'{kit}/FETCH_A3.json')); F['FETCH_1B.json'] = json.dumps(dict(what='public TRAIN windows of cell 1B, its training half only', layers=J['layers'], windows=[w for w in J['windows'] if w['win'] in tr])); assert len(json.loads(F['FETCH_1B.json'])['windows']) == 58
F['FOLDS.json'] = rd(f'{kit}/FOLDS.json'); F['LICENSE_villa.txt'] = rd(f'{kit}/LICENSE_villa.txt')
C = {n: b for z in [zipfile.ZipFile(f'{kit}/code3.bin')] for n in z.namelist() if not n.endswith('/') for b in [z.read(n)]}; q = rd(f'{H}/pod3d.py').decode(); EX = re.findall(r"'(proxy4/[\w/]+\.py)': \('([0-9a-f]{32})'", q); assert len(EX) == 13
for n, h in EX:                                                                                  # the very files the checker checked inside pod3d.py bfba5cfd, read from disk against the md5s it names
    v = rd(f'{H}/../../{n}'); assert md5(v) == h, n
    C['code/' + n] = v
C['code/proxy4/next/ka_child.py'] = rd(f'{H}/ka_child.py'); b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in sorted(C): z.writestr(zipfile.ZipInfo(n, (2026, 12, 17, 0, 0, 0)), C[n], zipfile.ZIP_DEFLATED)
F['KA_CODE.bin'] = b.getvalue(); F['CODE_MD5.json'] = json.dumps({n: md5(v) for n, v in sorted(C.items())}, indent=1)
for n, v in F.items(): open(f'{out}/{n}', 'wb').write(v if isinstance(v, bytes) else v.encode())
if os.path.exists(f'{out}/REF.npz'): F['REF.npz'] = 1
json.dump({n: md5(rd(f'{out}/{n}')) for n in sorted([*F, 'LABELS_1B.npz'])}, open(f'{out}/MANIFEST.json', 'w'), indent=1); print('MANIFEST', md5(rd(f'{out}/MANIFEST.json')), {n: os.path.getsize(f'{out}/{n}') for n in sorted([*F, 'LABELS_1B.npz', 'MANIFEST.json'])}, '| scrolls', {k: sum(w['sample'] == k for w in W) for k in {w['sample'] for w in W}}, '| source windows', len(src))
