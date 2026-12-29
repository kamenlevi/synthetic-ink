""""""
import sys, os, io, json, zipfile, hashlib, shutil; import numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import a3data as A, real3
K, LIC = sys.argv[1:3]; GD = f'{A.GROUND}/full255'; PK = f'{A.S}/data/cgen5/pack'; SL = f'{A.S}/data/proxy4/LIST_ea1.json'; J = real3.sel(SL); SP = json.load(open(f'{GD}/SPLIT3.json')); assert A.md5f(f'{GD}/SPLIT3.json') == J['split_md5'] and A.md5f(f'{PK}/MANIFEST_V5.json').startswith('d5f67027'); assert not os.path.exists(K), 'exists already'; os.makedirs(K)
M = json.load(open(f'{PK}/MANIFEST_V5.json')); ST = json.load(open(f'{PK}/STORES.json'))['stores']; Q = {w['win']: w for w in M['windows']}; half = {c: SP['cells'][c] for c in A.CELLS}; G = {str(f): [w['win'] for w in M['windows'] if w['win'] in {x for c in A.CELLS if c[0] == str(f) for x in half[c]['train']}] for f in (0, 1)} | {'s': sorted(J['windows'])}; assert sum(map(len, G.values())) == 288 == len(set(sum(G.values(), [])))
npy = lambda v: (lambda b: (np.save(b, v), hashlib.md5(b.getvalue()).hexdigest())[1])(io.BytesIO()); U = {}; Z = {}; raw = {}
for k, ns in G.items():
    t, p = [], []
    for n in ns:
        g, i = ST[n]
        for q in ('t', 'pap'): raw.setdefault((q, g), np.load(f'{PK}/{q}_{g}.npy', mmap_mode='r'))
        t.append(A.clean(raw['t', g][i])); p.append(np.asarray(raw['pap', g][i]))
    B = [cv2.imencode('.webp', x, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].ravel() for x in t]; Z |= {f't_{k}': np.concatenate(B), f'o_{k}': np.cumsum([0] + [len(b) for b in B]), f'pap_{k}': np.stack(p)}; U |= {f't_{k}.npy': npy(np.stack(t)), f'pap_{k}.npy': npy(np.stack(p))}
np.savez_compressed(f'{K}/LABELS3.npz', **Z); json.dump(U, open(f'{K}/UNPACKED.json', 'w')); base = {k: v for k, v in M.items() if k not in ('windows', 'inner')} | {'inner': {}}
json.dump(base | dict(windows=[Q[n] for k in '01' for n in G[k]]), open(f'{K}/MANIFEST_V5.json', 'w')); json.dump(dict(stores={n: [k, i] for k in '01' for i, n in enumerate(G[k])}, files={}), open(f'{K}/STORES.json', 'w')); json.dump(base | dict(windows=[Q[n] | dict(fold=0, part='train') for n in G['s']], note='fold and part are placeholders here; the true fold is in LIST_ea1.json'), open(f'{K}/SEL_MANIFEST.json', 'w')); json.dump(dict(stores={n: ['s', i] for i, n in enumerate(G['s'])}, files={}), open(f'{K}/SEL_STORES.json', 'w'))
shutil.copyfile(f'{GD}/SPLIT3.json', f'{K}/SPLIT3.json'); shutil.copyfile(SL, f'{K}/LIST_ea1.json'); F = json.load(open(f'{A.S}/data/cgen5/kit/FETCH5_LIST.json')); assert {w['win'] for w in F['windows']} == set(sum(G.values(), [])); F['what'] = 'A3 steps 3c / 3d: the 255 public TRAIN windows of the four halves + the 33 scoring windows'; assert '0211' not in json.dumps([F['windows'], list(Q.values())]); json.dump(F, open(f'{K}/FETCH3_LIST.json', 'w'), indent=0)
OWN = ('a3data.py', 'stem3.py', 'real3.py', 'flags3.py', 'read3a.py', 'gate3.py', 'fake3.py')
with zipfile.ZipFile(f'{K}/code3.bin', 'w', zipfile.ZIP_DEFLATED) as z:
    for s, d in [(f'{A.S}/code/{f}', f'code/{f}') for f in A.PIN] + [(f'{A.CG}/{f}', f'code/cgen4/{f}') for f in ('CFG5.json', 'fetch5.py')] + [(f'{A.US}/unitscore.py', 'code/unitscore/unitscore.py')] + [(f'{H}/{f}', f'code/proxy4/{f}') for f in OWN]: z.writestr(zipfile.ZipInfo(d, (2026, 12, 15, 0, 0, 0)), open(s, 'rb').read())
json.dump({f: A.md5f(f'{A.S}/code/{f}') for f in [*A.PIN, 'cgen4/fetch5.py', *(f'proxy4/{f}' for f in OWN)]}, open(f'{K}/CODE.json', 'w'), indent=1); assert A.md5f(LIC).startswith('983de6a7'); shutil.copyfile(LIC, f'{K}/LICENSE_villa.txt'); json.dump({n: A.md5f(f'{K}/{n}') for n in sorted(os.listdir(K))}, open(f'{K}/MANIFEST.json', 'w'), indent=1); print({k: len(v) for k, v in G.items()}, 'windows | MB', round(sum(os.path.getsize(f'{K}/{n}') for n in os.listdir(K)) / 1e6, 1), '| MANIFEST', A.md5f(f'{K}/MANIFEST.json'))
