"""

Only the windows of the split are in the kit and in the fetch list. Labels: teacher field with values < 64 set to 0 (no code here uses them), one lossless WebP per window; papyrus masks packed. No CT in the kit, nothing of 0211."""
import sys, os, io, json, glob, zipfile, shutil, hashlib
import numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import gate3 as G, a3data as A
PRICE = .23                                                                                       #
MAXM = {1: 180, 2: 100}; STAGE = 20                                                              #
worst = lambda step: PRICE * (MAXM[step] + 5) / 60
TOTAL = 4 * 2 * (worst(1) + worst(2)); assert TOTAL < 9                                          # 4 cells, both steps, every job run twice
CODE3 = ('a3data.py', 'gate3.py', 'fake3.py', 'items3.py', 'paint3.py', 'train3.py')
def painter(src, dst, fold, q, dry=False):
    import torch
    k = torch.load(src, map_location='cpu', weights_only=False); c, r = k['cfg'], k.get('w_record'); assert 'w' in k and r and r['w'] == k['w'], 'REFUSED: w is not frozen'; assert c['cfg5_md5'] == q['cfg_md5'], 'REFUSED: another painter configuration'; assert c['fold'] == 1 - fold, 'REFUSED: not the other fold\'s model'; assert dry or (not r['dry'] and k['step'] == c['steps'] == q['steps']), 'REFUSED: smoke or unfinished checkpoint'
    sys.path.insert(0, A.CG); import cg5
    n = cg5.build(tuple(c['ch'])); half = {f'{m}.{p}' for m, q in n.named_modules() if isinstance(q, (torch.nn.Conv2d, torch.nn.Linear)) for p, _ in q.named_parameters(recurse=False)}; e = {a: b.half() if a in half else b for a, b in k['ema'].items()}; assert all(torch.isfinite(v).all() for v in e.values() if v.is_floating_point()); torch.save(dict(ema=e, step=k['step'], cfg=c, prior=k['prior'], w=k['w'], w_record=r, slim_of=A.md5f(src)), dst)
def npy(v): b = io.BytesIO(); np.save(b, v); return hashlib.md5(b.getvalue()).hexdigest()
def build(fold, ck, SD, GD, fetch, K, specs, step, dry=False, full=False, done=None):
    """"""
    V = G.start(SD, dry, step); F = G.family(f'{SD}/FAMILY3.json'); PK = f'{GD}/pack'; G.only_fake(PK) if dry else G.only_real(PK, f'{GD}/SPLIT3.json', V); assert A.md5f(ck) == V['ckpt'][1 - fold], 'REFUSED: not the model named in the verdict file'; assert not os.path.exists(K), f'{K} exists already'
    cells = [c for c in A.CELLS if int(c[0]) == fold]; IT = f"{GD}/{F['name']}" if not dry else GD; assert all(A.md5f(f'{IT}/ITEMS3_{c}.npz') == V['items'][c] for c in cells), 'REFUSED: not the item lists named in A3_START.json'; os.makedirs(K); os.makedirs(specs, exist_ok=True)
    for n in G.FILES: shutil.copyfile(f'{SD}/{n}', f'{K}/{n}')
    D = A.Data(PK, fold); t = [A.clean(D.T(n)) for n in D.names]; p = np.stack([np.asarray(D.pb[g][i]) for g, i in (D.at[n] for n in D.names)]); B = [cv2.imencode('.webp', x, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].ravel() for x in t]; np.savez_compressed(f'{K}/LABELS3.npz', t=np.concatenate(B), o=np.cumsum([0] + [len(b) for b in B]), pap=p)
    json.dump({f't_{fold}.npy': npy(np.stack(t)), f'pap_{fold}.npy': npy(p)}, open(f'{K}/UNPACKED.json', 'w')); M = json.load(open(f'{PK}/MANIFEST_V5.json')); M['windows'] = [q for q in M['windows'] if q['fold'] == fold and q['part'] == 'train']; M['inner'] = {}; json.dump(M, open(f'{K}/MANIFEST_V5.json', 'w')); json.dump(dict(stores={n: [str(fold), i] for i, n in enumerate(D.names)}, files={}), open(f'{K}/STORES.json', 'w'))
    with zipfile.ZipFile(f'{K}/code3.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for s, d in [(f'{A.S}/code/{f}', f'code/{f}') for f in A.PIN] + [(f'{A.CG}/{f}', f'code/cgen4/{f}') for f in ('CFG5.json', 'fetch5.py')] + [(f'{A.US}/unitscore.py', 'code/unitscore/unitscore.py'), (G.FOLDS, 'code/FOLDS.json')] + [(f'{H}/{f}', f'code/proxy4/{f}') for f in CODE3]: z.writestr(zipfile.ZipInfo(d, (2026, 12, 15, 0, 0, 0)), open(s, 'rb').read())
    shutil.copyfile(f'{GD}/SPLIT3.json', f'{K}/SPLIT3.json'); J = json.load(open(fetch)); J['windows'] = [w for w in J['windows'] if w['win'] in set(D.names)]; J['what'] = f'A3, fold {fold}: the public TRAIN windows of the split only'; assert len(J['windows']) == len(D.names); assert '0211' not in json.dumps([J['windows'], M['windows']]), 'REFUSED: a 0211 window'; json.dump(J, open(f'{K}/FETCH3_LIST.json', 'w'), indent=0)
    for c in cells:
        shutil.copyfile(f'{IT}/ITEMS3_{c}.npz', f'{K}/ITEMS3_{c}.npz')
        if F['outlines']: shutil.copyfile(F['outlines'][c]['file'], f'{K}/OUTLINES_{c}.npz'); assert A.md5f(f'{K}/OUTLINES_{c}.npz') == F['outlines'][c]['md5'], 'REFUSED: another outline bank'
    shutil.copyfile(ck, f'{K}/PAINTER.pt') if full else painter(ck, f'{K}/PAINTER.pt', fold, V['painter'], dry)
    if done:
        with zipfile.ZipFile(f'{K}/DONE.zip', 'w') as z: [z.write(f, os.path.basename(f)) for f in sorted(glob.glob(f'{done[0]}/*__{done[1]}__*.npz')) if '.tmp' not in f]
    N = {n: A.md5f(f'{K}/{n}') for n in sorted(os.listdir(K)) if n != 'MANIFEST.json'}; json.dump(N, open(f'{K}/MANIFEST.json', 'w'), indent=1); pod = f'{H}/pod3.py'; mx = MAXM[step]; tag = f"{V['family']}-s{step}" + ('-retry' if done else '')
    for c in [done[1]] if done else cells:
        json.dump(dict(job=f'a3-{c}-{tag}', owner='the painter lab', rule_served=f"A3 payoff proxy (RECIPE_A3.md {V['recipe'][:8]}, the judge filed {V['test rules']}), family {V['family']}, cell {c}, step {step}. Public TRAIN windows only; no 0211 data. Go: {V['go']}; launch only after O71's GO. WORST CASE: this job ${worst(step):.2f} (limit ${PRICE}/h x ({mx} + 5) min), with one retry ${2 * worst(step):.2f}; all of A3 (4 cells, steps 1 and 2, one retry each) ${TOTAL:.2f}", data=dict(what='code, window list with md5s, labels and papyrus masks, item list, painter weights (no CT); the pod downloads the listed public TRAIN windows itself', path_on_mac=os.path.abspath(K), manifest='MANIFEST.json', manifest_md5=A.md5f(f'{K}/MANIFEST.json')), code=dict(file=pod, md5=A.md5f(pod)), env={}, argv=['<DATA_DIR>', '<OUT_DIR>', str(mx - STAGE), c, str(step)], gpus=1, max_minutes=mx, cap_usd=round(worst(step) + .005, 2), disk_gb=50, min_vram_gb_per_gpu=24,
            held_out=f'none shipped or fetched: {len(D.names)} TRAIN windows; DEV, TEST, the 17, the 55 common TEST and the 34 reserve windows are checked < 1 % by split3.py', return_to=f'{A.S}/data/pod_out/a3-{c}-{tag}/', gpu_plan=[['NVIDIA GeForce RTX 3090', 'COMMUNITY']], max_usd_per_h=PRICE, create_wait_min=8), open(f'{specs}/a3-{c}-{tag}{"_SMOKE" if dry else ""}.json', 'w'), indent=1)
    sz = {n: round(os.path.getsize(f'{K}/{n}') / 1e6, 2) for n in N}; print('kit MB', round(sum(sz.values()), 1), {n: v for n, v in sz.items() if v >= .05}, '| MANIFEST', A.md5f(f'{K}/MANIFEST.json')); [print(os.path.basename(q), A.md5f(q)) for q in sorted(glob.glob(f'{specs}/a3-{fold}*-{tag}*.json'))]
