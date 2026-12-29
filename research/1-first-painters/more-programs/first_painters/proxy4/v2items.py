"""

Labels: 1/8 public previews, bilinear to full size (TUNERS's fetch_proxy.py rule). Papyrus: layer 14 of the 28 > 0 (same rule). Layers 6..22.
Letters: every ink component of cg5.Pack in a LETTER window, all bins; crop + halo = cg5.Pack.pos(mode 'own', r = 20), which holds look 1's papyrus rule (98 % of the halo on papyrus). Base spot: the test rules, as delta5.items(): the letter's own window if it has room, else another window of the SAME SEGMENT, else the letter drops out (counted). One spot per letter. Blank windows serve as base spots only for letters of their own segment.
Both models paint the SAME items with the same seeds; which letters count for which model is the gate's filing, before the look."""
import os, sys, json, hashlib, collections; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2, a3data as A, items3; cg5 = items3.cg5
MODE, OUT = sys.argv[1:3]; S = A.S; FG = 'LABS/TUNERS/data'; SEED, SEED0 = 20261218, 90_000_000; h = lambda x: hashlib.md5(x.tobytes()).hexdigest(); assert MODE in ('build', 'test') and not os.path.exists(OUT); os.makedirs(OUT)
if MODE == 'build':
    L = f'{S}/data/cgen51/FRESH51_V2.json'; assert A.md5f(L) == '668bbd9cc015fdaafb6af7620d41ee05'; J = json.load(open(L)); D = 'DISK/prizes_renders/the painter lab/cgen51'; W = []
    for kind in ('windows', 'blank'):
        for q in J[kind]: W.append(dict(win=f"f51_{q['sample'][-4:]}_{q['seg']}_{q['y0']}_{q['x0']}", sample=q['sample'], seg=q['seg'], y0=q['y0'], x0=q['x0'], comp=f"v2_{q['comp']}" if kind == 'windows' else 'v2_blank', letters=kind == 'windows'))
else:
    M = json.load(open(f'{S}/data/cgen5/pack/MANIFEST_V5.json')); D = None; W = [dict({k: q[k] for k in ('win', 'sample', 'seg', 'y0', 'x0', 'comp')}, letters=True) for q in M['windows'] if q['part'] == 'inner' and q['src'] == 'fresh' and q['win'] not in cg5.CFG['inner_skip']][:12]
prev = {}; sv, tt, pp = [], [], []
for q in W:
    d = f"{D}/{q['win']}" if D else f"{FG}/proxy_win/{q['win']}"; x = np.load(f'{d}/sv.npy'); j = json.load(open(f'{d}/win.json')); assert x.shape == (28, 1024, 1024) and x.dtype == np.uint8 and (j['sample'], j['seg'], j['y0'], j['x0']) == (q['sample'], q['seg'], q['y0'], q['x0']); assert D is None or h(x) == j['md5_sv'], 'voxels differ from the fetch'
    if q['seg'] not in prev: cv = np.load(f"{FG}/geom/{q['sample']}_{q['seg']}.npz")['canvas']; prev = {q['seg']: cv2.resize(cv2.imread(f"{FG}/prev/{q['seg']}.jpg", 0), (int(cv[1]), int(cv[0])), interpolation=cv2.INTER_LINEAR)}
    sv.append(x[cg5.L0:cg5.L1]); tt.append(prev[q['seg']][q['y0']:q['y0'] + 1024, q['x0']:q['x0'] + 1024]); pp.append(x[14] > 0); q.update(fold=0, part='train', src='v2', mask=[], md5_sv17=h(sv[-1]))
sv, tt, pp = map(np.stack, (sv, tt, pp))
if MODE == 'test':
    ST = json.load(open(f'{S}/data/cgen5/pack/STORES.json'))['stores']
    for i, q in enumerate(W): g, k = ST[q['win']]; K = f'{S}/data/cgen5/pack'; assert (np.load(f'{K}/sv_{g}.npy', mmap_mode='r')[k] == sv[i]).all() and (np.load(f'{K}/t_{g}.npy', mmap_mode='r')[k] == tt[i]).all() and (np.unpackbits(np.load(f'{K}/pap_{g}.npy', mmap_mode='r')[k], axis=-1).astype(bool) == pp[i]).all(), q['win']
    print('OK voxels, labels and papyrus equal to v5\'s own pack on', len(W), 'spent windows')
np.save(f'{OUT}/sv_v.npy', sv); np.save(f'{OUT}/t_v.npy', np.where(tt >= 64, tt, 0).astype(np.uint8)); np.save(f'{OUT}/pap_v.npy', np.packbits(pp, axis=-1)); json.dump(dict(what='V2, CLOSED: sealed inputs, no statistic before the look', layers=[cg5.L0, cg5.L1], inner={}, windows=W), open(f'{OUT}/MANIFEST_V5.json', 'w'), indent=1); json.dump(dict(stores={q['win']: ['v', i] for i, q in enumerate(W)}, files={}), open(f'{OUT}/STORES.json', 'w'))
P = cg5.Pack(OUT, 0, 'train'); R = []; N = collections.Counter(); let = [q['letters'] for q in P.w]; sc = [q['sample'] for q in P.w]
for c in range(len(P.comps)):
    w = int(P.comps[c, 0]); b = str(P.st[c]); k = f'{sc[w]} {b}'
    if not let[w]: N['component in a blank window, not used'] += 1; continue
    N[f'{k} letters'] += 1; r = np.random.default_rng([SEED, c]); d = P.pos(r, comp=c, r=cg5.R_APPLY, mode='own')
    if d is None: N[f'{k} dropped: papyrus or size rule'] += 1; continue
    sib = [i for i in range(P.N) if P.segs[i] == d['seg'] and i != w and P.pw[i] > 0]; hit = None
    for i in [w, *r.permutation(sib).tolist()]:
        if (hit := P.blank_for(d['M'], r, 1500, win=int(i))): break
    if hit is None: N[f'{k} dropped: no base spot'] += 1; continue
    N[f'{k} USED'] += 1; N['base spot in the same window' if hit[0] == w else 'base spot in the same segment'] += 1; R.append((cg5.BINS.index(b), len(R), c, w, d['y0'], d['x0'], *hit, int(d['K'].sum()), int(d['M'].sum()))); assert P.segs[hit[0]] == P.segs[w]
I = np.array(R, np.int32); np.savez_compressed(f'{OUT}/ITEMS_V2.npz', items=I, seeds=(SEED0 + np.arange(len(I))).astype(np.int64), family='v2-plain', cols=np.array(['bin', 'rank', 'comp', 'win', 'y0', 'x0', 'host', 'hy0', 'hx0', 'npx_ink', 'npx_halo']))
json.dump({n: A.md5f(f'{OUT}/{n}') for n in sorted(os.listdir(OUT))}, open(f'{OUT}/MANIFEST.json', 'w'), indent=1); print(len(W), 'windows,', len(I), 'items,', len({P.unit[i] for i in I[:, 3]}), 'places'); [print(f'  {k}: {v}') for k, v in sorted(N.items())]; print('ITEMS', A.md5f(f'{OUT}/ITEMS_V2.npz'), '| MANIFEST', A.md5f(f'{OUT}/MANIFEST.json'))
