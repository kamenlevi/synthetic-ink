"""cgen v4 pack (Mac, CPU): the 240 admitted public D1 / D1b TRAIN windows (data/d1merged2) -> one file set PER FOLD + FOLDS.json + MANIFEST.json.
Guards per window (all asserted again here, nothing taken on trust from pm_admit): reserve md5 1da6cdbc and segment not reserved; SPLIT.json TRAIN; not one of
the 10 DEV segments (parsed from d1_fetch.py); not a TEST segment; role D1 / D1b; sample in the 3 public TRAIN scrolls; real path / name never contains

Files: sv_<f>.npy uint8 (N,17,1024,1024) public layers 6..22; t_<f>.npy uint8 teacher; pap_<f>.npy packed bits; fold<f>.json. MANIFEST.json has no local paths
"""
import sys, os, re, ast, json, glob, hashlib, random
from collections import defaultdict, Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cg4
S = 'LABS/first_painters/'; DS = 'LABS/READERWORK/ds'; SRC = f'{S}/data/d1merged2'; SEED = 'CGEN4-FOLDS-20261215'; N_EXPECT = 240
OUT = os.path.realpath(sys.argv[1]); assert OUT.startswith(f'{S}/data/cgen4/'); os.makedirs(OUT, exist_ok=True)
rb = open(f'{DS}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; assert len(RES) == 15
DEV = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{DS}/d1_fetch.py').read(), re.S).group(1))); assert len(DEV) == 10
SP = {s['seg']: s for s in json.load(open(f'{DS}/SPLIT.json'))['segments']}; TEST = {k for k, s in SP.items() if s['split'] != 'TRAIN'}; assert TEST
assert json.load(open(f'{DS}/P5_RESULT.json'))['stratum_cuts_teacher'] == list(cg4.CUTS)
BAN = ('0841', '0211', 'TEST', 'LIST_9f7', 'LIST_ec5', 'LIST_153', 'devdata', 'LIST_300')
W = []
for l in sorted(glob.glob(f'{SRC}/a8_*')):
    rp = os.path.realpath(l); n = os.path.basename(l); j = json.load(open(f'{rp}/win.json')); seg = j['seg']
    assert j['role'] in ('D1', 'D1b') and SP[seg]['split'] == 'TRAIN' and seg not in TEST and seg not in RES and seg not in DEV, f'REFUSED {n}'
    assert j['sample'] in ('PHerc0139', 'PHerc0814', 'PHerc0500P2') and SP[seg]['sample'] == j['sample'], f'REFUSED {n}'
    assert not any(b in q for b in BAN for q in (n, rp.replace('_WORK', ''), j['sample'], j['sv'])), f'REFUSED path {rp}'
    W.append(dict(win=n, seg=seg, sample=j['sample'], role=j['role'], y0=j['y0'], x0=j['x0'], teacher=j['truth_key'].split('/')[-1], src=rp))
assert len(W) == N_EXPECT and len({w['win'] for w in W}) == N_EXPECT
# ---- folds: overlap groups stay whole; 0500P2 has no overlap table -> its segment batches (first 8 digits, same trace run) stay whole
inkpx = Counter()
for w in W: inkpx[w['seg']] += int((np.load(f"{w['src']}/truth.npy", mmap_mode='r') >= 128).sum())
grp = defaultdict(set)
for w in W: grp[(w['sample'], w['seg'][:8] if w['sample'] == 'PHerc0500P2' else str(SP[w['seg']]['group']))].add(w['seg'])
FOLD = {}
for sa in ('PHerc0139', 'PHerc0500P2', 'PHerc0814'):
    g = sorted(k for k in grp if k[0] == sa); random.Random(f'{SEED}|{sa}').shuffle(g); g.sort(key=lambda k: -sum(inkpx[s] for s in grp[k])); tot = [0, 0]
    for k in g:                                                                              # greedy balance on ink px
        f = int(tot[1] < tot[0]) if tot[0] != tot[1] else random.Random(f'{SEED}|{k}').randrange(2)
        tot[f] += sum(inkpx[s] for s in grp[k])
        for s in grp[k]: FOLD[s] = f
    print(sa, 'ink px per fold', tot)
for s, a in SP.items():                                                                      # no measured surface overlap >= 5 % across folds
    for o, v in (a.get('overlaps') or {}).items():
        if v >= .05 and s in FOLD and o in FOLD: assert FOLD[s] == FOLD[o], (s, o, v)
json.dump(dict(seed=SEED, fold_of_segment=dict(sorted(FOLD.items())), rule='model f is trained on fold f ONLY and may generate ONLY for windows whose segment is in fold 1 - f',
               groups={'|'.join(k): sorted(v) for k, v in sorted(grp.items())}), open(f'{OUT}/FOLDS.json', 'w'), indent=1)
# ---- files
prov = {}; stats = {}
for f in (0, 1):
    w = [x for x in W if FOLD[x['seg']] == f]; n = len(w); sv = np.lib.format.open_memmap(f'{OUT}/sv_{f}.npy', 'w+', np.uint8, (n, cg4.NL, 1024, 1024)); t = np.empty((n, 1024, 1024), np.uint8); p = np.empty((n, 1024, 1024), bool)
    for i, x in enumerate(w):
        a = np.load(f"{x['src']}/sv.npy", mmap_mode='r'); assert a.shape == (28, 1024, 1024) and a.dtype == np.uint8
        sv[i] = a[cg4.L0:cg4.L1]; t[i] = np.load(f"{x['src']}/truth.npy"); p[i] = np.load(f"{x['src']}/pap.npy"); x['md5_sv17'] = hashlib.md5(sv[i].tobytes()).hexdigest(); x['md5_t'] = hashlib.md5(t[i].tobytes()).hexdigest()
        prov[x['win']] = x['src']
    sv.flush(); del sv; np.save(f'{OUT}/t_{f}.npy', t); np.save(f'{OUT}/pap_{f}.npy', np.packbits(p, axis=-1))
    json.dump(dict(fold=f, windows=[x['win'] for x in w], segs=[x['seg'] for x in w], layers=[cg4.L0, cg4.L1]), open(f'{OUT}/fold{f}.json', 'w'), indent=1)
    P = cg4.Pack(OUT, f); stats[f] = dict(windows=n, segments=len(set(x['seg'] for x in w)), samples=Counter(x['sample'] for x in w), comps=len(P.comps), by_bin={b: len(P.by[b]) for b in cg4.BINS}, ink_px=int((t >= 128).sum()))
    print('fold', f, stats[f], flush=True); del P
assert not {x['md5_sv17'] for x in W if FOLD[x['seg']] == 0} & {x['md5_sv17'] for x in W if FOLD[x['seg']] == 1}
files = {n: dict(md5=cg4.md5f(f'{OUT}/{n}'), bytes=os.path.getsize(f'{OUT}/{n}')) for n in sorted(os.listdir(OUT)) if n.split('_')[0] in ('sv', 't', 'pap') or n in ('fold0.json', 'fold1.json', 'FOLDS.json')}
json.dump(dict(what='public D1 / D1b TRAIN windows only (Vesuvius Challenge open data, CC BY-NC 4.0); no 0211 / 0841 / TEST / DEV / LIST_9f7', reserve_md5=hashlib.md5(rb).hexdigest(), pack_py=cg4.md5f(os.path.abspath(__file__)),
               cg4_py_at_pack=cg4.md5f(cg4.__file__), files=files, stats=stats, windows=[{k: v for k, v in x.items() if k != 'src'} | dict(fold=FOLD[x['seg']]) for x in W]), open(f'{OUT}/MANIFEST.json', 'w'), indent=1)
json.dump(prov, open(f'{S}/data/cgen4/PROVENANCE_LOCAL.json', 'w'), indent=1)
print('TOTAL GB', sum(v['bytes'] for v in files.values()) / 1e9, 'MANIFEST', cg4.md5f(f'{OUT}/MANIFEST.json'))
