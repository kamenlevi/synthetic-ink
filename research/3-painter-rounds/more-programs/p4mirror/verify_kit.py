"""
Checks: pins; every kit window in half P4B (P4_INDEX_v2 fd7f84ec and P4_INDEX a0669030 agree on half/dropped); none dropped; kit = SPLIT_P4 930fdc6f cell P4A train minus dropped;
no P4A-cell test window; every window's sv/t/pap/miss bytes equal the v2 pack (MANIFEST_V5 97c52ad4) at its store index; KIT_P4.json file md5s; same pins as kit_P4B;
(248): miss carried (kit miss == pack miss), pap has no true bit on miss; (254a): RESULT_P4SIDE 3eebe0b3 all 8 segments NORMAL -> bytes as built = oriented as filed;
ITEMS3_P4A: source windows == kit STORES."""
import os, sys, json, hashlib, numpy as np
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
F = 'LABS/first_painters/data/teach/paris4'; LB = 'LABS/p4build'; P4 = 'DISK/paris4_places/build/pack'
KA, KB = f'{F}/kits/kit_P4A', f'{F}/kits/kit_P4B'
PINS = {f'{KA}/KIT_P4.json': '122a3561171468dec1fb0619f2159a2b', f'{KB}/KIT_P4.json': 'e908172dcc9f0d29e28d5c5d28eb18e3', f'{LB}/P4_INDEX_v2.json': 'fd7f84ecaa9ac93ce8a3ded547a7fb09',
        f'{LB}/P4_INDEX.json': 'a06690308c52b2755722f2bf3a5814db', f'{LB}/SPLIT_P4.json': '930fdc6fdc6e9462e50e9967dacc7671', f'{P4}/MANIFEST_V5.json': '97c52ad476c7b1f4915ec60a7f83a9b4',
        f'{F}/items/ITEMS3_P4A.npz': 'dPLACE_G8dc34d92a42c978951ea58aaff93', 'LABS/fe3host/RESULT_P4SIDE.md': '3eebe0b3d98438e02b3de9e706bda9a9'}
R = dict(pins={}); ok = True
def chk(name, cond, **kw):
    global ok; R[name] = dict(pass_=bool(cond), **kw); ok &= bool(cond); print(name, 'PASS' if cond else 'FAIL', kw if kw else '', flush=True)
for p, h in PINS.items(): m = md5f(p); R['pins'][p] = m; chk('pin ' + os.path.basename(os.path.dirname(p)) + '/' + os.path.basename(p), m == h, got=m)
K = json.load(open(f'{KA}/KIT_P4.json')); KBJ = json.load(open(f'{KB}/KIT_P4.json'))
chk('kit files md5 = KIT_P4.json', all(md5f(f'{KA}/{f}') == m for f, m in K['files'].items()))
chk('same source pins as kit_P4B', K['source'] == KBJ['source'] and K['code'] == KBJ['code'], source=K['source'], code=K['code'])
chk('pack_stores pin = pack STORES', md5f(f'{P4}/STORES.json') == K['source']['pack_stores'])
I1 = {w['win']: w for w in json.load(open(f'{LB}/P4_INDEX.json'))['windows']}; I2 = {w['win']: w for w in json.load(open(f'{LB}/P4_INDEX_v2.json'))['windows']}
chk('index v1/v2 agree on half+dropped', set(I1) == set(I2) and all(I1[w]['half'] == I2[w]['half'] and I1[w]['dropped'] == I2[w]['dropped'] for w in I1))
ST = json.load(open(f'{KA}/STORES.json'))['stores']; kw = sorted(ST, key=lambda w: ST[w][1])
SP = json.load(open(f'{LB}/SPLIT_P4.json'))['cells']['P4A']
chk('n windows 178', len(kw) == 178 == K['n_train'], n=len(kw))
chk('every window half P4B', all(I2[w]['half'] == 'P4B' for w in kw))
chk('no window dropped', not any(I2[w]['dropped'] for w in kw))
chk('kit = SPLIT P4A train minus dropped', set(kw) == set(SP['train']) - set(K['dropped_by_index']) and all(I2[w]['dropped'] for w in K['dropped_by_index']), n_dropped=len(K['dropped_by_index']))
chk('no test-half (P4A) window in kit', not set(kw) & set(SP['test']) and not any(I2[w]['half'] == 'P4A' for w in kw))
S = json.load(open(f'{P4}/STORES.json'))['stores']; MJ = {w['win']: w for w in json.load(open(f'{P4}/MANIFEST_V5.json'))['windows']}
src = {k: np.load(f'{P4}/{k}_0.npy', mmap_mode='r', allow_pickle=False) for k in ('sv', 't', 'pap', 'miss')}
dst = {k: np.load(f'{KA}/{k}_0.npy', mmap_mode='r', allow_pickle=False) for k in ('sv', 't', 'pap', 'miss')}
eq = all(S[w][0] == '0' and MJ[w]['fold'] == 0 and all(np.array_equal(dst[k][j], src[k][int(S[w][1])]) for k in src) for j, w in enumerate(kw))
chk('every window byte-equal to v2 pack (sv,t,pap,miss)', eq)
KM = {w['win']: w for w in json.load(open(f'{KA}/MANIFEST_V5.json'))['windows']}; chk('kit MANIFEST rows = pack rows', all(KM[w] == MJ[w] for w in kw) and set(KM) == set(kw))
pp, mm = dst['pap'], dst['miss']
nm = [int(np.count_nonzero(np.unpackbits(np.asarray(mm[j]))) ) for j in range(len(kw))]
ov = [int(np.count_nonzero(np.unpackbits(np.asarray(pp[j])) & np.unpackbits(np.asarray(mm[j])))) for j in range(len(kw))] if pp.dtype == np.uint8 and pp.shape == mm.shape else None
chk('(248) miss carried; pap off missing CT', ov is not None and sum(ov) == 0, windows_with_missing=sum(1 for x in nm if x), miss_bits_total=sum(nm), pap_dtype=str(pp.dtype), pap_shape=list(pp.shape), miss_shape=list(mm.shape))
segs = sorted({I2[w]['seg'] for w in kw}); txt = open('LABS/fe3host/RESULT_P4SIDE.md').read()
chk('(254a) every kit segment NORMAL (RESULT_P4SIDE)', all(f'| {s} |' in txt and txt.split(f'| {s} |')[1].split('\n')[0].strip().endswith('NORMAL |') for s in segs), orientation={s: 'NORMAL (kept as built, no flip)' for s in segs})
IT = np.load(f'{F}/items/ITEMS3_P4A.npz', allow_pickle=False); R['items_keys'] = {k: [str(IT[k].dtype), list(IT[k].shape)] for k in IT.files}
print(R['items_keys'], flush=True)
J = json.load(open(f'{F}/items/ITEMS3P4_P4A.json')) if os.path.exists(f'{F}/items/ITEMS3P4_P4A.json') else {}
R['items_meta'] = {k: J.get(k) for k in ('cell', 'ci', 'family', 'items3_md5', 'code_md5', 'kit', 'n_train', 'file')}
chk('ITEMS3P4_P4A.json pins', J.get('kit') == '122a3561171468dec1fb0619f2159a2b' and J.get('file') == 'dPLACE_G8dc34d92a42c978951ea58aaff93' and J.get('code_md5') == '66dd82b3e4f36f149030efb9da39709b' and J.get('ci') == 4, meta=R['items_meta'])
it = IT['items']; c = list(IT['cols']); wi, hi = it[:, c.index('win')], it[:, c.index('host')]
chk('ITEMS3_P4A source/host windows index exactly kit STORES (items3p4 asserts Pack.names == STORES order)', wi.min() >= 0 and max(wi.max(), hi.max()) < len(kw) and hi.min() >= 0, win_windows_used=int(len(np.unique(wi))), host_windows_used=int(len(np.unique(hi))), n_items=int(len(it)))
R['kit_windows'] = kw; R['ok'] = ok
if len(sys.argv) > 1: R['_items_win_check'] = 'see items step'
json.dump(R, open(sys.argv[1], 'w'), indent=1, default=str) if len(sys.argv) > 1 else None; print('ALL', 'PASS' if ok else 'FAIL')
