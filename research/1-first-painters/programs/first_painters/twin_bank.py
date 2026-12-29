"""the painter lab twin_bank.py: blank-content copy of a component bank, for the planted-blank-twin gate (the checker 08:10).
Every item keeps its name, strength, mask, tv, other, dil and weight; only R is replaced by a residual cut from teacher-BLANK papyrus:
  Rb = (sv - lowpass_t(sv, dil & weight>0, yb, xb, 12)) x weight, with the FROZEN generator's own lowpass_t (the fixed operator).
Source: seeded random position (TB1|name) in the component's OWN window whose whole halo is blank (t <= 64, >= 8 px from t >= 64, papyrus) and
>= 72 px from the border; if none, the other windows of the SAME segment in sorted order. No source = item dropped from the index (counted).
"""
import sys, os, json, hashlib, zlib, collections, importlib.util, numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
ROOT, BANK, GP, GM, OUT = sys.argv[1:6]; A8 = 'LABS/READERWORK/ds'; MG = 72
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
assert md5(GP) == GM, 'gen md5'; assert md5(f'{A8}/LIST_b0c.json') == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.load(open(f'{A8}/LIST_b0c.json'))['reserved'].values() for s in v}
SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
sp = importlib.util.spec_from_file_location('tb_gen', GP); gen = importlib.util.module_from_spec(sp); sp.loader.exec_module(gen)
J = json.load(open(f'{BANK}/INDEX.json')); NPZ = J.get('npz_dir', BANK); items = J['items']; os.makedirs(f'{OUT}/npz', exist_ok=True)
segw = collections.defaultdict(list)
for n in sorted(os.listdir(ROOT)):
    if os.path.exists(f'{ROOT}/{n}/win.json'): segw[json.load(open(f'{ROOT}/{n}/win.json'))['seg']].append(n)
for it in items: assert it['seg'] not in RES and SPL[it['seg']] == 'TRAIN', it['name']
def window(n):
    t = np.load(f'{ROOT}/{n}/truth.npy'); pap = np.load(f'{ROOT}/{n}/pap.npy').astype(bool); near = ndi.distance_transform_edt(~(t >= 64)) < 8
    g = (t <= 64) & ~near & pap; g[:MG] = g[-MG:] = False; g[:, :MG] = g[:, -MG:] = False
    return np.load(f'{ROOT}/{n}/sv.npy').astype(np.float32), g, (~g).astype(np.float32)
bys = collections.defaultdict(list); done = {}; src = {}; cnt = collections.Counter()
for it in items: bys[it['seg']].append(it)
for seg in sorted(bys):
    todo = {it['name']: it for it in bys[seg]}
    for rnd in (0, 1):                                   # 0 = own window, 1 = other windows of the segment
        for n in segw[seg]:
            cur = [it for it in todo.values() if (it['win'] == n) == (rnd == 0)]
            if not cur: continue
            sv, good, bad = window(n); H, W = good.shape
            for it in cur:
                with np.load(f'{NPZ}/{it["name"]}.npz', allow_pickle=False) as z: Z = {k: z[k] for k in z.files}
                wgt = Z['weight'].astype(np.float32); dl = Z['dil'].astype(bool) & (wgt > 0); h, w = dl.shape
                if h >= H or w >= W: continue
                vy, vx = np.nonzero(fftconvolve(bad, Z['dil'][::-1, ::-1].astype(np.float32), mode='valid') < .5)
                if not len(vy): continue
                i = int(np.random.default_rng(zlib.crc32(f'TB1|{it["name"]}'.encode())).integers(len(vy))); yb, xb = int(vy[i]), int(vx[i])
                assert good[yb:yb + h, xb:xb + w][Z['dil'].astype(bool)].all()
                Z['R'] = ((sv[:, yb:yb + h, xb:xb + w] - gen.lowpass_t(sv, dl, yb, xb, 12.0)) * wgt[None] * dl[None]).astype(Z['R'].dtype)
                assert np.isfinite(Z['R']).all(); np.savez_compressed(f'{OUT}/npz/{it["name"]}.npz', **Z)
                done[it['name']] = it; src[it['name']] = dict(win=n, y0b=yb, x0b=xb); cnt[(it['strength'], 'own' if rnd == 0 else 'seg')] += 1; del todo[it['name']]
    for it in todo.values(): cnt[(it['strength'], 'missing')] += 1
    print(seg, len(bys[seg]), 'missing', len(todo), flush=True)
keep = [it for it in items if it['name'] in done]
json.dump(dict(doc=__doc__, npz_dir=os.path.abspath(f'{OUT}/npz'), src_bank=BANK, src_index_md5=md5(f'{BANK}/INDEX.json'), gen_md5=GM, n=len(keep),
               counts={'|'.join(k): v for k, v in sorted(cnt.items())}, source=src, items=keep), open(f'{OUT}/INDEX.json', 'w'))
print('TOTAL', len(keep), 'of', len(items), dict(cnt), 'INDEX', md5(f'{OUT}/INDEX.json'))
