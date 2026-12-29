"""the painter lab v04 noise table: per public D1 / D1b TRAIN window, the blank-papyrus high-pass noise power spectrum P_s used by gen.py
noise_match 'psd' (gen.nps: obs.py v4 hp_nps definition on 64 x 64 tiles fully inside teacher-blank papyrus (t <= 64, >= 8 px from t >= 64, pap;
= cbank / D1 blank), public layers 6..21), plus report-only diagnostics: the obs hp_nps features (slope of log P vs log f over the 4 obs radial bins,
mean log P) and empty uint8 histogram bins (obs empty_bins rule: between min and max of the pooled layers 6..21 voxels) on blank tiles (r = 22
disk) and on ink tiles (t >= 128 px of 64 x 64 grid tiles with >= 300 ink px), and per-layer whole-window empty-bin fraction inside [p1, p99].
Windows with < 4 fully blank tiles: P = geometric mean of the same segment's windows (else same sample), flagged fallback.
"""
import sys, os, glob, json, hashlib, ast, re
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen
A8 = 'LABS/READERWORK/ds'; ROOT, OUT = sys.argv[1], sys.argv[2]
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}
DEVSEGS = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{A8}/d1_fetch.py').read(), re.S).group(1))); assert len(DEVSEGS) == 10
SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
LAY = list(range(6, 22)); LFC = np.log([np.sqrt(gen.OBS_RB[k] * min(gen.OBS_RB[k + 1], .5)) for k in range(4)])
yy, xx = np.mgrid[0:64, 0:64] - 31.5; DISK = (yy ** 2 + xx ** 2) <= 22 ** 2
def eb(v): v = v.ravel(); h = np.bincount(v, minlength=256)[int(v.min()):int(v.max()) + 1]; return float((h == 0).sum())
W = {}; SKIP = {}
for wd in sorted(glob.glob(f'{ROOT}/a8_*')):
    if not os.path.exists(f'{wd}/win.json'): continue
    j = json.load(open(f'{wd}/win.json')); seg = j['seg']; wn = os.path.basename(wd); rp = os.path.realpath(wd)
    assert j['role'] in ('D1', 'D1b') and SPL[seg] == 'TRAIN' and seg not in DEVSEGS and seg not in RES, wd
    assert not any(x in rp for x in ('LIST_9f7', 'LIST_ec5', 'LIST_153', 'devdata')) and not any(x in wn for x in ('0841', '0211', 'TEST')), rp
    sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy').astype(bool)
    blank = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap
    r = gen.nps(sv, LAY, blank)
    if r is None: print('no blank tiles -> same-segment fallback', wn, flush=True); SKIP[wn] = dict(sample=j.get('sample'), seg=seg); continue
    lp = np.log(np.array(r['P4']) + 1e-12)
    tl = gen.nps_tiles(blank); ebb = [eb(sv[LAY, y:y + 64, x:x + 64][:, DISK]) for y, x in tl]
    ink = t >= 128; ebi = []
    for y in range(0, 1024 - 63, 64):
        for x in range(0, 1024 - 63, 64):
            m = ink[y:y + 64, x:x + 64]
            if m.sum() >= 300: ebi.append(eb(sv[LAY, y:y + 64, x:x + 64][:, m]))
    lf = []
    for l in LAY:
        v = sv[l][pap]; a, b = np.percentile(v, [1, 99]).astype(int); h = np.bincount(v, minlength=256)[a:b + 1]; lf.append(float((h == 0).mean()))
    W[wn] = dict(sample=j.get('sample'), seg=seg, P32=r['P32'], P4=r['P4'], n=r['n'], hp_slope=float(np.polyfit(LFC, lp, 1)[0]), hp_mlogP=float(lp.mean()),
                 eb_blank=float(np.mean(ebb)), eb_ink=float(np.mean(ebi)) if ebi else None, n_ink_tiles=len(ebi), eb_layer_frac=float(np.mean(lf)),
                 p1p99=[float(x) for x in np.percentile(sv[LAY][:, pap], [1, 99])])
    print(wn, j.get('sample'), r['n'], np.round(lp, 2), round(W[wn]['eb_blank'], 1), W[wn]['eb_ink'] and round(W[wn]['eb_ink'], 1), round(W[wn]['eb_layer_frac'], 3), flush=True)
for wn, d in SKIP.items():   # < 4 fully blank tiles: P = geometric mean over the SAME segment's windows (flagged); else the sample's
    src = [v for v in W.values() if v['seg'] == d['seg'] and 'fallback' not in v] or [v for v in W.values() if v['sample'] == d['sample'] and 'fallback' not in v]
    W[wn] = dict(d, P32=np.exp(np.mean(np.log([v['P32'] for v in src]), 0)).tolist(), P4=np.exp(np.mean(np.log([v['P4'] for v in src]), 0)).tolist(), n=0,
                 fallback='same_seg' if src[0]['seg'] == d['seg'] else 'same_sample', fallback_from=sorted(k for k, v in W.items() if v in src))
json.dump(dict(doc=__doc__, d1root=ROOT, nps_table_py_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
               gen_py_md5=gen.file_md5(gen.__file__), windows=W), open(OUT, 'w'), indent=0, sort_keys=True)
print('N', len(W))
