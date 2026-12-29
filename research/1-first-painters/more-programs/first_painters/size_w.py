"""the painter lab v05dev size_weights table (gen_v05dev cfg 'size_weights'): bank draw weight per (strength, size bin) = real TRAIN P5-unit size-bin
share / bank size-bin share. Real side: scorer units recomputed on the TEACHER field of every data/d1merged window (READERWORK8 ds/unitscore Win.units,
kept if >= 150 ink px and >= 20 ridge px = obs.py / r1 unit_table rule), strength = P5 cut of the unit's median teacher value, size = unit ink px.
No argus3 maps, no R2 / DEV references. Bank side: every --bank component that passes the same size rule on its own mask (obs.py 'eligible'),
size = its expected PLANTED scorer-unit ink px: mean over 16 grid offsets (0/48/96/144 px per axis) of the mean ink px of its 192-px grid
pieces that pass the unit rule (component size would be wrong: planted components are grid-cut like real ink; per item in 'bank_unit_px'). Size bins: 5 per strength, edges = the real units' log-size quintiles (so each real share = .2); a bin with
no bank component gets weight 0 and is reported in 'missing' (no component is invented); weights are not renormalised (gen draws with p ~ w).
"""
import sys, os, glob, json, hashlib, importlib.util
import numpy as np
from scipy import ndimage as ndi
A8 = 'LABS/READERWORK/ds'; ROOT, BANK, OUT = sys.argv[1:4]
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
CUTS = json.load(open(f'{A8}/P5_RESULT.json'))['stratum_cuts_teacher']; strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
spec = importlib.util.spec_from_file_location('us', f'{A8}/unitscore.py'); U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)
real = {s: [] for s in ('faint', 'mid', 'strong')}
for wd in sorted(glob.glob(f'{ROOT}/a8_*')):
    j = json.load(open(f'{wd}/win.json')); assert j['role'] in ('D1', 'D1b') and SPL[j['seg']] == 'TRAIN' and j['seg'] not in RES, wd
    t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool)
    w = U.Win.__new__(U.Win); w.t = t; w.M0 = pap; ink, lab, ridge, unit, ids, nink = w.units(pap)
    lab2 = np.zeros(t.shape, np.int32); _, inv = np.unique(unit[ink], return_inverse=True); lab2[ink] = inv + 1; K = len(ids)
    nr = np.bincount(lab2[ridge], minlength=K + 1)[1:]; ni = np.bincount(lab2[ink], minlength=K + 1)[1:]
    for k in range(K):
        if ids[k] > 0 and nink[k] >= 150 and nr[k] >= 20: real[strat(float(np.median(t[lab2 == k + 1])))].append(int(ni[k]))
I = json.load(open(f'{BANK}/INDEX.json')); D = I.get('npz_dir', BANK); bank = {s: [] for s in real}; BN = {}; GRID = U.GRID
for it in I['items']:
    with np.load(f"{D}/{it['name']}.npz") as z: m = np.pad(z['mask'], 2)
    e = ndi.distance_transform_edt(m)
    rid = m & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)
    if m.sum() >= 150 and rid.sum() >= 20:   # planted-unit size: the scorer cuts the planted component by its 192-px grid at a random offset;
        yy, xx = np.nonzero(m); ry, rx = np.nonzero(rid); sz = []   # size = mean over 16 offsets of the mean eligible grid-piece ink px
        for oy in (0, 48, 96, 144):
            for ox in (0, 48, 96, 144):
                c = ((yy + oy) // GRID) * 1000 + (xx + ox) // GRID; cr = ((ry + oy) // GRID) * 1000 + (rx + ox) // GRID
                u, n = np.unique(c, return_counts=True); nr = np.array([(cr == k).sum() for k in u]); ok = (n >= 150) & (nr >= 20)
                if ok.any(): sz.append(n[ok].mean())
        if sz: bank[it['strength']].append(float(np.mean(sz))); BN[it['name']] = float(np.mean(sz))
T = {}
for s in real:
    r, b = np.log(real[s]), np.log(bank[s]); ed = np.percentile(r, [20, 40, 60, 80]).tolist()
    sr = np.bincount(np.searchsorted(ed, r, 'right'), minlength=5) / len(r); sb = np.bincount(np.searchsorted(ed, b, 'right'), minlength=5) / len(b)
    wt = [float(sr[k] / sb[k]) if sb[k] > 0 else 0.0 for k in range(5)]
    T[s] = dict(log_edges=ed, px_edges=np.exp(ed).round(0).tolist(), real_share=sr.tolist(), bank_share=sb.tolist(), weight=wt, n_real=len(r), n_bank=len(b),
                bank_count=np.bincount(np.searchsorted(ed, b, 'right'), minlength=5).tolist(), missing=[k for k in range(5) if sb[k] == 0],
                real_px_p10_50_90=np.percentile(real[s], [10, 50, 90]).tolist(), bank_px_p10_50_90=np.percentile(bank[s], [10, 50, 90]).tolist())
    print(s, json.dumps(T[s]))
json.dump(dict(doc=__doc__, d1root=ROOT, bank_index_md5=hashlib.md5(open(f'{BANK}/INDEX.json', 'rb').read()).hexdigest(),
               size_w_py_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), table=T, bank_unit_px=BN), open(OUT, 'w'), indent=1, sort_keys=True)
