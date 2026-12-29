"""the painter lab round-6 widening, report-only: per-bin component counts, obs / gen size-rule eligibility (>= 150 ink px, >= 20 ridge px on the
2-padded mask, as obs.py v4 eligible()) of c3all vs c3all_pm, and eligible strong component sizes vs the real P5 scorer units (unitscore rule,
M0 = pap as obs unit_table; kept >= 150 ink, >= 20 ridge; bin by median teacher) on d1merged (old) and the admitted pm windows. Labels only (TRAIN).
"""
import json, glob, os, importlib.util, numpy as np
from collections import Counter
from scipy import ndimage as ndi
S = 'LABS/first_painters/'; B = f'{S}/data/cbank'
spec = importlib.util.spec_from_file_location('us', 'LABS/READERWORK/ds/unitscore.py'); U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)
CUTS = json.load(open('LABS/READERWORK/ds/P5_RESULT.json'))['stratum_cuts_teacher']; strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
def elig(d, name):
    with np.load(f'{d}/{name}.npz', allow_pickle=False) as z: m = np.pad(z['mask'], 2)
    e = ndi.distance_transform_edt(m); return bool(m.sum() >= 150 and (m & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)).sum() >= 20)
q = lambda v: (f'n {len(v)} p10/50/90/max ' + '/'.join(str(int(x)) for x in np.percentile(v, [10, 50, 90, 100]))) if len(v) else 'n 0'
for bk in ('c3all', 'c3all_pm'):
    I = json.load(open(f'{B}/{bk}/INDEX.json')); its = I['items']; d = I['npz_dir']
    st = [it for it in its if it['strength'] == 'strong']; el = [it for it in st if elig(d, it['name'])]
    print(f'{bk}: components {dict(Counter(it["strength"] for it in its))}; strong eligible {len(el)}; eligible strong npx {q([it["npx"] for it in el])}; '
          f'from pm windows {sum("a8-d1b-pm" in os.path.realpath(f"{S}/data/d1merged2/{it["win"]}") for it in el) if bk.endswith("pm") else 0}')
    print('   eligible per bin', {s: sum(elig(d, it['name']) for it in its if it['strength'] == s) for s in ('faint', 'mid')} | {'strong': len(el)})
UN = {'old': {s: [] for s in ('faint', 'mid', 'strong')}, 'pm': {s: [] for s in ('faint', 'mid', 'strong')}}
for wd in sorted(glob.glob(f'{S}/data/d1merged2/a8_*')):
    grp = 'pm' if 'a8-d1b-pm' in os.path.realpath(wd) else 'old'
    t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool)
    w = U.Win.__new__(U.Win); w.t = t; w.M0 = pap; ink, lab, ridge, unit, ids, nink = w.units(pap)
    _, inv = np.unique(unit[ink], return_inverse=True); lab2 = np.zeros(t.shape, np.int64); lab2[ink] = inv + 1
    nr = np.bincount(lab2[ridge], minlength=len(ids) + 1)[1:]; uv = lab2[ink]; tv = t[ink]; o = np.argsort(uv, kind='stable'); us, stt = np.unique(uv[o], return_index=True)
    med = np.zeros(len(ids)); med[us - 1] = [np.median(a) for a in np.split(tv[o], stt[1:])]
    for k in range(len(ids)):
        if ids[k] > 0 and nink[k] >= 150 and nr[k] >= 20: UN[grp][strat(med[k])].append(int(nink[k]))
for g in ('old', 'pm'):
    print(f'real P5 units ({g} windows): ' + '; '.join(f'{s} {q(v)}' for s, v in UN[g].items()))
json.dump(UN, open(f'{S}/data/d1merged2_unit_sizes.json', 'w'))
