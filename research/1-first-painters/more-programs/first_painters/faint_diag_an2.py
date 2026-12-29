"""Report-only: split real faint crops by whether their PLACE_Bll component is itself a synthetic-eligible faint bank item (strength faint + scorer-unit size rule)."""
import json, zlib, numpy as np
from scipy import ndimage as ndi
D = json.load(open('data/obs_dev/faintdiag_dev3_A.percrop.json'))['rows']; X = json.load(open('data/cbank/PLACE_Bll/INDEX.json')); IDX = {i['name']: i for i in X['items']}; ND = X['npz_dir']
def elig(name):
    with np.load(f'{ND}/{name}.npz', allow_pickle=False) as z: m = np.pad(z['mask'], 2)
    e = ndi.distance_transform_edt(m); return bool(m.sum() >= 150 and (m & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)).sum() >= 20)
def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float); return float(((p[:, None] > n[None]) + .5 * (p[:, None] == n[None])).mean()) if len(p) and len(n) else np.nan
F = [r for r in D if r['st'] == 'faint']; bl = {r['pair']: r for r in F if r['kind'] == 'blank'}; re = [r for r in F if r['kind'] == 'real']; sy = [r for r in F if r['kind'] == 'synth']
blank_all = [r['sc_pc'] for r in F if r['kind'] == 'blank']
for r in re:
    it = IDX.get(r['comp']); r['cst'] = it['strength'] if it else None; r['cel'] = elig(r['comp']) if it else None; r['ctm'] = it['tmed'] if it else None
SEGS = sorted({r['seg'] for r in F}); rng = np.random.default_rng(zlib.crc32(b'fd2')); DR = [rng.integers(len(SEGS), size=len(SEGS)) for _ in range(1000)]
def boot(fn):
    v = []
    for d in DR:
        c = {}; [c.__setitem__(SEGS[i], c.get(SEGS[i], 0) + 1) for i in d]; v.append(fn(c))
    v = np.array(v); v = v[~np.isnan(v)]; return f'[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]'
rep = lambda rs, c: [r for r in rs for _ in range(c.get(r['seg'], 0))]
groups = {'comp faint & eligible (= bank-like)': lambda r: r['cst'] == 'faint' and r['cel'], 'comp faint, NOT eligible': lambda r: r['cst'] == 'faint' and not r['cel'],
          'comp mid/strong (faint fragment)': lambda r: r['cst'] in ('mid', 'strong'), 'no comp': lambda r: r['cst'] is None}
print('synth (all):', len(sy), 'AUC vs all faint blanks', round(auc([r['sc_pc'] for r in sy], blank_all), 3), boot(lambda c: auc([r['sc_pc'] for r in rep(sy, c)], [r['sc_pc'] for r in rep([r for r in F if r['kind'] == 'blank'], c)])))
for g, fn in groups.items():
    rr = [r for r in re if fn(r)]
    if not rr: print(g, 0); continue
    print(f'{g}: n crops {len(rr)} units {len({r["uid"] for r in rr})} segs {len({r["seg"] for r in rr})}  AUC vs all faint blanks {auc([r["sc_pc"] for r in rr], blank_all):.3f}',
          boot(lambda c: auc([r['sc_pc'] for r in rep(rr, c)], [r['sc_pc'] for r in rep([r for r in F if r['kind'] == 'blank'], c)])),
          f' Pc32 mean {np.mean([r["a3"][0] for r in rr]):.3f}  unit tmed {np.mean([r["tmed"] for r in rr]):.1f} comp tmed {np.mean([r["ctm"] for r in rr]):.1f}  unk {np.median([r["unk"] for r in rr]):.0f}')
rr = [r for r in re if not (r['cst'] == 'faint' and r['cel'])]
print('real minus bank-like subset: n', len(rr))
# the synthetic side: source comp strengths are faint by construction (bank.by['faint']); src attribution = first planted unit only (approx)
