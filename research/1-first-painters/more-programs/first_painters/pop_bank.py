"""the painter lab recto-zone bank + signature (bleed rule, the lead 22:0x). A component is 'near' iff the argmax over layers of its mean residual on its
ink mask lies in public layers 9..18 (this sheet's recto zone; surface 13.5; the neighbour sheet's density peak sits at layers >= 22 in the
windows' raw profile, code/bleed_check.py). Deep (argmax >= 22 or <= 5) and 'other' components are excluded from planting (kept on disk as a
separate bleed class for hard negatives later). Writes BANK_OUT/INDEX.json (items + npz_dir -> the c1 npz files) and BANK_OUT/SIG.json with the
gen.py signature keys recomputed on near components only: centerline[st] {mean, sd, n} + pca[st] {components, explained} from the mean
"""
import sys, json, os, numpy as np
from scipy import ndimage as ndi
B, BL, O = sys.argv[1:4]; MODE = sys.argv[4] if len(sys.argv) > 4 else 'near'; os.makedirs(O, exist_ok=True)
I = json.load(open(f'{B}/INDEX.json')); band = {o['name']: o['band'] for o in json.load(open(BL))}
items = [it for it in I['items'] if MODE == 'all' or band[it['name']] == 'near']
json.dump(dict(doc=__doc__, src_index=f'{B}/INDEX.json', npz_dir=B, rule=('ALL components (population, no selection)' if MODE == 'all' else 'argmax layer of mask-mean residual in 9..18'), n=len(items), items=items),
          open(f'{O}/INDEX.json', 'w'), indent=0)
SI = {'faint': 0, 'mid': 1, 'strong': 2}; WB = [0, 12, 20, 28, 40, 1e9]; L = 28
S = np.zeros((3, 5, 28, L)); N = np.zeros((3, 5, 28)); CL = {s: [] for s in SI}
for it in items:
    z = np.load(f"{B}/{it['name']}.npz"); R = z['R'].astype(np.float32); m = z['mask']; wgt = z['weight'].astype(np.float32) > 0
    edt = ndi.distance_transform_edt(m); rid = m & (edt >= ndi.maximum_filter(edt, 3)) & (edt >= 1)
    if not rid.any(): continue
    si = SI[it['strength']]; wi = int(np.searchsorted(WB, it['width'], side='right') - 1)
    inside = np.minimum(ndi.distance_transform_edt(~rid), 15).astype(int); outside = -np.minimum(np.ceil(ndi.distance_transform_edt(~m)), 12).astype(int)
    d = np.where(m, inside, outside) + 12; sel = wgt & (d >= 0)
    for k in np.unique(d[sel]):
        mm = sel & (d == k); S[si, wi, k] += R[:, mm].sum(1); N[si, wi, k] += mm.sum()
    CL[it['strength']].append(R[:, rid].mean(1))
Dm = np.where(N[..., None] > 0, S / np.maximum(N[..., None], 1), np.nan)
sig = dict(doc='the painter lab near-band signature (near_bank.py)', D_mean=np.nan_to_num(Dm).tolist(), D_n=N.tolist(), centerline={}, pca={})
for st, X in CL.items():
    X = np.array(X); mu = X.mean(0); u, s, vt = np.linalg.svd(X - mu, full_matrices=False); ev = s ** 2 / (s ** 2).sum()
    sig['centerline'][st] = dict(n=len(X), mean=mu.tolist(), sd=X.std(0).tolist(), depth_of_max=int(np.argmax(mu)))
    sig['pca'][st] = dict(components=vt[:5].tolist(), explained=ev[:5].tolist())
    np.set_printoptions(precision=1, suppress=True, linewidth=220); print(st, len(X), 'mean', mu, 'pca expl', ev[:3])
json.dump(sig, open(f'{O}/SIG.json', 'w'))
from collections import Counter; print('near items', len(items), Counter(i['strength'] for i in items))
