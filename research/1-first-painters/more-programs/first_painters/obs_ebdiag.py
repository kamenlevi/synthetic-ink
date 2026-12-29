"""Report-only: runs the UNEDITED code/obs.py (runpy, same argv; OUT.json unchanged) and writes OUT.eb.json: per crop (kind, bin, seg, win, uid,
pair / real_uid) the empty_bins decomposition on the cue voxels (cue mask x layers 6..21): min, max, range, q.1 / q1 / q99 / q99.9, n distinct,
empty_bins, empties below q1 / inside [q1, q99] / above q99, and how many empty values NEVER occur in the window's layers 6..21 at all (comb test:
window-level occupied set pooled over layers 6..21, and per layer: empty values absent from every layer's window occupied set)."""
import sys, os, json, runpy
import numpy as np
OBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'obs.py')
sys.argv = [OBS] + sys.argv[1:]; G = runpy.run_path(OBS, run_name='__main__')
OCC = {}
def occ(win):
    if win not in OCC:
        sv = np.load(f"{G['ALLW'][win]}/sv.npy", mmap_mode='r')[6:22]; OCC[win] = np.stack([np.bincount(np.asarray(l).ravel(), minlength=256) > 0 for l in sv])
    return OCC[win]
rows = []
SC = G['run_obs'](G['F_A3'], lambda *a: G['fit_lr'](*a, lam=1. / (G['C_A3'] * len(a[2]))), 'pc')   # the obs argus3 real-vs-blank model's score per crop (= SvB / PC input)
for ii, d in enumerate(G['data']):
    m = d['_mask']
    if m.sum() < 5: continue
    v = d['x'][6:22][:, m]; vf = v.ravel(); lo, hi = int(vf.min()), int(vf.max()); h = np.bincount(vf, minlength=256)
    q = np.percentile(vf, [.1, 1, 99, 99.9]); emp = np.array([g for g in range(lo, hi + 1) if h[g] == 0]); O = occ(d['win'])
    rows.append(dict(kind=d['kind'], st=d['st'], win=d['win'], uid=d['uid'], pair=d.get('pair') or d.get('real_uid'), src=d.get('src'), cy=d['_cy'], cx=d['_cx'], pc_score=None if np.isnan(SC[ii]) else float(SC[ii]), b=float(d['b']), n=int(vf.size), min=lo, max=hi, range=hi - lo,
                     q=q.tolist(), ndist=int((h > 0).sum()), eb=int(len(emp)), eb_lo=int((emp < q[1]).sum()) if len(emp) else 0,
                     eb_hi=int((emp > q[2]).sum()) if len(emp) else 0, eb_never_window=int((~O.any(0)[emp]).sum()) if len(emp) else 0,
                     eb_never_any_layer_crop=int(sum(not O[l, g] for g in emp for l in range(16)) / 16) if len(emp) else 0))
json.dump(dict(obs_out=G['A'].out, rows=rows), open(G['A'].out[:-5] + '.eb.json', 'w'))
