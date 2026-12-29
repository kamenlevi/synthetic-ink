"""surfstep.py's reader on Paris4 P4B windows (training side for v3 on P4A). Fixes vs surfstep's P4B attempt: letter mask = teacher t >= 64 (cg5.clean_t's cut; t is a 0..255 teacher map,
not a label id map, so 't != 0' excluded every block); air level = the 5th percentile of first-two-layer block means over the windows used (stated rule, set before reading the profiles).
Physics grid PARIS4: r {0.3, 1.0, 1.65}, sD {1.5, 3, 5, 8, 12, 16, 20} um. Window halves (even / odd) = real vs real."""
import json, sys, os, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as TF, surfstep as SS
P4 = SS.P4; half = {r['win']: r['half'] for r in csv.DictReader(open(SS.PLACES), delimiter='\t')}
svp = np.load(f'{P4}/sv_0.npy', mmap_mode='r'); tp = np.load(f'{P4}/t_0.npy', mmap_mode='r'); stp = json.load(open(f'{P4}/STORES.json'))['stores']
idxB = sorted(v[1] for k, v in stp.items() if half.get(k) == 'P4B')[:100]
def blocks(i):
    a = np.asarray(svp[i]).astype(np.float32); lab = np.asarray(tp[i]); B = SS.B; L, H, W = a.shape; hb, wb = H // B, W // B
    A = a[:, :hb * B, :wb * B].reshape(L, hb, B, wb, B).mean((2, 4)).reshape(L, -1).T
    Z = (a[:, :hb * B, :wb * B] == 0).reshape(L, hb, B, wb, B).any(axis=(0, 2, 4)).ravel(); T = (lab[:hb * B, :wb * B] >= 64).reshape(hb, B, wb, B).any(axis=(1, 3)).ravel()
    return A[~Z & ~T]
AL = [blocks(i) for i in idxB]
air = float(np.percentile(np.concatenate([x[:, :2].mean(1) for x in AL] + [x[:, -2:].mean(1) for x in AL]), 5))
def prep(A):
    A = A.copy(); flip = np.abs(A[:, -2:] - air).max(1) < np.abs(A[:, :2] - air).max(1); A[flip] = A[flip][:, ::-1]; return A
res = dict(air=air, windows=len(idxB))
q = SS.read_blocks(prep(np.concatenate(AL)), air); res['P4B'] = q
print(f'P4B air {air:.1f}: blocks used {q["n"]} undershoot {q["undershoot"]:+.3f} at {q["under_at"]} | ' + ' '.join(f'{v:+.2f}' for v in q['mean']))
for nm, sub in (('even', AL[0::2]), ('odd', AL[1::2])):
    qq = SS.read_blocks(prep(np.concatenate(sub)), air); res[nm] = qq; print(f'  {nm}: undershoot {qq["undershoot"]:+.3f} n {qq["n"]} | ' + ' '.join(f'{v:+.2f}' for v in qq['mean']))
SP = TF.SCANS['PARIS4']; best = []
for r_ in (0.3, 1.0, 1.65):
    for sD in (1.5, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0):
        p = SS.read_blocks(SS.predicted(SP, r_, sD), 43.7)
        if p is None: print(f'PHYS r {r_} sD {sD}: rejected (ringing)'); continue
        m, d = np.array(p['mean']), np.array(q['mean']); sel = (SS.OFFS >= -3) & (SS.OFFS <= 1) & np.isfinite(m) & np.isfinite(d)
        dd = float(np.abs(m[sel] - d[sel]).max()); best.append((dd, r_, sD)); res[f'phys_r{r_}_sD{sD}'] = dict(p, maxdiff=dd)
        print(f'PHYS r {r_:.2f} sD {sD:4.1f}: undershoot {p["undershoot"]:+.3f} maxdiff(o-3..+1) {dd:.3f} | ' + ' '.join(f'{v:+.2f}' for v in p['mean']))
best.sort(); res['best'] = best[:3]; print('best', best[:3])
json.dump(res, open('out/SURFSTEP_P4B.json', 'w'), indent=1)
