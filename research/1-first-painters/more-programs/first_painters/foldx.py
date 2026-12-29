"""the painter lab fold-X background mask for 0211 renders (geometry only; no render pixel is read).
FOLDX[T] = ALLOW[T] (READERWORK8 A1 allow-mask 984890ed: SPIRAL px mask minus LIST_070 80 + LIST_74c top-10 (3ee1f7ca); T15-T17 known places and
null turns T12/T14/T19/T23 absent)  AND  theta in (0, 180) deg about the per-z umbilicus  AND  physical distance to the split plane >= 2.5 mm.
theta = atan2(Y - uy(Z), X - ux(Z)); the split half-planes theta = 0 and theta = 180 lie in one plane through the axis, so the distance of a voxel
to the nearer split half-plane is r * |sin(theta)| = |Y - uy(Z)| (axis taken locally vertical; it tilts < 0.1 rad). 2.5 mm / 9.362 um = 267.0 vox.

The crop sampler additionally requires the WHOLE crop footprint inside FOLDX and outside ALLOW's excluded px (EXCL = T_x), so a crop never
touches LIST_070 / LIST_74c nor the buffer.
Umbilicus: SPIRAL's sp_common.UMB (VC PLACE-umbilicus-PLACE.json), linear interpolation in z (as sp_common.umb).
Output: DISK/prizes_renders/the painter lab/geom/FOLDX.npz (+ FOLDX_INFO.json with area shares)."""
import json, hashlib, os, sys
import numpy as np
PX = 'DISK/prizes_renders/SPIRAL/ink/in_ef/px'; ALLOW = 'DISK/prizes_renders/READERWORK8/a1/ALLOW.npz'
UMB = 'DATA/firstletters/data/wave1/PHerc0211/representations/umbilicus/PLACE-umbilicus-PLACE.json'
OUT = 'DISK/prizes_renders/the painter lab/geom'; BUF_MM = 2.5; VOX_UM = 9.362; BUF = BUF_MM * 1000 / VOX_UM
assert hashlib.md5(open(ALLOW, 'rb').read()).hexdigest() == '984890ed098f89bf36aa107b1PLACE_A9146', 'ALLOW md5'
EXCLUDED_TURNS = {12, 14, 15, 16, 17, 19, 23}
cp = np.array(sorted([[c['z'], c['x'], c['y']] for c in json.load(open(UMB))['control_points']]), float)
def umb(z): return np.interp(z, cp[:, 0], cp[:, 1]), np.interp(z, cp[:, 0], cp[:, 2])
A = np.load(ALLOW); os.makedirs(OUT, exist_ok=True); out, info = {}, {}
for t in sorted((f for f in A.files if not f.endswith('_x')), key=lambda s: int(s[1:])):
    n = int(t[1:]); assert n not in EXCLUDED_TURNS, t
    al = A[t].astype(bool); ex = A[t + '_x'].astype(bool)
    Y = np.load(f'{PX}/{t}_Y.npy', mmap_mode='r'); Z = np.load(f'{PX}/{t}_Z.npy', mmap_mode='r'); m = np.load(f'{PX}/{t}_mask.npy').astype(bool)
    assert Y.shape == al.shape == m.shape, (t, Y.shape, al.shape)
    dy = np.full(al.shape, np.nan, np.float32)
    for r0 in range(0, al.shape[0], 512):
        z = np.asarray(Z[r0:r0 + 512], np.float64); y = np.asarray(Y[r0:r0 + 512], np.float64)
        dy[r0:r0 + 512] = (y - umb(z)[1]).astype(np.float32)
    ok = al & m & np.isfinite(dy)
    fx = ok & (dy >= BUF); fy = ok & (dy <= -BUF); buf = ok & (np.abs(dy) < BUF)
    out[t] = fx; out[t + '_y'] = fy; out[t + '_x'] = ex   # excluded (LIST_070/LIST_74c) px carried along for the crop rule
    info[t] = dict(allow_Mpx=round(float(ok.sum()) / 1e6, 3), foldx_Mpx=round(float(fx.sum()) / 1e6, 3), foldy_Mpx=round(float(fy.sum()) / 1e6, 3),
                   buffer_Mpx=round(float(buf.sum()) / 1e6, 3))
    print(t, info[t], flush=True)
np.savez_compressed(f'{OUT}/FOLDX.npz', **out)
tot = {k: round(sum(v[k] for v in info.values()), 2) for k in ('allow_Mpx', 'foldx_Mpx', 'foldy_Mpx', 'buffer_Mpx')}
json.dump(dict(rule=__doc__, buf_vox=BUF, turns=info, total=tot, allow_md5='984890ed098f89bf36aa107b1PLACE_A9146', umb=UMB), open(f'{OUT}/FOLDX_INFO.json', 'w'), indent=0)
print('TOTAL', tot, 'FOLDX md5', hashlib.md5(open(f'{OUT}/FOLDX.npz', 'rb').read()).hexdigest())
