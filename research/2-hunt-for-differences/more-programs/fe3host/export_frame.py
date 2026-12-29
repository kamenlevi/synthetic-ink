"""lab p4method export_frame.py ((300b) 91a67d2b): per-letter inputs for lab diverse's frame_test.py 384457ba, from disjoint.py's PREP files. Prints counts only, never a mean.
p = log mean over K, letter - NEAR 1, 17 absolute layers; pl = bare D - NEAR 1, same form. Surface E3 = disjoint pick (NEAR 2, 3), so letter, NEAR 1 and D are all outside it. E4 = the filed 'depth' record. Rows = set S in the filed letter order, finite E4 only.
"""
import sys, json, hashlib, numpy as np
H = 'LABS/fe3host/out/disjoint'; LB = 'LABS/'; h = sys.argv[1]
f, m = {'P4A': (f'{LB}/fe3host/out/T_P4_VC_P4A.json', '9dc74c58b5737a9f1761fca1f20881a4'), 'P4B': (f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'cd2ef46231bf393febfba976e37e91d3')}[h]
md = lambda x: hashlib.md5(open(x, 'rb').read()).hexdigest(); md(f) == m or sys.exit('filed json md5'); J = json.load(open(f))['depth']; Z = np.load(f'{H}/PREP_{h}.npz'); w, fin, S = Z['w'], Z['fin'], Z['S']
o = np.array([q for x in sorted(set(w[fin].tolist())) for q in np.flatnonzero(fin & (w == x))]); len(o) == len(J) or sys.exit('letter count')
L = np.log(np.maximum(Z['P64'], 1e-6)); prof = np.array([r['prof'] for r in J], float); e = float(np.abs((L[o, 0] - L[o, 1]) - prof).max()); e < 1e-9 or sys.exit(f'letter order / values differ from the filed prof: {e}')          # joins every row to its filed record
all(str(Z['place'][q]) == r['place'] for q, r in zip(o, J)) or sys.exit('place order'); E4 = np.array([np.nan if r['E4'] is None else r['E4'] for r in J], float); k = S[o] & np.isfinite(E4); q = o[k]
out = f'{H}/REAL_{h}.npz'; np.savez(out, p=L[q, 0] - L[q, 1], pl=L[q, 4] - L[q, 1], E3=Z['s_disjoint'][q], E4=E4[k], place=Z['place'][q], s_filed=Z['surf'][q], w=w[q], own=Z['own'][q], d_N1=Z['dist'][q, 1], d_D=Z['dist'][q, 4])
R = np.load(out); print(f'{out} {md(out)}: {len(q)} letters, {len(set(R["place"].tolist()))} places; filed prof reproduced (max |diff| {e:.1e}); all finite {all(np.isfinite(R[c]).all() for c in ("p", "pl", "E3", "E4"))}; NEAR 1 at >= 21 px: {int((R["d_N1"] >= 21).sum())}; D nearest {R["d_D"].min():.0f} px')
