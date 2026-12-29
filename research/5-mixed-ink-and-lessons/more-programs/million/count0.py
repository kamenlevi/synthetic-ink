"""lab million count0.py: how much CLEAR public ink lies on this Mac for teaching? Label maps only, no scan, no reader. Half P4A of Paris 4 (kit_P4B's 180 training windows).
A mark counts if its middle grey is 208 or more (lab realp4's line for 'clear') and it has 120 px or more; px at label 128 or more, on papyrus."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, time, numpy as np, cv2; cv2.setNumThreads(1)
K = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; t0 = time.process_time(); S = json.load(open(f'{K}/STORES.json'))['stores']; SP = json.load(open(f'{K}/SPLIT_P4.json'))['cells']['P4B']; test = set(SP['test'])
assert not test & set(S), 'a judge window is in the kit'
T, P = np.load(f'{K}/t_0.npy', mmap_mode='r'), np.load(f'{K}/pap_0.npy', mmap_mode='r'); R = []
for w, (_, r) in S.items():
    t, p = np.array(T[r]), np.unpackbits(np.array(P[r]), axis=-1).astype(bool); n, C, st, _ = cv2.connectedComponentsWithStats(((t >= 128) & p).astype(np.uint8), connectivity=8); c = []
    for i in range(1, n):
        x, y, a, b, k = st[i]
        if k >= 120: q = t[y:y + b, x:x + a][C[y:y + b, x:x + a] == i]; c.append((k, np.median(q)))
    c = np.array(c).reshape(-1, 2); ok = c[:, 1] >= 208; al = (t <= 64) & p & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8); R.append((c[ok, 0].sum(), ok.sum(), c[~ok, 0].sum(), (~ok).sum(), al.sum(), (c[ok, 0] >= 1500).sum()))
R = np.array(R, float); s = R.sum(0); print(f'{len(R)} windows, clear ink px {s[0]:,.0f} in {s[1]:.0f} marks ({s[5]:.0f} of 1,500 px or more); other marks {s[3]:.0f} with {s[2]:,.0f} px; bare px {s[4]:,.0f}; worth {s[0] / 6656:,.0f} made letters of 6,656 px; {time.process_time() - t0:.0f} core s')
