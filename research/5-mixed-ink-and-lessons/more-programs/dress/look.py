import numpy as np, glob
for f in glob.glob('DISK/Prizes/OWNINK/crops/learn_*v0_38_1.npz') + glob.glob('DISK/Prizes/DRESS/crops/learn_m_*.npz'):
    z = np.load(f, allow_pickle=True); print(f, {k: z[k].shape for k in z.files}); r = z['rec'] if 'rec' in z.files else None
    if r is not None: print(r[:4].tolist(), 'strokes', len(np.unique(r[:200, 0])), 'col1', np.unique(r[:200, 1])[:30].tolist())
