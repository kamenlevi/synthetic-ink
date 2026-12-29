"""power57.py: lab scale128's power_real2.one() for the 57 open windows of 0814 (39 places) instead of the fresh set (106). Made-up numbers only. Columns: calm / noisy (place noise .04 / .06)."""
import sys; sys.path.insert(0,'LABS/scale128/code'); import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import power_real2 as P
import numpy as np
for pl,pc in ((106,9),(39,8),(39,6)):
    print(f'{pl} places on {pc} pieces: true gain | HELPS | closes (upper end < +.03) | half width')
    for t in (0,.014,.022,.026,.03,.042):
        r=[np.mean([P.one(t,sp,places=pl,pieces=pc) for _ in range(1000)],0) for sp in (.04,.06)]; print(f'  {t:+.3f} | {r[0][0]:.2f} / {r[1][0]:.2f} | {r[0][1]:.2f} / {r[1][1]:.2f} | {r[0][3]:.3f} / {r[1][3]:.3f}',flush=True)
