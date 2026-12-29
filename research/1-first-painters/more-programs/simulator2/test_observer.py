"""Controls for observer.py on a FAKE bank (no real data): correlated noise 'papyrus', disk-and-bar 'letters' labelled 1, blank ring 0, rest 255; paint = strength * IQR-unit bump
with a depth profile, added inside the letter. Variants L/H/V10/V13 at known strengths, M = half L half H, W = strength 0 (NULL: its gain must be ~0). Checks:
 (1) realised strength ~ the designed one; (2) gain rises with strength; (3) NULL W gain within +-.01; (4) held-out close to own (no overfit); (5) a 'place-only' bank (paint absent,
 but the letter's place darker in X0 AND X) gives paint gain ~0 (places trap)."""
import os, sys, json, subprocess
import numpy as np
from scipy import ndimage as ndi
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(H), 'tiny', 'fake_bank'); os.makedirs(OUT, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 96; r = np.random.default_rng(1); prof = np.exp(-((np.arange(17) - 8.5) / 3.0) ** 2); MED, IQR = 120., 20.
def papyrus():
    z = ndi.gaussian_filter(r.standard_normal((17, 128, 128)), (1.5, 1.0, 3.0)) * 9 + ndi.gaussian_filter(r.standard_normal((17, 128, 128)), (2, 6, 6)) * 25; return z
def letter():
    yy, xx = np.mgrid[:128, :128]; c = r.integers(40, 88, 2); rad = r.integers(10, 20); K = (np.hypot(yy - c[0], xx - c[1]) < rad) & (np.hypot(yy - c[0], xx - c[1]) > rad - 6)
    K |= (np.abs(yy - c[0]) < 3) & (np.abs(xx - c[1]) < rad); y = np.full((128, 128), 255, np.uint8); D = ndi.distance_transform_edt(~K); y[(D >= 8)] = 0; y[K] = 1; return y, K
DOSE = dict(L=.068, V10=.10, V13=.13, H=.17, W=0.0)
X0 = np.lib.format.open_memmap(f'{OUT}/X0.npy', 'w+', np.uint8, (N, 17, 128, 128)); XV = {v: np.lib.format.open_memmap(f'{OUT}/X_{v}.npy', 'w+', np.uint8, (N, 17, 128, 128)) for v in list(DOSE) + ['M']}
Y = np.lib.format.open_memmap(f'{OUT}/Y.npy', 'w+', np.uint8, (N, 128, 128)); places = []; place_only = '--place' in sys.argv
for j in range(N):
    z = papyrus(); y, K = letter(); pl = f'p{j % 12}'; places.append(pl)
    if place_only: z[:, K] -= 0.3 * IQR * prof[:, None]                                                      # the letter's PLACE is darker, with and without paint
    base = MED + z; X0[j] = np.clip(np.rint(base), 0, 255); Y[j] = y; Kb = ndi.gaussian_filter(K.astype(float), 1.0); Kb /= Kb[K].mean()
    for v, d in DOSE.items():
        dd = 0.0 if place_only else d; e = dd * IQR * prof[:, None, None] / (prof @ prof / np.linalg.norm(prof)) * Kb[None]; XV[v][j] = np.clip(np.rint(base + e), 0, 255)
    d = DOSE['L'] if j % 2 else DOSE['H']; d = 0.0 if place_only else d; e = d * IQR * prof[:, None, None] / (prof @ prof / np.linalg.norm(prof)) * Kb[None]; XV['M'][j] = np.clip(np.rint(base + e), 0, 255)
for a in [X0, Y, *XV.values()]: a.flush()
np.savez(f'{OUT}/meta1.npz', st=np.tile([MED, IQR], (N, 1)), place=np.array(places), win=np.array(places), letter=np.arange(N))
print('fake bank', OUT, N, 'place-only' if place_only else 'paint')
