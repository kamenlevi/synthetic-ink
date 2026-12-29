"""cnt0343.py: how much clear ink is on 0343P's fine maps (2.215 um, the same map maker as Paris 4's)? Reduced to 8.86 um px; a mark = connected ink >= 128 of at least 120 px, clear = median >= 208, as in p4pack.py."""
import glob, numpy as np, tifffile, cv2, os, json, urllib.request as u, urllib.parse as q
from scipy import ndimage as nd
cv2.setNumThreads(1); R = json.load(open('out/OTHER_SCROLLS.json')); k = [k for p, _, f in R['PHerc0343P'] for k, s in f if '8.64um' in k and 'PLACE' in k and k.endswith('.tif')]; o = 'dl0343P/coarse_one.tif'
if not os.path.exists(o): open(o, 'wb').write(u.urlopen(u.Request('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/' + q.quote(k[0]), headers={'User-Agent': 'python'}), timeout=60).read())
with tifffile.TiffFile(o) as T: print('the 8.64 um map of 0_b2', T.pages[0].shape, 'its fine map', tifffile.TiffFile('dl0343P/PLACE-0_b2.tif').pages[0].shape)
S = np.zeros(4)
for p in sorted(glob.glob('dl0343P/2*.tif')):
    a = cv2.resize(tifffile.imread(p), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); l, n = nd.label(a >= 128); z = np.bincount(l.ravel(), minlength=n + 1); w = [i for i in range(1, n + 1) if z[i] >= 120]; ob = nd.find_objects(l); m = [float(np.median(a[ob[i - 1]][l[ob[i - 1]] == i])) for i in w]; c = [i for i, x in zip(w, m) if x >= 208]; e = 8.86e-4 ** 2; r = [(a > 0).sum() * e, (a >= 128).sum() * e, len(c), sum(z[i] for i in c) * e]; S += r; print(f'{os.path.basename(p)[:28]:28s} map {r[0]:.2f} cm2, ink {r[1]:.2f}, marks {len(w)}, clear {r[2]} with {r[3]:.2f} cm2', flush=True)
print('sum', S.round(2).tolist())
