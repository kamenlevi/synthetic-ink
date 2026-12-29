"""the painter lab bleed check (the lead 22:0x): are 'faint' bank components ink on THIS sheet, or a neighbour sheet / verso picked up by the 2-D teacher?
Per bank component: residual depth profile (mean of R over its ink mask, 28 layers) -> band of its maximum: near (layers 9-18) / deep (>= 22 or <= 5) / other.
Per window: raw SV density profile over depth at teacher-blank papyrus (mean per layer) + its local maxima (sheets). Per component: raw SV profile
"""
import sys, json, glob, os, numpy as np
from scipy import ndimage as ndi
B, D, O = sys.argv[1:4]; I = json.load(open(f'{B}/INDEX.json'))['items']; out = []; winprof = {}
for it in I:
    z = np.load(f"{B}/{it['name']}.npz"); R = z['R'].astype(np.float32); m = z['mask']
    pr = R[:, m].mean(1); k = int(np.argmax(pr)); band = 'near' if 9 <= k <= 18 else ('deep' if (k >= 22 or k <= 5) else 'other')
    w = it['win']
    if w not in winprof:
        sv = np.load(f'{D}/{w}/sv.npy', mmap_mode='r'); t = np.load(f'{D}/{w}/truth.npy'); pap = np.load(f'{D}/{w}/pap.npy')
        bl = (t <= 64) & pap & ~(ndi.distance_transform_edt(~(t >= 64)) < 8); winprof[w] = (np.asarray(sv)[:, bl].mean(1), np.asarray(sv), int(z['y0']), int(z['x0']))
    wp, sv, _, _ = winprof[w]; y0, x0 = int(z['y0']), int(z['x0']); h, ww = m.shape
    raw = sv[:, y0:y0 + h, x0:x0 + ww][:, m].mean(1)
    out.append(dict(name=it['name'], st=it['strength'], tmed=it['tmed'], band=band, kmax=k, res=pr.tolist(), raw=raw.tolist(), win=w))
    if len(winprof) > 3: winprof.pop(next(iter(winprof)))
from collections import Counter
print(Counter((o['st'], o['band']) for o in out))
np.set_printoptions(precision=0, suppress=True, linewidth=220)
for st in ('faint', 'mid', 'strong'):
    for bd in ('near', 'deep', 'other'):
        S = [o for o in out if o['st'] == st and o['band'] == bd]
        if not S: continue
        print(st, bd, len(S)); print('  res', np.mean([o['res'] for o in S], 0)); print('  raw', np.mean([o['raw'] for o in S], 0))
json.dump(out, open(O, 'w'))
