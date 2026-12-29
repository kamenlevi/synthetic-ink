"""count_blank.py (lab scale128): how many crops of BIG1's 152 windows hold blanked papyrus (all 17 layers zero)? Scans and masks only, no label, no answer."""
import json, numpy as np, os
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out/big1/look'; K = json.load(open(f'{L}/KEY.json')); n = {}
for k, name in sorted(K.items()):
    v = np.load(f'{L}/w{k}.npy', mmap_mode='r'); p = np.unpackbits(np.load(f'{L}/p{k}.npy'), axis=-1).astype(bool); z = ~np.asarray(v[8]).astype(bool); z = z & (np.asarray(v[::4]) == 0).all(0); c = z.astype(np.int32).cumsum(0).cumsum(1); c = np.pad(c, ((1, 0), (1, 0))); a = n.setdefault('Paris 4' if name.startswith('P4_') else '0814', [0, 0, 0, 0, []])
    a[0] += 1; q = [(c[y + 128, x + 128] - c[y, x + 128] - c[y + 128, x] + c[y, x]) / 16384 for y in range(0, 897, 64) for x in range(0, 897, 64) if p[y + 32:y + 96, x + 32:x + 96].any()]; q = np.array(q); a[1] += len(q); a[2] += int((q > 0).sum()); a[3] += int((q >= .1).sum()); a[4].append(float((q >= .1).mean()))
for s, a in n.items(): print(s, a[0], 'windows,', a[1], 'crops looked at,', a[2], 'with any blank px,', a[3], f'with a tenth or more; share by window: median {np.median(a[4]):.2f}, largest {max(a[4]):.2f}')
