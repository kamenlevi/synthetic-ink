"""layers.py: brightness and ink minus bare by layer, trial windows (fresh pieces) beside 12 of today's Paris 4 training windows."""
import glob, json, numpy as np
def prof(v, t, p): i, b = (t >= 128) & p, (t < 64) & p; a = v[:, b].astype(np.float32); return a.mean(1), v[:, i].mean(1) - a.mean(1)
rows = []
for f in sorted(glob.glob('trial/w*.npz')): z = np.load(f); rows.append((f, *prof(z['v'].transpose(2, 0, 1), z['t'], np.unpackbits(z['p'], axis=-1).astype(bool))))
K = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; sv, t, p = (np.load(f'{K}/{k}_0.npy', mmap_mode='r') for k in ('sv', 't', 'pap')); T = [prof(np.asarray(sv[i]), np.where((t[i] >= 128) & (t[i] < 208), 100, t[i]), np.unpackbits(p[i], axis=-1).astype(bool)) for i in range(5, 180, 15)]
print('layers 6..22'); s = lambda a: ' '.join(f'{x:5.1f}' for x in a)
for f, b, d in rows: print(f[6:-4], 'sheet brightest at layer', 6 + int(b.argmax()), '| ink - bare', s(d))
B = np.array([x[0] for x in T]); D = np.array([x[1] for x in T]); print('today: brightest layers', (6 + B.argmax(1)).tolist()); print('today, mean ', s(D.mean(0))); print('today, spread', s(D.std(0))); print('fresh, mean ', s(np.mean([r[2] for r in rows], 0)))
