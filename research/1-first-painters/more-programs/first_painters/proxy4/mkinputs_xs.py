""""""
import sys, json, os, hashlib
def m5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f: [h.update(b) for b in iter(lambda: f.read(1 << 22), b'')]
    return h.hexdigest()
T = 'DISK/prizes_renders/the painter lab/a3_deltas'; D = {c: f'{T}/a3-paintall-{m}/out/A3_{c}' for c, m in (('0A', 'm1'), ('0B', 'm1'), ('1A', 'm0'), ('1B', 'm0'))}; F = {}; cal, out = sys.argv[1:3]
for c, d in D.items():
    p = f'{d}/PAINT_A3_{c}.json'; J = json.load(open(p)); F[p] = m5(p)
    for n, h in J['files'].items(): F[f'{d}/{n}'] = m5(f'{d}/{n}'); assert F[f'{d}/{n}'] == h, n
    print(c, len(J['files']), 'files match', flush=True)
if cal != 'none': F[cal] = m5(cal)
json.dump(dict(cells=D, calib=cal, once='LABS/first_painters/data/night/XS_READ_ONCE', files=F), open(out, 'x' if cal != 'none' else 'w'), indent=1); print(out, m5(out))
