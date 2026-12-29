"""trace_map.py OUT.json: which files does bigmap.py open to load a 107 M reader and map one window? Same audit hook as trace_real1.py, on made-up weights (the small stand-in for size H) and one made-up window. No scan, no label, no score."""
import sys, os
SEEN = set()
def hook(ev, a):
    if ev == 'open' and a and isinstance(a[0], (str, bytes, os.PathLike)): SEEN.add(os.path.abspath(os.fsdecode(a[0])))
sys.addaudithook(hook); os.environ['DEV'] = 'cpu'; os.environ['POD_DRY'] = '1'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, hashlib, tempfile, numpy as np, bigmap as M, big1 as B
R2, px, a2, torch = B.Q.frozen(); g = np.random.default_rng(1)
with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
    torch.save(B.reader(px, a2, 5, 'H', torch).state_dict(), f'{d}/H.pt'); P = np.zeros((1024, 1024), bool); P[300:400, 300:400] = True; np.save(f'{d}/w000.npy', g.integers(60, 200, (17, 1024, 1024)).astype(np.uint8)); np.save(f'{d}/p000.npy', np.packbits(P, axis=-1)); json.dump(dict(stats=[[120., 40.]]), open(f'{d}/INDEX.json', 'w')); M.cmd_map(d, d, 'T', f'{d}/H.pt', 'H', '1')
for m in list(sys.modules.values()):
    f = getattr(m, '__file__', None); f and SEEN.add(os.path.abspath(f))
F = {p: hashlib.md5(open(p, 'rb').read()).hexdigest() for p in sorted(SEEN) if p.startswith(('LABS/', 'DISK/')) and '/.venv/' not in p and '__pycache__' not in p and os.path.isfile(p) and p != os.path.abspath(__file__)}
json.dump(F, open(sys.argv[1], 'w'), indent=1); print('TRACED', len(F), 'files', round(sum(os.path.getsize(p) for p in F) / 1e6, 1), 'MB; not code:', [p for p in F if not p.endswith('.py')])
