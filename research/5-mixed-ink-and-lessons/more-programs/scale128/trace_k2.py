"""
Same audit hook as the painter lab's trace.py."""
import sys, os
SEEN = set()
def hook(ev, a):
    if ev == 'open' and a and isinstance(a[0], (str, bytes, os.PathLike)): SEEN.add(os.path.abspath(os.fsdecode(a[0])))
sys.addaudithook(hook); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, hashlib, kill2 as K
K.pins(); R2, px, a2, torch = K.Q.frozen(); w = json.load(open(K.FIRST))
for s in K.STARTS: f = K.Feed(s); assert K.sums(*f.at(0))[2:] == w[str(s)][0][2:]; K.Q.reader(s, px, a2, torch); json.load(open(K.Q.LOG('r3-dvb4', 'DVB4').replace('SEED', str(s))))['batches']; del f
for m in list(sys.modules.values()):
    f = getattr(m, '__file__', None); f and SEEN.add(os.path.abspath(f))
ROOTS = ('LABS/', 'DISK/')
def md5(p):
    q = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): q.update(b)
    return q.hexdigest()
F = {p: dict(bytes=os.path.getsize(p), md5=md5(p)) for p in sorted(SEEN) if p.startswith(ROOTS) and '/.venv/' not in p and '__pycache__' not in p and os.path.isfile(p) and p != os.path.abspath(__file__)}
json.dump(dict(files=F, code=md5(K.MY)), open(sys.argv[1], 'w'), indent=1); print('TRACED', len(F), 'files', sum(q['bytes'] for q in F.values()) / 1e6, 'MB', f'footprint {K.foot():.0f} MB'); print('\n'.join(p for p in F if 'PAINTERS' not in p))
