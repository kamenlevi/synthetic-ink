"""trace_real1.py OUT.json: which files does real1.py's training open on this Mac? Runs cmd_train's own steps up to the pools on a few windows of each pack. Trains nothing, scores nothing, opens no letter list.
Same audit hook as the painter lab's trace.py."""
import sys, os
SEEN = set()
def hook(ev, a):
    if ev == 'open' and a and isinstance(a[0], (str, bytes, os.PathLike)): SEEN.add(os.path.abspath(os.fsdecode(a[0])))
sys.addaudithook(hook); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, hashlib, real1 as M
[M.md5f(f) == m or M.stop(f) for f, m in M.PINS.items()]; M.Q.pins(); R2, px, a2, torch = M.Q.frozen(); U = px.us(); D, tr, src = M.pack0(a2, px, R2); M.Pool(D, px, U, src[:2], src); KP = f'{M.Q.P4D}/kits/kit_P4B'; json.load(open(f'{KP}/KIT_P4.json')); DP = R2.A.Data(KP, 0); M.Pool(DP, px, U, DP.names[:2], None); [R2.M.ts('0B', s) for s in M.STARTS]; px.build_net(a2.NETS['HS']); R2.C.spot
for m in list(sys.modules.values()):
    f = getattr(m, '__file__', None); f and SEEN.add(os.path.abspath(f))
ROOTS = ('LABS/', 'DISK/')
def md5(p):
    q = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): q.update(b)
    return q.hexdigest()
F = {p: dict(bytes=os.path.getsize(p), md5=md5(p)) for p in sorted(SEEN) if p.startswith(ROOTS) and '/.venv/' not in p and '__pycache__' not in p and os.path.isfile(p) and p != os.path.abspath(__file__)}
json.dump(dict(files=F, code=md5(M.MY)), open(sys.argv[1], 'w'), indent=1); print('TRACED', len(F), 'files', round(sum(q['bytes'] for q in F.values()) / 1e6), 'MB', f'footprint {M.foot():.0f} MB'); print('\n'.join(f"{q['bytes'] / 1e6:9.2f} MB {p.replace('LABS/', '')}" for p, q in F.items() if not p.endswith('.py')))
