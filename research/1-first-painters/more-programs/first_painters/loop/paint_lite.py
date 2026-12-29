"""loop/paint_lite.py HALF VERSION.json K0 K1 OUT.npz [KNOWN.npz]: the driver's painting job (crops_loop.py 9a8d64a3 `paint`, unchanged) on lab round6's light build (round6/tests/lite6.py cff4b519, run from its own place): only what painting never touches is left out. Temporary files go to loop/lite/tmp, not to the lab's folder.
With KNOWN.npz: the known answer. Every field of the new file must equal the full build's, byte for byte; prints PASS or FAIL. LITE_GB = its own memory limit (default here 5)."""
import sys, os, hashlib, runpy, tempfile, json
H = os.path.dirname(os.path.abspath(__file__)); LITE = 'LABS/round6/tests/lite6.py'; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
half, ver, k0, k1, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; known = sys.argv[6] if len(sys.argv) > 6 else None
assert m5(LITE) == 'cff4b5195c93b9a26c3605e0727e6f4a', 'lite6.py'; os.environ.setdefault('LITE_GB', '5'); V = json.load(open(ver)); side = {'P4A': 'A', 'P4B': 'B'}
_T = tempfile.TemporaryFile; tempfile.TemporaryFile = lambda *a, **k: _T(*a, **{**k, 'dir': f'{H}/lite/tmp'})
sys.path.insert(0, 'LABS/diverse_v3/v4/r1/code')
CLP = 'LABS/diverse_v3/v4/r1/code/crops_loop.py'; assert m5(CLP) == '9a8d64a33479c5348713f51ed3c6a3d0', 'crops_loop.py'
sys.argv = ['lite6.py', V['dir'], 'A', 'none']; G = runpy.run_path(LITE, run_name='lite6'); sys.argv = ['x']; import crops_loop as CL
CL.paint(half, 'LOOP', ver, k0, k1, out); print('peak footprint', round(G['PK'][0], 2), 'GB', flush=True)
if known:
    import numpy as np; a, b = np.load(out, allow_pickle=False), np.load(known, allow_pickle=False); bad = [k for k in sorted(set(a.files) | set(b.files)) if k not in a.files or k not in b.files or a[k].dtype != b[k].dtype or a[k].tobytes() != b[k].tobytes()]; print('KNOWN ANSWER', 'FAIL ' + str(bad) if bad else f'PASS: all {len(b.files)} fields equal, {len(b["X"])} crops', flush=True); sys.exit(bool(bad))
