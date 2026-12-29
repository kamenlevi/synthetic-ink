"""crops6_lite.py: round 6's painted crops for the painter lab's T0, all rows of one folder on ONE light build (tests/lite6.py, about 1.5 GB instead of 11; proven equal on round 5's 8 crop files). crops6.py paints them, unchanged; nothing is painted here.

Painted in blocks of BLOCK draws and joined on disk: one block in memory at a time (skeptic, 22 Dec: 1,200 draws at once would need about 3 GB). Every pair has its own seed, so the joined file is the one a single run writes, byte for byte."""
import sys, os, json, hashlib, time, tempfile
os.environ.setdefault('LITE_GB', '2.0'); BLOCK = int(os.environ.get('BLOCK', 150))
H = os.path.dirname(os.path.abspath(__file__)); md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); F, s, k0, k1, out = os.path.realpath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), os.path.realpath(sys.argv[5]); only = sys.argv[6].split(',') if len(sys.argv) > 6 else None
LITE = 'cff4b5195c93b9a26c3605e0727e6f4a'; md(f'{H}/tests/lite6.py') == LITE or sys.exit('tests/lite6.py is not the proven one'); md(f'{F}/crops6.py') == md(f'{H}/crops6.py') or sys.exit('the folder has another crops6.py'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('nice >= 15')
sys.argv = [f'{H}/tests/lite6.py', F, s, 'crops']; src = open(f'{H}/tests/lite6.py').read(); __file__ = f'{H}/tests/lite6.py'; exec(compile(src[:src.index("if __name__=='__main__':")], 'lite6-head', 'exec')); __file__ = f'{H}/crops6_lite.py'
rows = sorted(f[8:-5] for f in os.listdir(F) if f.startswith('VERSION_') and f.endswith('.json')); rows = [r for r in rows if only is None or r in only]; rows or sys.exit('no rows'); sys.argv = ['x']; sys.path.insert(0, F); import crops6 as C6; os.path.realpath(C6.__file__) == f'{F}/crops6.py' or sys.exit('wrong crops6')
half = next(h for h in ('P4A', 'P4B') if C6.CL.SIDE[h] == s); os.makedirs(out, exist_ok=True); t = time.time(); P = DM.Painter(s, json.load(open(f'{F}/VERSION_{rows[0]}.json'))['dials'][s]); print(s, 'build', round(time.time() - t), 's, footprint peak', round(PK[0], 2), 'GB; half', half, flush=True)
def join(parts, f):
    """the parts' arrays one after the other, through maps on disk, saved by the same np.savez"""
    Z = [np.load(p) for p in parts]; D = {}; fs = []
    for k in Z[0].files:
        n = [z[k].shape[0] if k != 'X' and k not in ('K', 'bare', 'other') else len(z['k']) for z in Z]
        if k in ('X', 'K', 'bare', 'other'):
            m = None; at = 0
            for z, q in zip(Z, n):
                if not q: continue
                a = z[k]
                if m is None: t = tempfile.TemporaryFile(dir=out); fs.append(t); m = np.memmap(t, a.dtype, 'w+', shape=(sum(n),) + a.shape[1:])
                m[at:at + q] = a; at += q; del a; m.flush()
            D[k] = m
        else: D[k] = np.concatenate([z[k] for z, q in zip(Z, n) if q])
    np.savez(f, **D)
for r in rows:
    f = f'{out}/T0_{r}_{s}_{k0}_{k1}.npz'; os.path.exists(f) and sys.exit('exists: ' + f); t = time.time()
    with tempfile.TemporaryDirectory(dir=out) as td:
        parts = []
        for a in range(k0, k1, BLOCK): parts.append(f'{td}/{a}.npz'); C6.paint(half, 'LOOP', f'{F}/VERSION_{r}.json', a, min(a + BLOCK, k1), parts[-1], P)
        join(parts, f)
    print(f'{s} {r}: {len(np.load(f)["k"])} crops, {time.time() - t:.0f} s for {2 * (k1 - k0)} pairs, md5 {md(f)}', flush=True)
print(s, 'DONE peak', round(PK[0], 2), 'GB')
