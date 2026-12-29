"""mem_one.py DEVICE THREADS: time and peak memory of scoring ONE window (made-up numbers, no letter): the stem once, then the body, over the full test's four 576 px tiles; and how far the GPU's map is from the CPU's."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ft2, time, resource, numpy as np, subprocess
Q = ft2.Q; R2, px, a2, torch = Q.frozen(); D, T = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(T); n = Q.reader(511, px, a2, torch).to(D); x = np.random.default_rng(0).normal(0, 1, (17, 1024, 1024)).astype(np.float32); c = ((0, 0, 512), (448, 512, 1024)); M = np.empty((1024, 1024), np.float32)
foot = lambda: next((l.split(':')[1].strip() for l in subprocess.run(['footprint', str(os.getpid())], capture_output=True, text=True).stdout.splitlines() if 'phys_footprint_peak' in l), '?')
def one():
    a = b = 0.
    with torch.no_grad():
        for y0, ya, yb in c:
            for x0, xa, xb in c:
                t = time.time(); q = torch.from_numpy(np.ascontiguousarray(x[:, y0:y0 + 576, x0:x0 + 576])[None]).to(D); h = n.stem(q[:, None]); D == 'mps' and torch.mps.synchronize(); a += time.time() - t; t = time.time(); M[ya:yb, xa:xb] = torch.sigmoid(n.body(h))[0].float().cpu().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]; b += time.time() - t
    return a, b
one(); a, b = one(); print(D, 'threads', T, f'stem {a:.1f} s, one body {b:.2f} s a window; peak footprint {foot()}, max rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB', f'GPU {torch.mps.driver_allocated_memory() / 1e9:.1f} GB' if D == 'mps' else '', flush=True); np.save(f'test/map_{D}.npy', M)
