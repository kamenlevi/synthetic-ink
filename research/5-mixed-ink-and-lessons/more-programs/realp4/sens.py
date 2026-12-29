"""sens.py: does the count of unique papyrus hang on TAU? thin slices, nearest offset to earlier pieces -> share of area counted once at several limits"""
import sys, runpy, json, numpy as np; sys.argv = ['uniq.py']; src = open('code/uniq.py').read().split("if __name__ == '__main__':")[0]; exec(src)
J = json.load(open('out/ORDER.json')); S, GROUP = J['order'], J['group']; ROWZ = {}
for s in S: z = np.array(np.load(f'out/meshn/{s}.npy', mmap_mode='r')[2]) * V; f = np.isfinite(z) & (z > 0); ok = f.any(1); ROWZ[s] = np.where(ok, np.where(f, z, np.inf).min(1), np.inf), np.where(ok, np.where(f, z, -np.inf).max(1), -np.inf)
for k in (7.5, 14.5):
    for T in (.03, .045, .06, .075, .09):
        TAU = T; lo = k; Z = slab_thin(k, k + .06, S, {}); G = np.array(GROUP)[Z[:, 0].astype(int)]; u = Z[:, 4] == 0; print(f'slice {k}: limit {T * 1000:.0f} um: counted once', [round(float(Z[u & (G == g), 3].sum() / max(Z[G == g, 3].sum(), 1e-9)), 3) for g in range(4)], 'all', round(float(Z[u, 3].sum() / Z[:, 3].sum()), 3), flush=True)
