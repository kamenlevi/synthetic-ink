"""lab learned3 judge2.py: judge.py made fast (same folds, seeds, penalties, AUC and intervals). Measures are scaled once by the three bare arms (no letter or paint label used) and, above 200 of them, reduced to 200 main components found on the bare arms plus the pooled two arms; then plain ridge.
Adds PART: which layers tell real from paint, and whether 'real against near bare' is the same direction as 'near against far bare' (= the spot, not the ink).
"""
import sys, glob, time, numpy as np; av = sys.argv[1:]; sys.argv = ['x', av[0]]; sys.path.insert(0, 'LABS/learned3/code'); from judge import auc, boot, feats, LAM
PAIR = ((1, 0, 'real against its near bare spot'), (4, 0, 'REAL AGAINST PAINT'), (1, 4, 'paint against its own bare spot'), (2, 0, 'real against far bare'), (2, 4, 'paint against far bare'), (1, 2, 'control: near bare against far bare'), (2, 3, 'control: far bare against far bare'))
def prep(f, k=200):
    """f (n, arms, p) -> scaled, reduced"""
    b = f[:, 1:4].reshape(-1, f.shape[-1]); m, s = np.median(b, 0), b.std(0) + 1e-6; Z = np.clip((f - m) / s, -4, 4).astype(np.float64); n, a, p = Z.shape
    if p <= k: return Z
    q = Z.reshape(-1, p); q = q - q.mean(0); e, U = np.linalg.eigh(q.T @ q / len(q)); return (Z.reshape(-1, p) @ U[:, -k:]).reshape(n, a, k)
def solve(X, y, lams):
    m = X.mean(0); C = (X - m).T @ (X - m) / len(X); c = (X - m).T @ (y - y.mean()) / len(X); t = np.trace(C) / len(C); return [np.linalg.solve(C + l * .1 * t * np.eye(len(C)), c) for l in lams]
def judge(F0, F1, place, reps=5, extra=None):
    n = len(place); X = np.concatenate([F0, F1]); y = np.r_[np.zeros(n), np.ones(n)]; pl = np.r_[place, place]; u = np.unique(place); out = np.zeros(2 * n); E = None if extra is None else np.zeros((len(extra), n))
    for r in range(reps):
        g = np.random.default_rng([911000, r]); fold = dict(zip(u, g.permutation(len(u)) % 10)); f = np.array([fold[p] for p in pl])
        for k in range(10):
            tr = f != k; inn = f == (k + 1) % 10; t2 = tr & ~inn; W = solve(X[t2], y[t2], LAM); b = int(np.argmax([auc(X[inn] @ w, y[inn]) for w in W])); w = solve(X[tr], y[tr], [LAM[b]])[0]; s = (X[tr] @ w).std() * reps; out[~tr] += X[~tr] @ w / s
            if extra is not None:
                for j, e in enumerate(extra): E[j, f[:n] == k] += e[f[:n] == k] @ w / s
    return out.reshape(2, n).T, E
def load(px, s): p = [np.load(f) for f in sorted(glob.glob(f'{px}_{s}_*.npz'))]; return {k: np.concatenate([q[k] for q in p]) for k in p[0].files}
def main():
    t0 = time.time()
    for s in (av[2] if len(av) > 2 else 'AB'):
        Z = load(av[0], s); F = feats(Z); pl = Z['place']
        if len(av) > 1 and av[1] != '-': q = np.load(f'{av[1]}_{s}.npz'); assert (q['idx'] == Z['idx']).all(); F['conv'] = q['F']
        print(f'side {s}: {len(pl)} letters, {len(set(pl))} places. AUC .5 = cannot tell apart')
        for nm, f in F.items():
            X = prep(f)
            for a, b, t in PAIR: print(f'  {nm:8s} {f.shape[-1]:5d} measures | {t:38s} | %.3f [%.3f, %.3f]' % boot(judge(X[:, a], X[:, b], pl)[0], pl), flush=True)
            _, E = judge(X[:, 1], X[:, 2], pl, extra=[X[:, 0], X[:, 1], X[:, 2]])
            print(f'  {nm:8s} the near-against-far rule, put on real against near bare (.5 = the spot difference does not carry on under the letter): %.3f [%.3f, %.3f]' % boot(np.stack([E[1], E[0]], 1), pl)); print(f'  {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__': main()
