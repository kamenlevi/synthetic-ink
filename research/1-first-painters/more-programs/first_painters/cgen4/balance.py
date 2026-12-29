"""Report-only planning: does a painter paint the MEAN ink of its training fold? And what would folds balanced by scroll give? Spent real letters (REF51) + the sweep's w 1 deltas. No model is run.
1. Painted mean profile (unseen windows and training windows) vs its own fold's mean real ink, vs the other fold's, vs 0139's: correlation and (27)/(28)'s SHAPE distance.
2. Folds balanced by scroll: the split's own units (windows sharing papyrus, TUNERS's units) stay whole, so 0814's 63-window unit can't be divided; windows dropped at new borders are ignored; 400 random draws, each scroll's units split so both folds get about half of its mid + strong letters. Prediction for a fold = its mean real ink. It is compared with 0139's real profile measured in the OTHER fold (what it would paint). Same prediction for the current folds."""
import json, numpy as np, collections
S = 'LABS/first_painters/'; R = np.load(f'{S}/data/cgen51/power/REF51.npz'); Z = np.load('DISK/prizes_renders/the painter lab/cgen5_deltaw/run/PROFILES.npz'); M = {w['win']: w for w in json.load(open(f'{S}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; rg = np.random.default_rng(3)
win = np.array([str(w) for w in R['win']]); r = R['kind'] == 'real'; P = R['prof'].astype(float); fo = np.array([M[w]['fold'] for w in win]); sc = np.array([M[w]['sample'][-4:] for w in win]); FU = json.load(open(f'{S}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json'))['units']; W2U = {w: f'u{i}' for i, v in enumerate(FU) for w in v}; un = np.array([W2U[w] for w in win]); s39 = sc == '0139'
ink = lambda k: P[k & r].mean(0) - P[k & ~r].mean(0); cor = lambda a, b: float(np.corrcoef(a, b)[0, 1]); u = lambda p: p / np.linalg.norm(p); dist = lambda a, b: float(np.linalg.norm(u(a) - u(b)))
for f in (0, 1):
    for part in ('inner', 'train'):
        k = (Z['setting'] == 'w 1') & (Z['fold'] == f) & (Z['part'] == part) & (Z['st'] != 'faint'); d = Z['prof'][k].astype(float).mean(0); g = []
        for _ in range(1000): q = rg.choice(np.unique(R['place'][fo == f]), len(np.unique(R['place'][fo == f]))); c = collections.Counter(q.tolist()); w = np.array([c.get(x, 0) for x in R['place']]) * (fo == f); g.append(cor(d, (w[r, None] * P[r]).sum(0) / w[r].sum() - (w[~r, None] * P[~r]).sum(0) / w[~r].sum()))
        print(f"model {f} {part}: painted vs OWN fold's mean ink corr {cor(d, ink(fo == f)):.2f} [{np.percentile(g, 2.5):.2f}, {np.percentile(g, 97.5):.2f}] | vs the other fold's {cor(d, ink(fo != f)):.2f} | vs 0139's {cor(d, ink(s39)):.2f}")
lim = .628; U = {q: (sc[un == q][0], int((r & (un == q)).sum())) for q in np.unique(un)}; print('units with mid + strong letters', len(U), {c: (sum(v[0] == c for v in U.values()), max(v[1] for v in U.values() if v[0] == c)) for c in np.unique(sc)}, '(units, largest)')
def pred(m):
    """m = rows in fold X -> the mean ink of X against 0139 of the other fold"""
    o = []
    for a, b in ((m, ~m), (~m, m)): t = ink(b & s39); o.append((cor(ink(a), t), dist(ink(a), P[b & s39 & r].mean(0)), cor(ink(a), ink(s39)), dist(ink(a), P[s39 & r].mean(0))))
    return o
now = pred(fo == 0); print('CURRENT folds, predicted painter vs the 0139 it paints: corr / distance | vs all 0139: corr / distance:', [[round(x, 2) for x in q] for q in now]); A, Q = [], []
for _ in range(400):
    side = {}
    for c in np.unique(sc):
        n = [0, 0]
        for q in sorted((q for q in U if U[q][0] == c), key=lambda q: (-U[q][1] + rg.random() * 4)): i = int(n[1] < n[0] or (n[0] == n[1] and rg.random() < .5)); side[q] = i; n[i] += U[q][1]
    Q.append([sum(U[q][1] for q in U if U[q][0] == c and side[q] == i) for c in np.unique(sc) for i in (0, 1)]); A.append(pred(np.array([side[q] for q in un]) == 0))
A = np.array(A); B = A.reshape(-1, 4); print('BALANCED folds, 400 draws, both painters: corr 10/50/90 %', np.percentile(B[:, 0], [10, 50, 90]).round(2).tolist(), '| distance', np.percentile(B[:, 1], [10, 50, 90]).round(2).tolist(), f'| share of painters within {lim}: {np.mean(B[:, 1] <= lim):.2f}, BOTH painters: {np.mean((A[:, :, 1] <= lim).all(1)):.2f}', '| vs all 0139: corr', np.percentile(B[:, 2], [10, 50, 90]).round(2).tolist(), 'distance', np.percentile(B[:, 3], [10, 50, 90]).round(2).tolist(), f'both within {np.mean((A[:, :, 3] <= lim).all(1)):.2f}')
print('mid + strong letters per fold, median of the draws:', dict(zip([f'{c} fold {i}' for c in np.unique(sc).tolist() for i in 'AB'], np.median(Q, 0).astype(int).tolist())))
# 3. Fine-tune target for model 1: fold 1's own 0139 ink against the 0139 of fold 0 that it would paint; places redrawn on both sides. Mixtures: share x of 0139 in its batches, the rest fold 1's other ink
def boot39(x, n=2000):
    o = []; pl = R['place']; a = np.unique(pl[(fo == 1) & s39]); b = np.unique(pl[(fo == 0) & s39]); c = np.unique(pl[(fo == 1) & ~s39])
    G = {q: (P[(pl == q) & r].sum(0), ((pl == q) & r).sum(), P[(pl == q) & ~r].sum(0), ((pl == q) & ~r).sum()) for q in np.unique(pl)}; mn = lambda S_: (sum(G[q][0] for q in S_) / max(sum(G[q][1] for q in S_), 1), sum(G[q][2] for q in S_) / max(sum(G[q][3] for q in S_), 1))
    for i in range(n + 1): A_, B_, C_ = (q if i == 0 else rg.choice(q, len(q)) for q in (a, b, c)); (ra, ba), (rb, bb), (rc, bc) = mn(A_), mn(B_), mn(C_); t = x * (ra - ba) + (1 - x) * (rc - bc); o.append((cor(t, rb - bb), dist(t, rb)))
    o = np.array(o); return f'corr {o[0, 0]:.2f} [{np.percentile(o[1:, 0], 2.5):.2f}, {np.percentile(o[1:, 0], 97.5):.2f}], distance {o[0, 1]:.2f} [{np.percentile(o[1:, 1], 2.5):.2f}, {np.percentile(o[1:, 1], 97.5):.2f}], within the limit in {np.mean(o[1:, 1] <= lim):.2f} of redraws'
for x in (.23, .5, .75, 1.): print(f'model 1 fed {x:.0%} 0139 from its own fold (23 % = now): predicted ink vs the 0139 of fold 0:', boot39(x))
