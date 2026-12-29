"""ntcount.py: the count of nt.py (rule in BOARD, filed before any number). Rows less their own crop's median; one linear rule per arm (lin.py's fit, both classes' spread), strength by halves of the TAUGHT crops; judged by the AUC of ink against bare blocks in the same crop. Errors: the judge's windows and the draws drawn again."""
import os, sys, glob, json, numpy as np; H = 'LABS/ownink'; N = f'{H}/nt'; sys.path.insert(0, H); from teach import blocks; from lin import fit, score; from found import auc; RD = os.environ.get('ROWS', 'r')          # ROWS=dry: raw greys
def there(a): return len(glob.glob(f'{N}/{RD}/{a}_[0-9][0-9][0-9][0-9].npz')) * 10 >= len(np.load(f'{N}/{a}.npy', mmap_mode='r'))
def arm(a, own=False):
    f = sorted(glob.glob(f'{N}/{RD}/{a}_[0-9][0-9][0-9][0-9].npz')); z = [np.load(q) for q in f]; X = np.concatenate([q['f'] for q in z]).astype(np.float32); p = np.concatenate([q['p'] for q in z]); Y = blocks(np.load(f'{N}/{a}_l.npy'), own).reshape(-1, 144); assert len(X) == len(Y), (a, len(X), len(Y)); return X - np.median(X, 1, keepdims=True), Y, p
LAM = (.1, .3, 1., 3., 10., 30., 100., 300., 1000.)
def every(P, J, G):          # lab breakink 23:5x: the same rule at every strength, so that strength can't be a hidden second change
    X, Y = (np.concatenate(q) for q in zip(*P)); X, Y = X[Y < 2], Y[Y < 2]; return np.array([score(fit(X, Y, l), J, G) for l in LAM])
def aid(P, J, G, p):          # BREAKINK 00:0x: the rule's score laid one to one beside the net's own answer (log-odds), each scaled inside its crop
    X, Y = (np.concatenate(q) for q in zip(*P)); X, Y = X[Y < 2], Y[Y < 2]; z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6); q = np.clip(p, 1e-6, 1 - 1e-6); n = z(np.log(q / (1 - q))); return np.array([score(np.ones(1), (n + z(J @ fit(X, Y, l)))[..., None], G) for l in LAM])
def rule(P):
    X, Y = (np.concatenate(q) for q in zip(*P)); h = np.concatenate([np.arange(len(p[0])) % 2 == 0 for p in P]); g = []; use = [(X[k][Y[k] < 2], Y[k][Y[k] < 2]) for k in (h, ~h)]
    for l in LAM:
        s = 0
        for a, b in ((0, 1), (1, 0)): w = fit(*use[a], l); q = use[b][0] @ w; s += auc(q[use[b][1] == 1], q[use[b][1] == 0])
        g.append((s / 2, l))
    s, l = max(g); return fit(X[Y < 2], Y[Y < 2], l), l, s
def main():
    J, G, p = arm('judge'); K = np.load(f'{N}/judge_k.npy'); u = np.unique(K); at = {k: np.flatnonzero(K == k) for k in u}; net = np.array([auc(p[i][G[i] == 1], p[i][G[i] == 0]) if (G[i] == 1).sum() > 2 and (G[i] == 0).sum() > 10 else np.nan for i in range(len(G))]); print('judge', len(G), 'crops', len(u), 'windows; the net\'s own answer', round(float(np.nanmean(net)), 4), flush=True); E = [arm(k)[:2] for k in ('dress', 'dress2')]; R, V, U = {}, {}, {}; off = lambda q: (q[0], np.where(q[1] == 1, 9, q[1])); r = np.random.default_rng(1); DR = [d for d in (1, 2, 3) if all(there(f'{k}_{d}') for k in ('place_x_38', 'other', 'other2', 'paint_x_38'))]; print('whole draws', DR, flush=True)
    for d in DR:
        b, o, o2, t = (arm(f'{k}_{d}')[:2] for k in ('place_x_38', 'other', 'other2', 'paint_x_38')); e = E[d % 2]
        for k, P in {'38': [b], 'shuffled': [(b[0], np.stack([y[r.permutation(144)] for y in b[1]]))], 'other': [b, o, o2], 'other:bare': [b, off(o), off(o2)], 'other150': [b, o], 'both': [b, t, e], 'both:bare': [b, off(t), off(e)], 'dressed': [b, e], 'dressed:bare': [b, off(e)], 'painted': [b, t], 'painted:bare': [b, off(t)]}.items(): w, l, s = rule(P); V[k, d] = every(P, J, G); U[k, d] = aid(P, J, G, p); R[k, d] = V[k, d][LAM.index(l)]; print(d, f'{k:13s} {np.nanmean(R[k, d]):.4f}  strength {l:g}; at all', np.nanmean(V[k, d], 1).round(3).tolist(), flush=True)
    A = lambda k: np.array([R[k, d] for d in DR]); np.savez(f'{N}/count_{RD}.npz', K=K, net=net, draws=DR, **{k.replace(':', '_'): A(k) for k in {q for q, _ in R}}); r = np.random.default_rng(1)
    def word(k, X): m = [np.nanmean(X[r.integers(0, len(X), len(X))][:, np.concatenate([at[z] for z in r.choice(u, len(u))])]) for _ in range(6000)]; q = np.percentile(m, (2.5, 97.5, .5, 99.5)); print(f'WORD {k:34s} {np.nanmean(X):+.4f}  95 [{q[0]:+.4f}, {q[1]:+.4f}]  99 [{q[2]:+.4f}, {q[3]:+.4f}]  by draw', np.nanmean(X, 1).round(3).tolist(), flush=True)
    def words():
        word('shuffled less .5', A('shuffled') - .5); word('YARDSTICK other less 38', A('other') - A('38')); word('other less its bare', A('other') - A('other:bare')); word('FIRST: dressed+painted less 38', A('both') - A('38')); word('FIRST: dressed+painted less its bare', A('both') - A('both:bare')); word('dressed+painted less other', A('both') - A('other')); word('other150 less 38', A('other150') - A('38'))
        for k in ('painted', 'dressed'): word(k + ' less 38 (99)', A(k) - A('38')); word(k + ' less its bare (99)', A(k) - A(k + ':bare'))
    one = int(np.argmax(np.mean([np.nanmean(V['38', d], 1) for d in DR], 0))); print(f'\nTHE WORD: ONE STRENGTH FOR ALL ARMS, {LAM[one]:g}, the one at which the 38 ALONE read best on the judge'); own = dict(R); R.update({q: V[q][one] for q in V}); words()
    for k, t in (('38', 'the 38'), ('both', 'the mix'), ('other', 'the real ones')): word(f'NET ITS OWN ANSWER less {t}', net[None] - A(k))
    B = lambda k: np.array([U[k, d][one] for d in DR]); print('NET AND RULE TOGETHER, one to one (print only):', {k: round(float(np.nanmean(B(k))), 4) for k in ('38', 'other', 'both', 'painted', 'dressed')}); word('net+38 less the net alone', B('38') - net[None])
    for a, b in (('other', '38'), ('both', '38'), ('both', 'both:bare'), ('both', 'other')): word(f'net+{a} less net+{b}', B(a) - B(b))
    J_ = json.load(open(f'{N}/sides2.json'))['judge']; at = {k: v for k, v in at.items() if tuple(J_[k]) not in {('y139a', 104), ('y139a', 98)}}; u = np.array(sorted(at)); ok = np.isin(K, u); print('ONCE MORE without y139a 104 and 98, whose faces touch learned segments (the checker 23:42):', len(u), 'windows'); cut = lambda X: np.where(ok[None], X, np.nan)
    word('YARDSTICK other less 38', cut(A('other') - A('38'))); word('FIRST: dressed+painted less 38', cut(A('both') - A('38'))); word('FIRST: dressed+painted less its bare', cut(A('both') - A('both:bare')))
    print('\nBESIDE IT: every arm at the strength its own teaching crops chose; HOLDS needs both'); R.update(own); at = {k: np.flatnonzero(K == k) for k in np.unique(K)}; u = np.unique(K); words()
    print('COUNT DONE')
if __name__ == '__main__': main()
