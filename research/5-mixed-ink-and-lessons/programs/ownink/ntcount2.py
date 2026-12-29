"""ntcount2.py: the count of the test page. Teaching rows less the mean of their crop's LABELLED blocks (the checker 01:19), one strength (3) for all arms, five draws without a common stroke; the judge's windows and the draws drawn again. ROWS=dry: raw greys, a test of the path alone"""
import os, sys, json, numpy as np, ntcount as C; from lin import fit, score; from found import auc; C.N = 'LABS/ownink/nt2'; DR = (1, 2, 3, 4, 5); LAM = 3.; OPEN = {('y139' + w[5], w[6]) for w in json.load(open('LABS/ownink/calc/OPEN_WINDOWS.json'))}          # windows whose labels the calculated ink's makers had open while they chose its settings
if C.RD == 'r' and not os.path.exists(f'{C.N}/GO_EXT.txt'): sys.exit("REFUSED: no line of the judge's in nt2/GO_EXT.txt")
def rows(P):
    X, Y = [], []
    for x, y in P:
        k = y < 2; n = np.maximum(k.sum(1), 1)[:, None]; x = x - (((x * k[..., None]).sum(1) / n)[:, None]); X.append(x[k]); Y.append(y[k])
    return np.concatenate(X), np.concatenate(Y)
J, G, p = C.arm('judge'); K = np.load(f'{C.N}/judge_k.npy'); u = np.unique(K); at = {k: np.flatnonzero(K == k) for k in u}; net = np.array([auc(p[i][G[i] == 1], p[i][G[i] == 0]) if (G[i] == 1).sum() > 2 and (G[i] == 0).sum() > 10 else np.nan for i in range(len(G))]); E = [C.arm(k)[:2] for k in ('dress', 'dress2')]; Q = C.arm('calc')[:2]; off = lambda q: (q[0], np.where(q[1] == 1, 9, q[1])); R = {}; r = np.random.default_rng(1); read = lambda P: score(fit(*rows(P), LAM), J, G)
def mixed(y):
    y = y.copy()
    for i in range(len(y)): k = np.flatnonzero(y[i] < 2); y[i, k] = r.permutation(y[i, k])
    return y
for d in DR:
    b, o, o2, t = (C.arm(f'{k}_{d}')[:2] for k in ('place', 'other', 'other2', 'paint')); e = E[d % 2]; R['zero', d] = np.nanmean([read([(b[0], mixed(b[1]))]) for _ in range(6)], 0)
    for k, P in {'38': [b], 'real': [b, o, o2], 'mix': [b, t, e], 'mix:bare': [b, off(t), off(e)], 'calc': [b, Q], 'calc:bare': [b, off(Q)], 'real150': [b, o]}.items(): R[k, d] = read(P)
    print(d, {k: round(float(np.nanmean(R[k, d])), 4) for k in ('zero', '38', 'real', 'mix', 'mix:bare', 'calc', 'calc:bare', 'real150')}, flush=True)
A = lambda k: np.array([R[k, d] for d in DR]); np.savez(f'{C.N}/count_{C.RD}.npz', K=K, net=net, **{k.replace(':', '_'): A(k) for k in ('zero', '38', 'real', 'mix', 'mix:bare', 'calc', 'calc:bare', 'real150')}); r = np.random.default_rng(1); print('the net alone', round(float(np.nanmean(net)), 4))
def word(k, X, ends=(2.5, 97.5), keep=None): at_ = {z: v for z, v in at.items() if keep is None or z in keep}; u_ = np.array(sorted(at_)); X = X if keep is None else np.where(np.isin(K, u_)[None], X, np.nan); m = [np.nanmean(X[r.integers(0, len(X), len(X))][:, np.concatenate([at_[z] for z in r.choice(u_, len(u_))])]) for _ in range(6000)]; q = np.percentile(m, ends); print(f'WORD {k:44s} {np.nanmean(X):+.4f}  {ends[1] - ends[0]:.0f} [{q[0]:+.4f}, {q[1]:+.4f}]  by draw', np.nanmean(X, 1).round(3).tolist(), flush=True); return q
z = word('zero less .5', A('zero') - .5); y = word('YARDSTICK real less 38', A('real') - A('38')); a = word('mix less 38', A('mix') - A('38')); b = word('mix less its bare', A('mix') - A('mix:bare')); [word(f'{k} less the net alone', A(k) - net[None]) for k in ('38', 'real', 'mix', 'calc')]
s_ = json.load(open(f'{C.N}/sides2.json'))['judge']; NEW = [k for k in u if tuple(s_[k]) not in OPEN]; c1 = word('CALCULATED less 38 (99)', A('calc') - A('38'), (.5, 99.5)); c2 = word('CALCULATED less its bare (99)', A('calc') - A('calc:bare'), (.5, 99.5)); word('calculated less 38 (95, print)', A('calc') - A('38')); word('calculated less its bare (95, print)', A('calc') - A('calc:bare')); word('100 real crops less 38 (print)', A('real150') - A('38')); word('calculated less 100 real (print)', A('calc') - A('real150')); word(f'calculated less 38, {len(NEW)} windows new to recipe', A('calc') - A('38'), keep=NEW); word(f'calculated less bare, {len(NEW)} windows new to recipe', A('calc') - A('calc:bare'), keep=NEW)
print('VERDICT:', 'NO WORD, the zero is off' if z[0] > 0 or z[1] < 0 else 'BLIND, 0139 is closed for this question' if y[0] <= 0 else 'THE MIX TEACHES' if a[0] > 0 and b[0] > 0 else 'NOT SHOWN for the mix, real strokes help'); print('CALCULATED:', 'NO WORD' if z[0] > 0 or z[1] < 0 or y[0] <= 0 else 'TEACHES' if c1[0] > 0 and c2[0] > 0 else 'NOT SHOWN'); print('COUNT2 DONE')
