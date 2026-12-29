"""acount.py fit SIDE DRAW [DONOR] | word [DONOR]: the test page. fit -> teach/r/SIDE_DRAW_DONOR.npz: for every arm the AUC of each judge crop, ONE strength of the ridge for all arms (amendment 1)"""
import sys, os, glob, json; H = 'LABS/dress'; os.chdir(H); os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, f'{H}/pin2'); import numpy as np, lin, teach as E; from found import auc
ARMS = ('raw', 'grey', 'grain', 'all', 'shape', 'shape2', 'none'); T9 = 'DISK/Prizes/OWNINK/teach'
def ld(f): z = np.load(f'teach/{f}.npz'); return z['X'].astype(np.float32), np.where(z['Y'] == 255, 255, z['Y']).astype(np.uint8)
def judge(side):
    if side == 'judge': return *ld('judge_eyes'), np.load('teach/judge_eyes_w.npy')
    X, Y, w = np.load(f'{T9}/judge2_feats.npy'), E.blocks(np.load(f'{T9}/judge2_l.npy')).reshape(-1, 144), np.load(f'{H}/../ownink/out/judge2_windows.npy'); a, b = ld('judge_freshA'); return np.concatenate([X, a]), np.concatenate([Y, b]), np.r_[w, 1000 + np.load('teach/judge_freshA_w.npy')]
def fit(side, d, donor='new0841a'):
    J, G, W = judge(side); X0, Y0 = ld(f'{side}_{d}_place38'); o, g = {}, {}
    def arm(n, X=None, Y=None): XX, YY = X0 if X is None else np.concatenate([X0, X]), Y0 if X is None else np.concatenate([Y0, Y]); o[n] = lin.score(lin.fit(XX, YY, 1.), J, G); g[n] = lin.score(lin.fit(XX[..., :34], YY, .3), J[..., :34], G)
    arm('alone'); off = lambda Y: np.where(Y == 1, 9, Y); X, Y = ld(f'{side}_{d}_place600'); arm('real', X, Y); arm('real:bare', X, off(Y))
    for m in ARMS:
        if os.path.exists(f'teach/{side}_{d}_{donor}_{m}.npz'): X, Y = ld(f'{side}_{d}_{donor}_{m}'); arm(m, X, Y); arm(m + ':bare', X, off(Y))
    os.makedirs('teach/r', exist_ok=True); np.savez(f'teach/r/{side}_{d}_{donor}.npz', W=W, **o); os.makedirs('teach/g', exist_ok=True); np.savez(f'teach/g/{side}_{d}_{donor}.npz', W=W, **g); print('FIT', side, d, donor, len(o), 'arms', len(set(W)), 'windows DONE', flush=True)          # no number is shown before the word
def word(donor='new0841a', path='teach/r', ask=None):
    r = np.random.default_rng(1); S = {}; names = None
    for s in ('learn', 'judge'):
        f = sorted(glob.glob(f'{path}/{s}_*_{donor}.npz')); z = [np.load(q) for q in f]
        if z: W = z[0]['W']; u = np.unique(W); S[s] = {k: np.array([[np.nanmean(q[k][W == w]) for w in u] for q in z]) for k in z[0].files if k != 'W'}; print(s, len(z), 'draws', len(u), 'windows; the 38 alone', round(float(np.nanmean(S[s]['alone'])), 4))
    B = {s: [(r.integers(0, len(v['alone']), len(v['alone'])), r.integers(0, v['alone'].shape[1], v['alone'].shape[1])) for _ in range(4000)] for s, v in S.items()}
    def say(t, a, b, m=99):
        D = {s: v[a] - v[b] for s, v in S.items()}; n = {s: d.shape[1] for s, d in D.items()}; tot = sum(n.values()); x = sum(np.nanmean(d) * n[s] for s, d in D.items()) / tot; q = np.sum([[np.nanmean(D[s][i][:, j]) * n[s] for i, j in B[s]] for s in D], 0) / tot; p = np.percentile(q, (2.5, 97.5, .5, 99.5)).round(4); print(f'{t:44s} {x:+.4f}  95 [{p[0]:+.4f}, {p[1]:+.4f}]  99 [{p[2]:+.4f}, {p[3]:+.4f}]  sides', {s: round(float(np.nanmean(d)), 4) for s, d in D.items()}, 'ABOVE 0 AT 99' if p[2] > 0 else 'above 0 at 95' if p[0] > 0 else 'BELOW 0 AT 95' if p[1] < 0 else ''); return x, p
    k = [a for a in ARMS if a in next(iter(S.values()))]; y = say('YARDSTICK other real strokes less 38 alone', 'real', 'alone'); print('  -> COUNT IS', 'NOT BLIND' if y[1][0] > 0 else 'BLIND'); say('  real less its bare', 'real', 'real:bare')
    if 'none' in k: n = say('CONTROL none less 38 alone', 'none', 'alone'); print('  -> CONTROL', 'FAULTY' if n[1][0] > 0 else 'HOLDS')
    for t, a, b in (('(a) all less raw', 'all', 'raw'), ('(b) grey less raw', 'grey', 'raw'), ('(c) grain less raw', 'grain', 'raw'), ('(d) all less shape', 'all', 'shape'), ('(e) shape less its bare', 'shape', 'shape:bare')):
        if a in k and b.split(':')[0] in k: say(t, a, b)
    for a in k: say(f'{a} less 38 alone', a, 'alone'); say(f'   {a} less its bare', a, a + ':bare')
if __name__ == '__main__': a = sys.argv[1:]; dict(fit=lambda: fit(a[1], int(a[2]), *a[3:4]), word=lambda: (word(*a[1:2]), print('\nPRINT ONLY: the 34 greys without the grain numbers, strength .3'), word(*(a[1:2] or ['new0841a']), path='teach/g')))[a[0]]()
