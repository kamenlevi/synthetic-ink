"""lab inkphys loop/fit.py: every classifier of the loop is a TASK = (letters A = real, letters B = painted or a real stand-in, frame, seed) -> out-of-fold scores. Folds are whole PLACES, so a scored letter's place is never in its training set; painted letters with a scored letter's donor outline are left out of the training too.
This file: gbm = gradient boosting on the features (optionally a subset). The CNN is fitcnn.py, with the same folds.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import time
def folds(place, seed, n=5):
    u, c = np.unique(place, return_counts=True); r = np.random.default_rng([9091, seed]); o = r.permutation(len(u)); o = o[np.argsort(-c[o], kind='stable')]; s = np.zeros(n); f = np.zeros(len(u), int)
    for j in o: b = int(np.argmin(s)); f[j] = b; s[b] += c[j]
    return f[np.searchsorted(u, place)]
def gbm(F, y, fo, seed, don):
    from sklearn.ensemble import HistGradientBoostingClassifier as H; p = np.zeros(len(y)); w = np.where(y == 1, .5 / (y == 1).mean(), .5 / (y == 0).mean())
    for k in np.unique(fo): tr, te = apart(fo, k, don), fo == k; p[te] = H(max_iter=200, learning_rate=.05, max_leaf_nodes=15, random_state=seed).fit(F[tr], y[tr], sample_weight=w[tr]).decision_function(F[te])
    return p
Z = {}
def load(f, k):
    if (f, k) not in Z: Z[f, k] = np.load(f)[k]
    return Z[f, k]
def main(fam, tasks, out, part='0/1'):
    fam == 'gbm' or stop('gbm only; the CNN is fitcnn.py')
    J = json.load(open(tasks)); i, n = map(int, part.split('/')); R = {}; t0 = time.time()
    for q, t in enumerate(J['tasks']):
        if fam not in t['fam'] or q % n != i: continue
        a, b = np.array(t['ia']), np.array(t['ib']); g = lambda k: np.concatenate([load(t['A'], k)[a], load(t['B'], k)[b]]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]; pl = np.r_[load(t['A'], 'place')[a], load(t['B'], 'place')[b]]; fo = folds(pl, t['seed'])
        nm = load(t['A'], 'names').tolist(); z = np.load(t['X']); (str(z['A']), str(z['B'])) == (t['A'], t['B']) and z['ia'].tolist() == t['ia'] and z['ib'].tolist() == t['ib'] or stop('balanced file of another comparison'); F = np.concatenate([z['Fa_' + t['frame']], z['Fb_' + t['frame']]]); kp = np.r_[z['keep_a'], z['keep_b']];          # features computed anew with both classes' masks (bal.py)
        F = F[:, [nm.index(x) for x in t['feats']]] if t.get('feats') else F; s = np.full(len(y), np.nan); s[kp] = gbm(F[kp], y[kp], fo[kp], t['seed'], np.r_[donors(t['A'], a), donors(t['B'], b)][kp]); R[t['id']] = s
        print(t['id'], f'{time.time() - t0:.0f} s', flush=True)
    np.savez(out, tasks_md5=md5f(tasks), code=md5f(os.path.abspath(__file__)), **R); print('saved', out, md5f(out), len(R), 'tasks', flush=True)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; kw = {a[i][2:]: a[i + 1] for i in range(3, len(a), 2)}; os.path.exists(a[2]) and stop('exists'); main(a[0], a[1], a[2], **kw)
