"""lab inkphys loop/fitcnn.py: the CNN's scores for a task file (folds, loading and the other-ink exchange as in fit.py). With --weights W.pt the trained weights are kept; 'rescore' scores the same held-out letters with those weights on another device (no training).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *; import time, fit as FT, cnn3, torch
def data(t):
    a, b = np.array(t['ia']), np.array(t['ib']); g = lambda k: np.concatenate([FT.load(t['A'], k)[a], FT.load(t['B'], k)[b]]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]; fo = FT.folds(np.r_[FT.load(t['A'], 'place')[a], FT.load(t['B'], 'place')[b]], t['seed'])
    S = g('S_' + t['frame']).copy(); K = g('K').astype(bool); O = g('other').astype(bool); r = np.random.default_rng([31, t['seed']]); ia, ib = np.flatnonzero(y == 0), np.flatnonzero(y == 1); sw = np.where(y == 0, r.choice(ib, len(y)), r.choice(ia, len(y))); S *= ~((O | O[sw]) & ~K)[:, None]; return S, K, y, fo, np.r_[FT.donors(t['A'], a), FT.donors(t['B'], b)]
def main(cmd, tasks, out, dev='mps', only='', weights=''):
    T = [t for t in json.load(open(tasks))['tasks'] if 'cnn' in t['fam'] and (not only or t['id'] in only.split(','))]; R, W = {}, (torch.load(weights, weights_only=True) if cmd == 'rescore' else {}); t0 = time.time()
    for t in T:
        if cmd == 'rescore' and t['id'] not in W: continue
        S, K, y, fo, don = data(t)
        if cmd == 'fit': kp = [] if weights else None; R[t['id']] = cnn3.fit(S, K, y, fo, t['seed'], dev, keep=kp, don=don); W[t['id']] = kp
        else:
            A = cnn3.stack(S, K).to(dev); p = np.zeros(len(y))
            for k, sd in zip(np.unique(fo), W[t['id']]): m = cnn3.Net(); m.load_state_dict(sd); te = np.flatnonzero(fo == k); p[te] = cnn3.score(m.to(dev), A, te, dev)
            R[t['id']] = p
        print(t['id'], len(y), 'letters', f'{time.time() - t0:.0f} s', flush=True)
    if cmd == 'fit' and weights: torch.save(W, weights); print('weights', weights, md5f(weights))
    np.savez(out, tasks_md5=md5f(tasks), code=md5f(os.path.abspath(__file__)), cnn3=md5f(cnn3.__file__), dev=dev, pre=md5f(cnn3.PRE) if cnn3.PRE != 'none' else 'none', **R); print('saved', out, md5f(out), len(R), 'tasks', flush=True)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; kw = {a[i][2:]: a[i + 1] for i in range(3, len(a), 2)}; os.path.exists(a[2]) and stop('exists'); main(a[0], a[1], a[2], **kw)
