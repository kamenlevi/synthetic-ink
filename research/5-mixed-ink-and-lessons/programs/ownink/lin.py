"""lin.py (lab ownink): the few-strokes question with a linear rule instead of a small net (teach.py's net learned next to nothing from 300 crops: .554 and .544).
  lin.py NAME[,NAME] [NAME ..]     crops cut by teach.py cut; each argument is one arm, judged on T9 OWNINK/teach/judge.npy -> out/lin_ARM.json
Blocks of 8 px: per layer the mean grey, the grey of the wider place (blur 8 px), the log strength of waves 1.5 to 3 px and 3 to 6 px = 68 numbers, less the crop's own median per number, so that a window's brightness can't help. Ridge towards ink 1 / bare 0, its strength chosen by halves of the TAUGHT crops. WORD: mean over the judge's crops of the AUC ink blocks against bare blocks of the same crop; error by the judge's STROKES' windows isn't known here, by crops only."""
import sys, json, time, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2; import own as O; from teach import D, blocks; from found import auc
def feats(V):
    R = np.zeros((len(V), 144, 68), np.float32)
    for i in range(len(V)):
        f = np.moveaxis(np.array(V[i], np.float32), 0, -1); q = lambda a: O.inner(np.moveaxis(a, -1, 0)).reshape(17, 12, 8, 12, 8).mean((2, 4)); b = [cv2.GaussianBlur(f, (0, 0), s) for s in (1.5, 3., 6., 8.)]; x = np.concatenate([q(f), q(b[3]), np.log(q((b[0] - b[1]) ** 2) + .5), np.log(q((b[1] - b[2]) ** 2) + .5)]).reshape(68, 144); R[i] = (x - np.median(x, 1, keepdims=True)).T
    return R
def shut(L, px=40):          # NAME:far = as 0211's packs are labelled: nothing within 40 px of ink is called bare
    for l in L:
        if (l == 1).any(): d = O.edt(l != 1); l[(d <= px) & ((l == 0) | (l == 2))] = 255
    return L
def cached(k):          # NAME:bare = the control: the same crops, their ink px unlabelled, so only their bare papyrus teaches; NAME:ink = the crops with ink alone, without the bare ones
    f = f'{D}/{k}_feats.npy'
    if not os.path.exists(f) or os.path.exists(f'{D}/{k}.npy') and os.path.getmtime(f) < os.path.getmtime(f'{D}/{k}.npy'): np.save(f, feats(np.load(f'{D}/{k}.npy', mmap_mode='r')))
    return np.load(f)
def fit(X, Y, lam):
    a, b = X[Y == 1], X[Y == 0]; s = np.concatenate([a, b]).std(0) + 1e-6; C = .5 * np.cov((a / s).T) + .5 * np.cov((b / s).T); return np.linalg.solve(C + lam * np.eye(len(s)), (a.mean(0) - b.mean(0)) / s) / s
def score(w, X, Y): p = X @ w; return np.array([auc(p[i][Y[i] == 1], p[i][Y[i] == 0]) if (Y[i] == 1).sum() > 2 and (Y[i] == 0).sum() > 10 else np.nan for i in range(len(Y))])
if __name__ == '__main__':
    jn, pre = 'judge', 'lin'
    if sys.argv[1] == 'JUDGE2': jn, pre = 'judge2', os.environ.get('PRE', 'lin2'); sys.argv.pop(1)          # the fresh judge, see judge2.py
    J, G = cached(jn), blocks(np.load(f'{D}/{jn}_l.npy')).reshape(-1, 144)
    for arm in sys.argv[1:]:
        t = time.process_time(); n = arm.split(','); own = ':own' in arm; far = ':far' in arm; n = [k.replace(':own', '').replace(':far', '') for k in n];          # NAME:own = the new ground counts as unknown: bare is the stroke's own papyrus and the twin's
        u = [(k.split(':')[0], np.s_[::2] if k.endswith(':ink') else np.s_[:]) for k in n]; X = np.concatenate([cached(k)[z] for k, z in u]); Y = np.concatenate([(lambda y, off: np.where(y == 1, 9, y) if off else y)(blocks(shut(np.load(f'{D}/{k}_l.npy')) if far else np.load(f'{D}/{k}_l.npy'), own).reshape(-1, 144)[z], n_.endswith(':bare')) for (k, z), n_ in zip(u, n)]); h = np.arange(len(X)) % len(X) < len(X) // 2; pick = []
        for l in (.03, .1, .3, 1., 3.):
            w1, w2 = fit(X[h], Y[h], l), fit(X[~h], Y[~h], l); pick.append((auc((X[~h] @ w1)[Y[~h] == 1], (X[~h] @ w1)[Y[~h] == 0]) + auc((X[h] @ w2)[Y[h] == 1], (X[h] @ w2)[Y[h] == 0]), l))
        s, l = max(pick); l = float(os.environ.get('LAMFIX', l)); w = fit(X, Y, l); a = score(w, J, G); np.save(f'{O.H}/out/{pre}_{arm.replace(",", "+").replace(":", "-")}_a.npy', a); a = a[np.isfinite(a)]; R = dict(arm=arm, auc=round(float(a.mean()), 4), error=round(float(a.std() / len(a) ** .5), 4), own=round(s / 2, 3), lam=l, crops=len(a), blocks=[int((Y == k).sum()) for k in (1, 0)], core_seconds=round(time.process_time() - t)); json.dump(R, open(f'{O.H}/out/{pre}_{arm.replace(",", "+").replace(":", "-")}.json', 'w')); print('LIN', R, flush=True)
