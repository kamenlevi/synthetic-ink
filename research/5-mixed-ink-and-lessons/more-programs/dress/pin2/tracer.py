"""tracer.py (lab ownink): FOUND OUT by measured features and a linear rule (the small net of found.py missed a planted blur twice). Same crops and pairs as found.py.
  found.py trace KIND WAYSEED [WAYSEED ..]      KIND twin (against the same place untouched), ink (against real strokes in place), none (two halves of the ground)
Blocks of 8 px of the inner 96: by six groups of layers the mean grey; the log strength at four wave lengths, along and across; how alike neighbouring layers are; the step to the next block. A crop = middle, spread, highest and lowest over its blocks. A ridge rule learned on 'learn', its strength chosen there by halves, judged on 'judge'. Beside it every family of features alone, and the ten strongest single ones: the list of faults."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2; import own as O; from found import D, auc
GROUPS = [slice(0, 3), slice(3, 6), slice(6, 8), slice(8, 11), slice(11, 14), slice(14, 17)]; NAMES = ('l0-2', 'l3-5', 'l6-7', 'l8-10', 'l11-13', 'l14-16')
def maps(v):
    """crop (17, 128, 128) -> {family: (k, 12, 12)}"""
    f = np.moveaxis(v.astype(np.float32), 0, -1); q = lambda a: O.inner(np.moveaxis(a, -1, 0)).reshape(17, 12, 8, 12, 8).mean((2, 4)); g = lambda a: np.stack([a[s].mean(0) for s in GROUPS]); b = [f] + [cv2.GaussianBlur(f, (0, 0), s) for s in (.7, 1.5, 3., 6.)]; o = {'grey': g(q(f))}; e = []
    for i in range(4): h = b[i] - b[i + 1]; w = q(h * h); e.append(w); o[('under 2 px', '2 to 4 px', '4 to 8 px', '8 to 16 px')[i]] = np.log(g(w) + .5)
    dx, dy = q(np.abs(cv2.Sobel(f, -1, 1, 0, ksize=3))), q(np.abs(cv2.Sobel(f, -1, 0, 1, ksize=3))); o['fibre'] = np.log((g(dx) + 1) / (g(dy) + 1)); h = b[0] - b[3]; n = q(np.roll(h, -1, 2) * h)[:16]; s = q(h * h); like = n / np.sqrt(s[:16] * s[1:] + 1); o['layers'] = np.stack([like[z].mean(0) for z in (slice(0, 3), slice(3, 6), slice(6, 8), slice(8, 11), slice(11, 14), slice(14, 16))])
    m = np.abs(cv2.Sobel(cv2.GaussianBlur(f, (0, 0), 1.), -1, 1, 0, ksize=1)), np.abs(cv2.Sobel(cv2.GaussianBlur(f, (0, 0), 1.), -1, 0, 1, ksize=1)); I = lambda a: O.inner(np.moveaxis(a, -1, 0)); lx, ly = I(m[0]).sum(0), I(m[1]).sum(0); k = np.ones((8, 1), np.float32) / 8; o['lines'] = np.log(np.stack([cv2.filter2D(lx, -1, k).reshape(12, 8, 12, 8).max((1, 3)), cv2.filter2D(ly, -1, k.T).reshape(12, 8, 12, 8).max((1, 3))]) + 1); return o
def table(V):
    R = []; fam = names = None
    for v in V:
        o = maps(v); a = [np.concatenate([x.mean((1, 2)), x.std((1, 2)), x.max((1, 2)), x.min((1, 2))]) for x in o.values()]; R.append(np.concatenate(a))
        if fam is None: fam = np.concatenate([[k] * len(b) for k, b in zip(o, a)]); names = [f'{k} {(NAMES if len(x) == 6 else ("along", "across"))[i]} {w}' for k, x in o.items() for w in ('mean', 'spread', 'highest', 'lowest') for i in range(len(x))]
    return np.array(R), fam, names
def fit(X, y, lam): m, s = X.mean(0), X.std(0) + 1e-6; Z = (X - m) / s; return m, s, np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
use = lambda w, X: ((X - w[0]) / w[1]) @ w[2]
def rule(A, B, a, b):
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]; h, g = len(A) // 2, len(B) // 2; best = max((.01, .03, .1, .3, 1., 3.), key=lambda l: np.mean([auc(use(w, A[u]), use(w, B[v])) for w, u, v in ((fit(np.r_[A[:h], B[:g]], np.r_[np.ones(h), np.zeros(g)], l), slice(h, None), slice(g, None)), (fit(np.r_[A[h:], B[g:]], np.r_[np.ones(len(A) - h), np.zeros(len(B) - g)], l), slice(0, h), slice(0, g)))])); w = fit(np.r_[A, B], y, best); return use(w, a), use(w, b)
def main(kind, names):
    t = time.process_time(); one, two = dict(twin=('twin', 'ground'), ink=('ink', 'real'), none=('ground', 'ground'), moved=('ink', 'ink'), like=('ink', 'ink'), place=('home', 'real'))[kind]; T = {}          # place: the bank's strokes in their own place against the REAL windows' strokes, what 'ink' says when nothing was made. moved: door 2 of the test rules, made strokes against whole real strokes moved (way 'band') from the same bank
    for s in ('learn', 'judge'):
        V, W = ([np.load(f'{D}/{s}_{k}_{n}.npy') for n in m_] for k, m_ in ((one, names), (two, [('band' if kind == 'moved' else 'like') + n[n.index('_'):] for n in names] if kind in ('moved', 'like') else names))); V, W = np.concatenate(V), np.concatenate(W)
        if kind == 'none': h = len(V) // 2; V, W = V[:h], W[h:2 * h]
        T[s] = table(V)[0], *table(W)
    (A, B, fam, nm), (a, b, *_) = T['learn'], T['judge']; p, q = rule(A, B, a, b); m = len(a); r = np.random.default_rng(1); f_ = [f'{D}/judge_stroke_{n}.npy' for n in names]; g = np.concatenate([np.load(x) + 10 ** 6 * j for j, x in enumerate(f_)]) if all(map(os.path.exists, f_)) and len(p) == len(q) else np.arange(m); u = np.unique(g); w = {x: np.nonzero(g == x)[0] for x in u}          # drawn again by STROKE where the strokes are known, else by crop
    k = [auc(p[i], q[i]) for i in (np.concatenate([w[x] for x in r.choice(u, len(u))]) for _ in range(500))]; F = {f: round(auc(*rule(A[:, fam == f], B[:, fam == f], a[:, fam == f], b[:, fam == f])), 3) for f in dict.fromkeys(fam)}; one_ = sorted(((abs(auc(a[:, j], b[:, j]) - .5), nm[j], round(auc(a[:, j], b[:, j]), 2)) for j in range(len(nm)) if (auc(A[:, j], B[:, j]) - .5) * (auc(a[:, j], b[:, j]) - .5) > 0), reverse=True)[:6]
    R = dict(kind=kind, names=names, found=round(auc(p, q), 3), lo=round(float(np.percentile(k, 2.5)), 3), hi=round(float(np.percentile(k, 97.5)), 3), families={str(k): v for k, v in F.items()}, strongest=[f'{n} {v}' for _, n, v in one_], drawn_by=len(u), pairs=[len(A), m], core_seconds=round(time.process_time() - t)); json.dump(R, open(f'{O.H}/out/trace_{kind}_{"+".join(names)}.json', 'w')); print('TRACE', R)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:])
