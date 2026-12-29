"""T1's stand-in reader (T1_PLAN.md 3): per-pixel logistic regression on the window-normalised 17-layer profile, raw and
blurred at sigma 2 (34 features + bias), L2 1e-3, classes balanced. Pure numpy / cv2, no data paths: the adapter feeds it.
Because blur is linear, a whole window is read with ONE blur: p = sigmoid(a . x + blur(b . x) + c)."""
import hashlib
import json
import cv2
import numpy as np

SIG = 2.0
L2 = 1e-3
MAX_PX = 200_000


def blur2(img, s=SIG):
    return cv2.GaussianBlur(np.ascontiguousarray(img, np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT)


def norm(X, st):
    """FITFIX's convention: (X - centre) / scale, float32, shape (17, H, W)"""
    return (np.asarray(X, np.float32) - np.float32(st[0])) / np.float32(st[1])


def features(Xn, mask):
    """(n_px, 34) features at mask pixels of one normalised crop (17, H, W)"""
    raw = Xn[:, mask].T
    bl = np.stack([blur2(x) for x in Xn])[:, mask].T
    return np.concatenate([raw, bl], 1).astype(np.float64)


class StandIn:
    def __init__(self, name, taught_by):
        self.name, self.taught_by = name, taught_by
        self.a = self.b = self.c = None
        self.trained_places, self.trained_labels, self.boxes, self.info = [], [], [], {}

    def fit(self, crops, seed):
        """crops: list of (Xn (17,h,w), pos mask, neg mask). Newton (IRLS) on standardised features, class-balanced."""
        F, y = [], []
        for Xn, pos, neg in crops:
            if pos.any():
                F.append(features(Xn, pos)); y.append(np.ones(int(pos.sum())))
            if neg.any():
                F.append(features(Xn, neg)); y.append(np.zeros(int(neg.sum())))
        F, y = np.concatenate(F), np.concatenate(y)
        rng = np.random.default_rng(seed)
        if len(y) > MAX_PX:
            k = rng.choice(len(y), MAX_PX, replace=False)
            F, y = F[k], y[k]
        npos, nneg = y.sum(), (1 - y).sum()
        if npos == 0 or nneg == 0:
            raise ValueError(f'{self.name}: one class is empty (pos {npos}, neg {nneg})')
        wt = np.where(y > 0, len(y) / (2 * npos), len(y) / (2 * nneg))
        mu, sd = F.mean(0), F.std(0) + 1e-9
        Z = np.concatenate([(F - mu) / sd, np.ones((len(y), 1))], 1)
        beta = np.zeros(Z.shape[1])
        pen = np.full(Z.shape[1], L2 * len(y))
        pen[-1] = 0.0
        for it in range(30):
            eta = Z @ beta
            p = 1 / (1 + np.exp(-eta))
            g = Z.T @ (wt * (p - y)) + pen * beta
            Hs = (Z * (wt * p * (1 - p))[:, None]).T @ Z + np.diag(pen)
            step = np.linalg.solve(Hs, g)
            beta -= step
            if np.abs(step).max() < 1e-7:
                break
        coef = beta[:-1] / sd
        self.a, self.b = coef[:17].astype(np.float32), coef[17:].astype(np.float32)
        self.c = np.float32(beta[-1] - (beta[:-1] * mu / sd).sum())
        self.info = {'px': int(len(y)), 'pos': int(npos), 'neg': int(nneg), 'iters': it + 1}
        return self

    def read(self, Xn):
        """probability map of one normalised window / crop (17, H, W)"""
        u = np.tensordot(self.a, Xn, 1)
        v = blur2(np.tensordot(self.b, Xn, 1))
        return (1 / (1 + np.exp(-(u + v + self.c)))).astype(np.float32)

    def md5(self):
        return hashlib.md5(json.dumps([self.a.tolist(), self.b.tolist(), float(self.c)]).encode()).hexdigest()


def scramble(pos, neg, fold_index, j):
    """A12: the crop's labels shuffled in the plane among its labelled pixels (pos | neg), by lab bench's seed
    [5607, fold, j]: class counts and support kept, positives become a random subset of the support (no ink taught)."""
    pos, neg = np.asarray(pos, bool), np.asarray(neg, bool)
    sup = pos | neg
    vals = pos[sup]
    perm = np.random.default_rng([5607, int(fold_index), int(j)]).permutation(vals.size)
    p2 = np.zeros_like(pos)
    p2[sup] = vals[perm]
    return p2, sup & ~p2
