"""lab realism2 reusable CRITIC: a small paired (two-alternative) CNN two-sample test on crops. numpy + cv2 + torch only; no paths, no CT access.
Used by realism2.py (PF0_REALISM2) for the realism meter, and meant for the painter lab's learned ink generator as its critic (the lead 13:3x).

Data model (one LINE = one paired comparison per letter):
  XA, XB  (n, L, H, W) float16/float32: the depth-layer channels of site A (e.g. real ink) and site B (e.g. generated / painted), already normalised (crop_channels)
  M       (n, H, W) bool: one extra mask channel shown to the net (realism2: the outline K), the same for A and B
  S       (n, H, W) bool: the support. Input is zeroed outside S, S is shown as a channel, and the site score is the mean of the output map over S
  place   (n,) str: the grouping for folds (no place in both train and test)
The net f (shared weights) scores each crop; trained with softplus(-(f(A) - f(B))); a held-out letter is correct when f(A) > f(B) (1/2 at a tie). 50 % = cannot tell.

API:
  RECIPE                                   the fixed recipe (a dict); pass a modified copy to change it
  crop_channels(src, oy, ox, cy, cx, zs, cz, crop, scale)   -> (L, crop, crop) float32 normalised channels + (crop, crop) in-source mask
  folds_by_place(place, k)                 -> fold index per letter (greedy by letter count, ties by place name; deterministic)
  crossval(XA, XB, M, S, place, R, seeds)  -> dict(correct (n, seeds), margin (n, seeds), fold, states {(fold, seed): state}, epochs)
  perm_null(XA, XB, M, S, place, R, perms, seed0) -> accuracies of the within-place permutation null (A / B swapped for a random half of each place)
  train_final(XA, XB, M, S, place, R, seeds) -> [state per seed] trained on all places (inner fold of places for early stopping)
  score(states, X, M, S)                   -> mean over states of f per crop;  margins(states, XA, XB, M, S) -> f(A) - f(B)
  save_states(path, states, meta) / load_states(path)   (npz; returns the md5)"""
import hashlib, json
import numpy as np, cv2, torch, torch.nn as nn
RECIPE = dict(crop=80, width=8, lr=2e-3, wd=1e-2, batch=32, max_epochs=20, patience=4, folds=5, inner_every=5, seeds=(0, 1, 2, 3, 4), flips=True, threads=4, scale=.2)
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
# ---------------------------------------------------------------- crops
def crop_channels(src, oy, ox, cy, cx, zs, cz, crop=80, scale=.2):
    """src (17, h, w) raw CT (a window or a canvas) whose pixel (0, 0) is at window coordinates (oy, ox); the crop is crop x crop centred at window (cy, cx) (top-left cy - crop // 2).
    zs: the layers wanted (int; outside 0..16 -> channel 0); cz (17,) the per-layer constant log(1 + median papyrus). -> v = (log(1 + x) - cz[z]) / scale, and the in-source mask"""
    L = len(zs); out = np.zeros((L, crop, crop), np.float32); ins = np.zeros((crop, crop), bool); y0, x0 = cy - crop // 2, cx - crop // 2
    a0, b0 = max(y0, oy), max(x0, ox); a1, b1 = min(y0 + crop, oy + src.shape[1]), min(x0 + crop, ox + src.shape[2])
    if a1 <= a0 or b1 <= b0: return out, ins
    ins[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = True
    for i, z in enumerate(zs):
        if 0 <= z < src.shape[0]: out[i, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = (np.log1p(np.asarray(src[z, a0 - oy:a1 - oy, b0 - ox:b1 - ox], np.float64)) - cz[z]) / scale
    return out, ins
# ---------------------------------------------------------------- the net
class Net(nn.Module):
    def __init__(self, L, width=8):
        super().__init__(); w = width
        self.body = nn.Sequential(nn.Conv2d(L + 2, w, 1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.ReLU(), nn.Conv2d(w, 1, 1))
    def forward(self, X, M, S):
        """X (b, L, H, W), M, S (b, H, W) float -> (b,) site scores: mean of the map over S"""
        m = self.body(torch.cat([X * S[:, None], M[:, None], S[:, None]], 1))[:, 0]; return (m * S).sum((1, 2)) / S.sum((1, 2)).clamp(min=1.)
    def nparams(self): return sum(p.numel() for p in self.parameters())
def _t(a): return torch.from_numpy(np.ascontiguousarray(a, np.float32))
def _flip(X, M, S, g):
    """independent random h / v flips per crop (in-plane only)"""
    fh = g.random(len(X)) < .5; fv = g.random(len(X)) < .5; X, M, S = X.copy(), M.copy(), S.copy()
    for f_, ax in ((fh, -1), (fv, -2)):
        X[f_] = np.flip(X[f_], ax); M[f_] = np.flip(M[f_], ax); S[f_] = np.flip(S[f_], ax)
    return X, M, S
def _net(L, R, seed):
    torch.manual_seed(seed); return Net(L, R['width'])
def _scores(net, X, M, S, idx, bs=64):
    out = np.empty(len(idx)); net.eval()
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]; out[i:i + bs] = net(_t(X[j]), _t(M[j]), _t(S[j])).numpy()
    return out
def _fit(XA, XB, M, S, tr, va, seed, R):
    """one fit: AdamW on the training letters tr, early stopping on the validation letters va (their pair loss), best state restored -> (state, epochs run, best epoch)"""
    torch.set_num_threads(R['threads']); torch.use_deterministic_algorithms(True); net = _net(XA.shape[1], R, seed); g = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), R['lr'], weight_decay=R['wd']); best, bstate, bad, be, ep = np.inf, None, 0, 0, 0
    for ep in range(1, R['max_epochs'] + 1):
        net.train(); order = g.permutation(tr)
        for i in range(0, len(order), R['batch']):
            j = np.sort(order[i:i + R['batch']]); a, ma, sa = XA[j].astype(np.float32), M[j], S[j]; b, mb, sb = XB[j].astype(np.float32), M[j], S[j]
            if R['flips']: a, ma, sa = _flip(a, ma, sa, g); b, mb, sb = _flip(b, mb, sb, g)
            d = net(_t(a), _t(ma), _t(sa)) - net(_t(b), _t(mb), _t(sb)); loss = nn.functional.softplus(-d).mean(); opt.zero_grad(); loss.backward(); opt.step()
        dv = _scores(net, XA, M, S, va) - _scores(net, XB, M, S, va); vl = float(np.logaddexp(0, -dv).mean())
        if vl < best - 1e-6: best, bstate, bad, be = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= R['patience']: break
    return bstate, ep, be
def folds_by_place(place, k):
    u, c = np.unique(place, return_counts=True); order = sorted(range(len(u)), key=lambda i: (-c[i], u[i])); load = np.zeros(k, int); f = {}
    for i in order: j = int(np.argmin(load)); f[u[i]] = j; load[j] += c[i]
    return np.array([f[p] for p in place])
def inner_val(place, tr, every):
    """validation letters for early stopping: every `every`-th training place by name (training places only)"""
    up = sorted(set(place[tr].tolist())); vp = set(up[::every]); m = np.array([place[i] in vp for i in tr]); return tr[~m], tr[m]
def margins_state(state, XA, XB, M, S, idx, L, R):
    net = Net(L, R['width']); net.load_state_dict(state); return _scores(net, XA, M, S, idx) - _scores(net, XB, M, S, idx)
def crossval(XA, XB, M, S, place, R=RECIPE, seeds=None, log=None):
    seeds = R['seeds'] if seeds is None else seeds; n = len(XA); fold = folds_by_place(place, R['folds']); C = np.full((n, len(seeds)), np.nan); G = np.full((n, len(seeds)), np.nan); ST, EP = {}, {}
    for fo in range(R['folds']):
        te = np.flatnonzero(fold == fo); tr0 = np.flatnonzero(fold != fo); tr, va = inner_val(place, tr0, R['inner_every'])
        for si, sd in enumerate(seeds):
            st, ep, be = _fit(XA, XB, M, S, tr, va, 1000 * sd + fo, R); ST[(fo, sd)] = st; EP[(fo, sd)] = (ep, be)
            d = margins_state(st, XA, XB, M, S, te, XA.shape[1], R); G[te, si] = d; C[te, si] = (d > 0) + .5 * (d == 0)
        log and log(f'      fold {fo}: {len(te)} test / {len(tr)} train / {len(va)} stop letters; epochs (run, best) ' + ' '.join(f'{EP[(fo, s_)]}' for s_ in seeds) + f'; held-out acc {np.nanmean(C[te]):.3f}')
    return dict(correct=C, margin=G, fold=fold, states=ST, epochs=EP)
def perm_null(XA, XB, M, S, place, R=RECIPE, perms=10, seed0=100, log=None):
    acc = []
    for p in range(perms):
        g = np.random.default_rng(seed0 + p); sw = np.zeros(len(XA), bool)
        for pl in np.unique(place):
            i = np.flatnonzero(place == pl); sw[g.choice(i, len(i) // 2 + (g.random() < .5) * (len(i) % 2), replace=False)] = True
        A = np.where(sw[:, None, None, None], XB, XA); B = np.where(sw[:, None, None, None], XA, XB); r = crossval(A, B, M, S, place, R, seeds=(seed0 + p,)); acc.append(float(np.nanmean(r['correct'])))
        log and log(f'      permutation {p} (seed {seed0 + p}): held-out accuracy {acc[-1]:.3f}')
    return np.array(acc)
def train_final(XA, XB, M, S, place, R=RECIPE, seeds=None):
    seeds = R['seeds'] if seeds is None else seeds; tr0 = np.arange(len(XA)); tr, va = inner_val(place, tr0, R['inner_every']); return [_fit(XA, XB, M, S, tr, va, 1000 * sd + 99, R)[0] for sd in seeds]
def score(states, X, M, S, R=RECIPE):
    idx = np.arange(len(X)); return np.mean([(lambda net: (net.load_state_dict(st), _scores(net, X, M, S, idx))[1])(Net(X.shape[1], R['width'])) for st in states], 0)
def margins(states, XA, XB, M, S, R=RECIPE): return score(states, XA, M, S, R) - score(states, XB, M, S, R)
def save_states(path, states, meta):
    D = {}
    for i, st in enumerate(states):
        for k, v in st.items(): D[f's{i}::{k}'] = v.numpy()
    np.savez(path, meta=json.dumps(meta), **D); return md5f(path)
def load_states(path):
    Z = np.load(path); n = 1 + max(int(k.split('::')[0][1:]) for k in Z.files if '::' in k); out = [{} for _ in range(n)]
    for k in Z.files:
        if '::' in k: i, nm = k.split('::'); out[int(i[1:])][nm] = torch.from_numpy(Z[k])
    return out, json.loads(str(Z['meta']))
