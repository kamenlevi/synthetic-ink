"""Payoff proxy, the reader ladder: A = small U-Net from scratch (px.train); B = argus3 + short fine-tune (small version of READERWORK8 train_v8.py); C = frozen argus3 features + linear layer.
All give maps in the teacher's frame. argus3's own map frame is 8 px off in both axes: training targets are moved into its frame and its maps back, at every step including step 0.
B and C see each 160 px crop inside its untouched 256 px surroundings (argus3 needs multiples of 64); the surroundings carry no label."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px
import numpy as np, cv2
from scipy import ndimage as ndi
A3 = f'{px.S}/code/a3k0.py'; CX, B_STEPS, B_BS, B_LR, OFF = 256, 200, 2, 1e-4, 8; a3 = None
def argus(device):
    global a3
    if a3 is None: a3 = px.imp('a3k0', A3); a3.load(device, 4)                                # asserts the weights' md5 c327c263
    return a3
def back(p): q = np.zeros_like(p); q[..., OFF:, OFF:] = p[..., :-OFF, :-OFF]; return q                       # map -> teacher frame (= unitscore.shift(p, -8, -8); the 8 px edge lies outside the scored area)
def context(D, n, crop, lab, y, x):
    """crop pasted into the untouched window -> (17,256,256), labels with 255 outside the crop"""
    c = (CX - px.CR) // 2; ya, xa = int(np.clip(y - c, 0, px.HW - CX)), int(np.clip(x - c, 0, px.HW - CX)); v = np.array(D.V(n)[:, ya:ya + CX, xa:xa + CX]); l = np.full((CX, CX), 255, np.uint8); s = (slice(y - ya, y - ya + px.CR), slice(x - xa, x - xa + px.CR)); v[(slice(None),) + s] = crop; l[s] = lab; return v, l
def to_argus(l): o = np.full_like(l, 255); o[:-OFF, :-OFF] = l[OFF:, OFF:]; return o
def aug_intensity(x, rs):                                                                     #
    g = math.exp(rs.uniform(math.log(0.7), math.log(1.4))); x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g
    m = x.mean(); x = (x - m) * rs.uniform(0.7, 1.35) + m + rs.uniform(-25, 30)
    k = rs.uniform(-0.6, 1.0)
    if abs(k) > 0.15:
        bl = np.stack([cv2.GaussianBlur(l, (0, 0), 1.2) for l in x.astype(np.float32)]); x = x + k * (x - bl)
    if rs.random() < 0.5: x = x + rs.normal(0, rs.uniform(0, 6), x.shape)
    return x.astype(np.float32)
class ReaderA:
    chunk = 1
    def __init__(s, D, device): s.D, s.dev = D, device
    def fit(s, S, neg, ids, seed, steps=None): f = lambda Z, i, by: (Z['v'][i], Z['l'][i], Z['st'][i], by); k = np.arange(len(neg['l'])); s.net = px.train(f(S, ids, px.by_bin([S['b'][i] for i in ids])), f(neg, k, [k]), seed, steps or px.STEPS, s.dev); return s
    def window(s, n): return px.infer(s.net, s.D.V(n), px.norm_stats(s.D, [n])[0], s.dev)
    def patch(s, n, v, y, x): return px.infer(s.net, v, px.norm_stats(s.D, [n])[0], s.dev)
class Argus:
    """tiles 512, stride 256, Hann, norm per tile = a3k0.predict; several output channels at once"""
    def __init__(s, D, device): s.D, s.dev, s.a = D, device, argus(device); s.out = lambda x: s.a.fwd(x)
    def maps(s, st):
        import torch
        H, W = st.shape[1:]; acc = ws = 0
        with torch.no_grad():
            for y in range(0, H - 511, 256):
                for x in range(0, W - 511, 256): p = torch.sigmoid(s.out(torch.from_numpy(s.a.norm(np.asarray(st[:, y:y + 512, x:x + 512], np.float32)))[None, None].to(s.dev))[0].float()); z = torch.zeros((len(p), H, W), device=s.dev); w = torch.zeros((H, W), device=s.dev); z[:, y:y + 512, x:x + 512] = p * s.a.HANN; w[y:y + 512, x:x + 512] = s.a.HANN; acc = acc + z; ws = ws + w
        return back((acc / ws.clamp(min=1e-6)).cpu().numpy())
    def patch_maps(s, n, v, y, x): ya, xa = (int(np.clip(t - 176, 0, 512)) for t in (y, x)); w = np.array(s.D.V(n)[:, ya:ya + 512, xa:xa + 512]); s_ = (slice(y - ya, y - ya + px.CR), slice(x - xa, x - xa + px.CR)); w[(slice(None),) + s_] = v; return s.maps(w)[(slice(None),) + s_]
    def window(s, n): return s.maps(s.D.V(n))[0]
    def patch(s, n, v, y, x): return s.patch_maps(n, v, y, x)[0]
class ReaderB(Argus):
    """argus3 fine-tuned: 200 steps, 2 ink + 2 blank crops, loss and intensity augmentation of train_v8 (BCE + .5 Dice + skeleton recall; lr 1e-4, weight decay 3e-5, clip 1). Differences: hard labels with an
    ignore zone, 256 px instead of 512, no depth jitter, no checkpoint choice (last step)."""
    chunk = 1
    def fit(s, S, neg, ids, seed, steps=None):
        import torch, torch.nn.functional as F
        steps = B_STEPS if steps is None else steps
        if not hasattr(Argus, 'w0'): Argus.w0 = {k: v.detach().cpu().clone() for k, v in s.a.net.state_dict().items()}
        net = s.a.net; net.load_state_dict(Argus.w0)
        if steps == 0: return s
        torch.manual_seed(seed); rs = np.random.default_rng([seed, 99]); ra = np.random.default_rng([seed, 98]); [p.requires_grad_(True) for p in net.parameters()]; opt = torch.optim.AdamW(net.parameters(), lr=B_LR, weight_decay=3e-5); by = px.by_bin([S['b'][i] for i in ids])
        for k in range(steps):
            for g in opt.param_groups: g['lr'] = B_LR * min(1, (k + 1) / 20) * .5 * (1 + math.cos(math.pi * k / steps))
            X, Y, K = [], [], []
            for j in range(2 * B_BS):
                u = rs.random(4); Z, i = (S, ids[by[int(np.searchsorted(px.CMIX, u[0], 'right'))][int(u[1] * len(by[int(np.searchsorted(px.CMIX, u[0], 'right'))]))]]) if j < B_BS else (neg, int(u[1] * len(neg['l'])))
                v, l = context(s.D, Z['w'][i], Z['v'][i], Z['l'][i], *Z['yx'][i]); v = np.rot90(s.a.norm(aug_intensity(v.astype(np.float32), np.random.default_rng([seed, k, j]))), int(u[2] * 4), (1, 2)); l = np.rot90(l, int(u[2] * 4))
                if u[3] < .5: v, l = v[..., ::-1], l[..., ::-1]
                l = to_argus(np.ascontiguousarray(l)); ink = l == 1; e = ndi.distance_transform_edt(ink); X.append(np.ascontiguousarray(v)); Y.append(l); K.append(ink & (e >= ndi.maximum_filter(e, 3)) & (e >= 1))
            x = torch.from_numpy(np.stack(X))[:, None].to(s.dev); l = torch.from_numpy(np.stack(Y))[:, None].to(s.dev); sk = torch.from_numpy(np.stack(K).astype(np.float32))[:, None].to(s.dev); m = (l != 255).float(); y = (l == 1).float(); lg = s.a.fwd(x).float(); p = torch.sigmoid(lg) * m
            L = (F.binary_cross_entropy_with_logits(lg, y, reduction='none') * m).sum() / m.sum().clamp(min=1) + .5 * (1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)) + 1 - ((p * sk).sum() + 1) / (sk.sum() + 1)
            opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            if k % 50 == 0: assert math.isfinite(float(L.detach())); px.guard()
        opt.zero_grad(set_to_none=True); return s
class ReaderC(Argus):
    """frozen argus3 + linear layer on the 32 features its own last layer reads. Logistic regression on <= 400 ink + 400 blank px per crop, classes balanced, ink crops weighted to the shipping mix, L2 1e-3, no augmentation.
    The backbone never changes, so several fitted layers read a window in one pass."""
    chunk = 6; NP = 400
    def __init__(s, D, device):
        super().__init__(D, device); s.F = {}; s.heads = []; s.memo = {}; s.k = 0; h = [m for n, m in s.a.net.named_modules() if type(m).__name__ == 'Conv2d' and m.out_channels == 1 and m.in_channels == 32]; assert len(h) == 1; s.head = h[0]; s.grab = None; s.head.register_forward_pre_hook(lambda m, i: setattr(s, 'grab', i[0])); s.out = s.lin
    def lin(s, x):
        import torch
        s.a.fwd(x); assert s.grab.shape[-2:] == x.shape[-2:]; W = torch.from_numpy(np.stack([w for w, _ in s.heads])).to(s.dev); b = torch.from_numpy(np.array([b for _, b in s.heads], np.float32)).to(s.dev); return torch.einsum('kc,bchw->bkhw', W, s.grab) + b[None, :, None, None]
    def feats(s, Z, tag, i):
        import torch
        if (tag, i) not in s.F:
            v, l = context(s.D, Z['w'][i], Z['v'][i], Z['l'][i], *Z['yx'][i]); l = to_argus(l).ravel(); rs = np.random.default_rng([i, 55]); o = []
            with torch.no_grad(): s.a.fwd(torch.from_numpy(s.a.norm(v.astype(np.float32)))[None, None].to(s.dev))
            f = s.grab[0].float().cpu().numpy().reshape(32, -1)
            for c in (1, 0): j = np.flatnonzero(l == c); j = rs.choice(j, s.NP, replace=False) if len(j) > s.NP else j; o.append(f[:, j].T.copy())
            s.F[tag, i] = o
        return s.F[tag, i]
    def fit(s, S, neg, ids, seed, steps=None):
        import torch
        X, y, w = [], [], []; b = [S['b'][i] for i in ids]; n = {q: b.count(q) for q in set(b)}; mix = dict(zip(px.BINS, px.MIX))
        for i, q in zip(ids, b): ink, bl = s.feats(S, S['tag'], i); X += [ink, bl]; y += [np.ones(len(ink)), np.zeros(len(bl))]; w += [np.full(len(ink), mix.get(q, 1) / n[q] / max(len(ink), 1)), np.full(len(bl), mix.get(q, 1) / n[q] / max(len(bl), 1))]
        for i in range(len(neg['l'])): _, bl = s.feats(neg, neg['tag'], i); X.append(bl); y.append(np.zeros(len(bl))); w.append(np.full(len(bl), 1 / len(neg['l']) / max(len(bl), 1)))
        X, y, w = np.concatenate(X), np.concatenate(y).astype(np.float32), np.concatenate(w); w[y == 1] /= w[y == 1].sum(); w[y == 0] /= w[y == 0].sum(); mu, sd = X.mean(0), X.std(0) + 1e-6; x = torch.from_numpy((X - mu) / sd).double(); t, q = torch.from_numpy(y).double(), torch.from_numpy(w / 2).double(); th = torch.zeros(33, dtype=torch.double, requires_grad=True); opt = torch.optim.LBFGS([th], max_iter=200, line_search_fn='strong_wolfe')
        def cl(): opt.zero_grad(); l = (torch.nn.functional.binary_cross_entropy_with_logits(x @ th[:32] + th[32], t, reduction='none') * q).sum() + 1e-3 * (th[:32] ** 2).sum(); l.backward(); return l
        opt.step(cl); a = th.detach().numpy(); s.heads.append(((a[:32] / sd).astype(np.float32), np.float32(a[32] - (a[:32] / sd * mu).sum()))); return s
    def view(s, k): s.k = k; return s
    def reset(s): s.heads = []; s.memo = {}
    def window(s, n):
        if n not in s.memo: s.memo[n] = s.maps(s.D.V(n)).astype(np.float16)
        return s.memo[n][s.k].astype(np.float32)
    def patch(s, n, v, y, x):
        key = n, y, x, hash(v.tobytes())
        if key not in s.memo: s.memo[key] = s.patch_maps(n, v, y, x).astype(np.float16)
        return s.memo[key][s.k].astype(np.float32)
LADDER = dict(A=ReaderA, B=ReaderB, C=ReaderC)
