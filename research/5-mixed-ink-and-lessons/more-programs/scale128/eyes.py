"""eyes.py (lab scale128): LEARNED EYES + LIBRARY. library.py's formula knows only ink that ADDS brightness; real clear letters don't show that (out/real_grain_B2.txt). Here a network says for every spot how inky it looks, whatever ink does to the papyrus, and the library asks which stored outline explains those spots best.
  evidence of outline n = beta x sum over its px of (logit - c); outlines compete; answer = their weighted average, mixed with the network's own map by w. beta, c, w: chosen on 60 training scrolls kept apart, at each dose.
worlds: add = ink adds its look (as before); tex = ink only makes the papyrus's own pattern stronger in its layers, mean brightness unchanged (stands for real ink, lab fine: +17 % fine contrast)
"""
import sys, time, json, math, copy, itertools; sys.path.insert(0, 'LABS/scale128/code'); import torch, torch.nn.functional as F, wall, reader128, grain2; from toy import auc, L, S; torch.set_num_threads(1); N = S * S; KAP = .55
def make(W, G, n, g):
    if W == 'add': x, m, f, _, _ = wall.world(G, n, 2, g); return x, m, f
    x, m, f, A, u = wall.world(G, n, 2, g, amp=0., raw=True); u = u / u.amax(1, keepdim=True); x = x.view(G, n, L, S, S) * (1 + KAP * u[:, None, :, None, None] * m.view(G, n, 1, S, S)); X = torch.cat([x, f], 1); X = (X - X.mean((2, 3, 4), keepdim=True)) / X.std((2, 3, 4), keepdim=True); return X[:, :n].reshape(-1, L, S, S), m, X[:, n:]
mean = lambda a: sum(a) / max(len(a), 1)
def lib(z, M, beta, c): l = beta * ((z.flatten(1) - c) @ M.T); return torch.softmax(l, 1) @ M, torch.logsumexp(l, 1) - math.log(len(M))
def rank(p): return p.flatten(1).argsort(1).argsort(1).float() / N
if __name__ == '__main__':
    W, net, seed, mx = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); torch.manual_seed(seed); m = reader128.Reader128(width=.5) if net == 'today' else grain2.Grain2(K=6, A=8, r=5, floors=(.02, .2)); ema = copy.deepcopy(m).eval(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2); g = torch.Generator().manual_seed(1000 + seed); t0 = time.time()
    xt, yt, ft = make(W, 150, 2, torch.Generator().manual_seed(5)); xv, yv, fv = make(W, 60, 2, torch.Generator().manual_seed(77 + seed)); at = {20 * 2 ** i: 2 ** i for i in range(9) if 2 ** i <= mx}; store = []; bare = ft.reshape(-1, L, S, S)
    for s in range(1, 20 * mx + 1):
        for q in opt.param_groups: q['lr'] = 1e-3 * min(1, s / 40)
        x, y, f = make(W, 4, 4, g); store.append(y.flatten(1)); l = F.binary_cross_entropy_with_logits(m(x, f), y, reduction='none'); l = .5 * (l * y).sum() / y.sum() + .5 * (l * (1 - y)).sum() / (1 - y).sum(); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); b = (1 - 1 / s) ** 8
        with torch.no_grad():
            for p, q in zip(ema.state_dict().values(), m.state_dict().values()): p.lerp_(q, 1 - b) if p.is_floating_point() else p.copy_(q)
        if s in at:
            with torch.no_grad():
                M = torch.cat(store); zv, zt = ema(xv, fv), ema(xt, ft); best = (0,)
                for beta, c in itertools.product((.1, .2, .4, .8, 1.6), (-.2, 0., .2, .4)):
                    p, _ = lib(zv, M, beta, c)
                    for w in (.5, 1.): a = mean(auc((w * rank(p) + (1 - w) * rank(zv)).view(-1, S, S), yv)); best = max(best, (a, beta, c, w))
                _, beta, c, w = best; p, ev = lib(zt, M, beta, c); a1, a2 = mean(auc(zt, yt)), mean(auc((w * rank(p) + (1 - w) * rank(zt)).view(-1, S, S), yt)); a3 = mean(auc(rank(lib(zt, M[:320], beta, c)[0]).view(-1, S, S), yt))
                zb = ema(bare, ft); evb = lib(zb, M, beta, c)[1]; k = yt.flatten(1).sum(1) > 8; two = lambda a, b: float((a[:, None] > b[None]).float().mean()); top = lambda z: z.flatten(1).topk(40, 1).values.mean(1)
                print(json.dumps(dict(world=W, net=net, seed=seed, dose=at[s], net_alone=round(a1, 4), with_library=round(a2, 4), library_of_320=round(a3, 4), finds_inked_crop_net=round(two(top(zt)[k], top(zb)), 3), finds_inked_crop_library=round(two(ev[k], evb), 3), beta=beta, c=c, w=w, sec=round(time.time() - t0))), flush=True)
