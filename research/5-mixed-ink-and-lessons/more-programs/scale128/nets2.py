"""nets2.py (lab scale128, for BIG2): bigger readers with today's plan, and one repair of holes for all of them.
WHY THESE. The two best public readers (argus3 and the ink_9um model it comes from; 34.55 M weights each) have the very plan of our small one: a first stage of 3 x 3 x 3 filters over 17 layers, one look over depth, then a flat U-net. What differs: 16 first filters instead of 8, six levels instead of four, and nearly all weights deep down, where the picture is coarse and a weight is cheap. That is the only big reader of which we know that many real letters made it good.
  S   today's reader, weight for weight (515,034 weights)
  V   the public readers' plan, written again here (no third-party file leaves the Mac): levels 32 64 128 256 320 320 wide with 1 3 4 6 6 6 double steps, each beside a shortcut; InstanceNorm; 34.55 M weights
  B A V's smaller brothers, every width times .375 / .125 (lab rewrite's idea, 22 Dec 10:28:35: one net at three sizes): 4.9 M and .54 M weights
HOLES. A blanked px (all layers 0 in the scan) gets the middle grey of its layer's papyrus in the crop, and every InstanceNorm takes mean and spread from papyrus only, crop by crop (lab firstink's seenorm.py, made for batches). A crop without a hole goes through the built-in layer: not a bit changes.
  python3 nets2.py test     self-checks on made-up crops
  python3 nets2.py argus    argus3's public weights in my V against the public code, on made-up crops
  python3 nets2.py work     weights and products a crop"""
import sys, os, math; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F
SIZE = dict(V=1., B=.375, A=.125); KINDS = ('S', 'A', 'B', 'V'); LEVELS, STEPS = (32, 64, 128, 256, 320, 320), (1, 3, 4, 6, 6, 6)
# ---------------------------------------------------------------- papyrus only
class Seen:
    """what the InstanceNorms count now: None (as built) or the crops with a hole and their papyrus"""
    now = None
    def __init__(s, keep):
        """keep (B, H, W) bool, on the net's device: papyrus = True"""
        s.ix = (~keep).flatten(1).any(1).nonzero()[:, 0]; s.k = keep[s.ix][:, None].float() if len(s.ix) else None; s.at = {}
    def level(s, hw):
        if hw not in s.at: m = (F.adaptive_avg_pool2d(s.k, hw) >= .5).float(); s.at[hw] = m, (m.sum((1, 2, 3)) >= 4)          # seenorm.py's rule: a cell counts if half of it is papyrus; with fewer than 4 such cells a crop stays as built
        return s.at[hw]
    def __enter__(s): Seen.now = s if s.k is not None else None; return s
    def __exit__(s, *a): Seen.now = None
def _papyrus(n, x, y):
    s = Seen.now
    if s is None: return y
    m, ok = s.level(tuple(x.shape[-2:])); z = x.index_select(0, s.ix); d = tuple(range(2, x.dim())); v = lambda a: a.view(-1, *(1,) * (x.dim() - 1))
    if x.dim() == 5: m = m[:, :, None]
    c = m.sum(d, keepdim=True).clamp(min=1) * (x.shape[2] if x.dim() == 5 else 1); mu = (z * m).sum(d, keepdim=True) / c; va = ((z - mu) ** 2 * m).sum(d, keepdim=True) / c; q = (z - mu) / torch.sqrt(va + n.eps) * m
    if n.affine: k = (1, -1) + (1,) * len(d); q = q * n.weight.view(k) + n.bias.view(k)
    return y.index_copy(0, s.ix, torch.where(v(ok), q, y.index_select(0, s.ix)))
class IN2(nn.InstanceNorm2d):
    def forward(s, x): return _papyrus(s, x, super().forward(x))
class IN3(nn.InstanceNorm3d):
    def forward(s, x): return _papyrus(s, x, super().forward(x))
def ready_for_holes(n):
    """the same net, its InstanceNorms able to leave holes out; weights and names stay"""
    for m in n.modules():
        if type(m) is nn.InstanceNorm3d: m.__class__ = IN3
        elif type(m) is nn.InstanceNorm2d: m.__class__ = IN2
    return n
def built_in(n):
    """the way back: PyTorch's own InstanceNorms, so that a finished reader is read by the very code that reads the small one (lab firstink's seenorm.py)"""
    for m in n.modules():
        if type(m) is IN3: m.__class__ = nn.InstanceNorm3d
        elif type(m) is IN2: m.__class__ = nn.InstanceNorm2d
    return n
def filled(x, keep):
    """x (B, L, H, W) with every hole px at the mean of its layer's papyrus in the crop; crops without a hole or without papyrus unchanged"""
    m = keep[:, None].to(x.dtype); c = m.sum((2, 3), keepdim=True); return torch.where((keep[:, None]) | (c < 1), x, ((x * m).sum((2, 3), keepdim=True) / c.clamp(min=1)).expand_as(x))
# ---------------------------------------------------------------- the public plan
def cn(a, b, k=3, stride=1, act=True, bias=True): m = [nn.Conv2d(a, b, k, stride=stride, padding=k // 2, bias=bias), IN2(b, affine=True)]; return nn.Sequential(*m, nn.LeakyReLU(1e-2, inplace=True)) if act else nn.Sequential(*m)
class Double(nn.Module):
    """two 3 x 3 steps beside a shortcut"""
    def __init__(s, a, b, stride=1): super().__init__(); s.one, s.two, s.stride = cn(a, b, stride=stride), cn(b, b, act=False), stride; s.skip = cn(a, b, 1, act=False, bias=False) if a != b else None
    def forward(s, x): r = F.avg_pool2d(x, s.stride) if s.stride > 1 else x; r = r if s.skip is None else s.skip(r); return F.leaky_relu(s.two(s.one(x)) + r, 1e-2)
class Flat(nn.Module):
    def __init__(s, cin, w=LEVELS, n=STEPS):
        super().__init__(); s.first = cn(cin, w[0]); s.e = nn.ModuleList([nn.Sequential(*[Double(w[max(i - 1, 0)] if j == 0 else w[i], w[i], 2 if i and j == 0 else 1) for j in range(n[i])]) for i in range(len(w))]); r = list(reversed(range(len(w) - 1))); s.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in r]); s.d = nn.ModuleList([cn(2 * w[i], w[i]) for i in r]); s.o = nn.Conv2d(w[0], 1, 1)
        for m in s.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)): nn.init.kaiming_normal_(m.weight, a=1e-2); m.bias is not None and nn.init.zeros_(m.bias)
        for m in s.modules():
            if isinstance(m, Double): nn.init.zeros_(m.two[1].weight)          # every double step starts as its shortcut
    def forward(s, x):
        x = s.first(x); h = []
        for e in s.e: x = e(x); h.append(x)
        h.pop()
        for u, d in zip(s.up, s.d): x = d(torch.cat([u(x), h.pop()], 1))
        return s.o(x)[:, 0]
class V3(nn.Module):
    """input (B, 17, H, W) like today's reader -> one number a px"""
    def __init__(s, stem3, c=16, w=LEVELS): super().__init__(); s.stem = stem3.Stem(c); s.body = Flat(2 * c, w)          # smaller brothers of the same plan: fewer first filters c, narrower levels w
    def forward(s, x): return s.body(s.stem(x[:, None]))
def reader(kind, seed, px, a2, stem3): kind in KINDS or sys.exit(f'REFUSED: net {kind}'); torch.manual_seed(seed); k = SIZE.get(kind); return ready_for_holes(V3(stem3, round(16 * k), tuple(round(w * k) for w in LEVELS)) if k else px.build_net(a2.NETS['HS']))
def answer(n, x, keep=None):
    """one number a px; with keep (B, H, W) the holes are filled and left out of every mean and spread"""
    if keep is None: return n(x)
    with Seen(keep): return n(filled(x, keep))
def dress(V, L, A, finish, looks=None, holes=False):
    """raw crops V (uint8), labels L (0 bare, 1 ink, 255 ignore), numbers A -> crops, labels, papyrus or None. finish = real1.finish or real2's ready; looks = looks.py or None. While they are turned a hole is marked in the labels, as in looks.dress; with holes on, a hole's px has no label"""
    T = torch
    if looks is None and not holes: return *finish(V, L, A, T), None
    hole = (V == 0).all(1); X, Y = finish(V, T.where(hole, T.where(L == 255, T.full_like(L, 254), L + 2), L), A, T); h = (Y > 1) & (Y != 255); Y = T.where(h, T.where(Y == 254, T.full_like(Y, 255), Y - 2), Y)
    if looks is not None: K = looks.key(A.cpu().numpy()); X = looks.look(X, h, looks.draw(K), K, T)
    return (X, T.where(h, T.full_like(Y, 255), Y), ~h) if holes else (X, Y, None)
size = lambda n: sum(p.numel() for p in n.parameters())
def work(n, N=128):
    """products a crop in one pass forward, in billions"""
    t = [0]; hk = [m.register_forward_hook(lambda m, i, o: t.__setitem__(0, t[0] + (m.weight[0].numel() * o[0].numel() if not isinstance(m, nn.ConvTranspose2d) else m.weight[:, 0].numel() * o[0].numel() // 4))) for m in n.modules() if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d))]
    with torch.no_grad(): n.eval()(torch.zeros(1, 17, N, N))
    [h.remove() for h in hk]; return t[0] / 1e9
# ---------------------------------------------------------------- self-checks
def frozen(): import real1s as RS; R2, px, a2, _ = RS.Q.frozen(); return RS, R2, px, a2, R2.stem3
def cmd_work():
    RS, R2, px, a2, s3 = frozen(); torch.set_num_threads(1)
    for k in KINDS: n = reader(k, 1, px, a2, s3); print(k, f'{size(n):,} weights, {work(n):.2f} billion products a crop of 128 px')
def cmd_argus():
    """in a process of its own: lab firstink's loader of the public code and the painter lab's recipe both bring a file run.py"""
    import importlib.util as iu; sys.path.insert(0, 'LABS/firstink/code'); import pubmaps as PM; pub = PM.load('argus3', 'cpu', 1); sp = iu.spec_from_file_location('stem3', 'LABS/first_painters/code/proxy4/stem3.py'); s3 = iu.module_from_spec(sp); sp.loader.exec_module(s3); torch.manual_seed(7); n = ready_for_holes(V3(s3)); d = {k: t for k, t in torch.load(PM.SRC['argus3'][0], map_location='cpu', weights_only=True)['model'].items() if '.all_modules.' not in k}; print('  ', n.load_state_dict(public(d), strict=True)); n.eval(); g = torch.Generator().manual_seed(1); x = F.avg_pool2d(torch.randn(2 * 17, 1, 130, 130, generator=g), 3, 1).view(2, 17, 128, 128) * 2; x[1] += torch.exp(-(torch.arange(17) - 8.) ** 2 / 18)[:, None, None]
    with torch.no_grad(): a, b = n(x), pub.fwd(x[:, None]).float()[:, 0]
    gap = float((a - b).abs().max()); ok = gap < 1e-4 and float(b.std()) > .05; print('PASS' if ok else 'FAIL', f"argus3's weights in my V give argus3's own answers (largest gap {gap:.1e}, spread of the answers {float(b.std()):.2f}): V is the public plan"); sys.exit(0 if ok else 1)
def public(d):
    """names of the public weight file -> names in V"""
    o = {}
    for k, t in d.items():
        q = k.replace('network.', ''); f = q.split('.')
        if q.startswith('depth_fusion.'): m = 'stem.' + q[13:]
        elif q.startswith('task_heads.ink.'): m = 'body.o.' + f[-1]
        elif 'transpconvs' in q: m = f'body.up.{f[2]}.{f[3]}'
        else:
            e = {'conv': 0, 'norm': 1}[f[-2]]; m = f'body.first.{e}.{f[-1]}' if 'encoder.stem' in q else f'body.d.{f[2]}.{e}.{f[-1]}' if 'shared_decoder' in q else f"body.e.{f[2]}.{f[4]}.{dict(conv1='one', conv2='two', skip='skip')[f[5]]}.{e}.{f[-1]}"
        o[m] = t
    return o
def cmd_test():
    torch.set_num_threads(1); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); RS, R2, px, a2, s3 = frozen(); import looks as LK, numpy as np; g = torch.Generator().manual_seed(1); X = F.avg_pool2d(torch.randn(3 * 17, 1, 66, 66, generator=g), 3, 1).view(3, 17, 64, 64) * 2; keep = torch.ones(3, 64, 64, dtype=torch.bool); keep[1, 20:50, 30:] = False; keep[2, :] = False; keep[2, 0, :3] = True; big = lambda a, b: float((a - b).detach().abs().max())
    S = reader('S', 7, px, a2, s3); torch.manual_seed(7); S0 = px.build_net(a2.NETS['HS']); say("S is today's reader: same names, same weights, same answers", [k for k, _ in S.named_parameters()] == [k for k, _ in S0.named_parameters()] and all(torch.equal(a, b) for a, b in zip(S.state_dict().values(), S0.state_dict().values())) and torch.equal(S.eval()(X), S0.eval()(X)))
    V = reader('V', 7, px, a2, s3); q = [size(V)] + [size(reader(k, 7, px, a2, s3)) for k in 'BA']; say(f'V has 34.55 M weights, its brothers B 4.9 M and A .54 M ({q})', [round(v / 1e6, 2) for v in q] == [34.55, 4.87, .54])
    for nm, n in (('S', S), ('V', V)):
        torch.manual_seed(3); [nn.init.normal_(m.two[1].weight, 1, .1) for m in n.modules() if isinstance(m, Double)]; n.eval(); a = n(X); b = answer(n, X, keep); c = answer(n, X[:1], keep[:1]); Z = X.clone(); Z[1, :, 20:50, 30:] = 77.; say(f'{nm}: without a hole not a bit changes; with one the answer changes; what stands in the hole does not matter', torch.equal(a[0], b[0]) and torch.equal(n(X[:1]), c) and not torch.equal(a[1], b[1]) and torch.equal(answer(n, Z, keep)[1], b[1]))
        import importlib.util as iu; p = 'LABS/firstink/code/seenorm.py'
        if os.path.exists(p):
            IN = nn.InstanceNorm2d.forward, nn.InstanceNorm3d.forward; sp = iu.spec_from_file_location('seenorm', p); SN = iu.module_from_spec(sp); sp.loader.exec_module(SN); built_in(n); SN.seen(keep[1].numpy()); q = n(filled(X[1:2], keep[1:2])); SN.seen(None); nn.InstanceNorm2d.forward, nn.InstanceNorm3d.forward = IN; ready_for_holes(n); say(f"{nm}: a crop with a hole gets the answer of lab firstink's seenorm.py (largest gap {big(q[0], b[1]):.1e}, spread of the answers {float(q.std()):.2f})", big(q[0], b[1]) <= 1e-4 * float(q.std()))
    n = reader('V', 7, px, a2, s3); say('V starts with every double step as its shortcut, bias at 0', all(float(m.two[1].weight.abs().max()) == 0 for m in n.modules() if isinstance(m, Double)))
    r = np.random.default_rng(5); v = torch.from_numpy(r.integers(60, 190, (16, 17, 128, 128)).astype(np.uint8)); v[3, :, 10:60, 5:70] = 0; v[11, :, :, 100:] = 0; l = torch.from_numpy(r.integers(0, 2, (16, 128, 128)).astype(np.uint8)); l[:, 40:50] = 255; A = np.zeros((16, 7), np.float32); A[:, 0], A[:, 1] = 125, 35; A[:, 2:5] = r.standard_normal((16, 3)) * .1; A[:, 5] = r.integers(0, 4, 16); A[:, 6] = r.random(16) < .5; A = torch.from_numpy(A); fi = RS.R.finish
    a, b = dress(v, l, A, fi), fi(v, l, A, torch); say('dress with nothing on is the recipe itself', torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] is None); a, b = dress(v, l, A, fi, LK), LK.dress(v, l, A, fi, torch); say("dress with changing looks is looks.py's own", torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])); a, b = dress(v, l, A, fi, None, True), fi(v, l, A, torch); h = ~a[2]; say(f'dress with holes on: the papyrus turns with the crop, px in a hole have no label, all else is as before ({int(h.sum())} px)', int(h.sum()) == 50 * 65 + 128 * 28 and bool((a[1][h] == 255).all()) and torch.equal(a[1][~h], b[1][~h]) and torch.equal(a[0], b[0]) and float(a[0].amax(1)[h].max()) < float(a[0].amin(1)[~h].min()))
    for k in ('S', 'B', 'V'):
        n = reader(k, 7, px, a2, s3).train(); o = torch.optim.AdamW(n.parameters(), lr=1e-3); p0 = [p.detach().clone() for p in n.parameters()]
        for _ in range(2): u = answer(n, X[:2], keep[:2]); y = torch.zeros_like(u); y[:, 20:40, 20:40] = 1; e = F.binary_cross_entropy_with_logits(u, y); o.zero_grad(); e.backward(); o.step()
        say(f'{k}: two steps with a hole in the batch move every weight, all finite', all(not torch.equal(a, b) and bool(torch.isfinite(a).all()) for a, b in zip(n.parameters(), p0)))
    import resource; print(f'{sum(ok)} of {len(ok)} PASS, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(test=cmd_test, argus=cmd_argus, work=cmd_work)[sys.argv[1]](*sys.argv[2:])
