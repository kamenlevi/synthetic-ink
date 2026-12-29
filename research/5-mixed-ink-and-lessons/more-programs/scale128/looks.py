"""looks.py (lab scale128, BIG2): no letter looks the same twice. Each crop's look is changed at random, after the recipe's own scaling, turn and mirror. Only papyrus changes: a blanked px (all layers zero in the scan) keeps its value and gives nothing to its neighbours. Labels aren't touched.
WHY. Our small readers' first layer has no bias and is followed by InstanceNorm, so a crop made stronger or brighter as a whole comes out the same (lab history 22 Dec, lab keeplearn's skeptic). Of the recipe's three changes only the tilt over depth reaches the net. In 19,200 steps a reader meets one letter 70 to 1,080 times with hardly any change but place, turn and mirror.
WHAT. Changes and ranges of the public recipe that taught Reader V3 (villa ink_detection/data/augmentations.py, 'default') and argus3 (ink-swarm train.py: +-2 layers, layer mixing); each at .5 as in BigAug (1906.03347), because our letters come from three scrolls and theirs from at least seven. Two ranges come from lab's measured traits (TRAITS_0211.md, B4 and B7), wide enough for 0814 on one side and 0211 on the other: sheets 40 um (0211), 58 (0139), 61 (Paris 4), 71 (0814); texture over sheet contrast .84, 1.44, 2.12, 3.22.
LEFT OUT: the whole crop times -1 (which side is ink is knowledge, not look), brightness and contrast of the whole crop (never reach the net), blanked boxes (holes are a question of their own), smear and low resolution (blur covers them).
  shift    always: -2 .. +2 whole layers                       stretch  sheet .62 to 1.3 times as thick, about the middle layer; layers beyond the end are mirrored
  profile  the sheet's contrast .45 to 2.5 times as strong against its texture
  curve    each layer's strength and level, a line through three points: exp(N(0, .15)), N(0, .3)
  gamma    exponent .7 to 1.5 on the crop's own range, one in three on the negative; mean and spread restored
  shade    a slow slope of level across the crop (3 x 3 points, sd up to .3)            mix  .1 to .4 of a layer replaced by its two neighbours' mean
  sharp    blur of .3 to 1.5 px, or sharpening by .1 to 1.5 (one or the other)          noise  sd up to .2, white to 1 px wide
Sizes in units of the papyrus's spread (sd). Order: geometry, density, scanner. The numbers are keyed by the crop's own three jitter numbers (they come from start, step and place in the batch), never by the arm: arms that see the same crop see the same look.
  python3 looks.py test"""
import numpy as np
ON = ('stretch', 'profile', 'curve', 'gamma', 'shade', 'mix', 'sharp', 'noise'); P = .5; SD = 1 / 1.349          # crops are scaled by the window's IQR; one sd is .74 of it
WIDE = dict(stretch=1, profile=1, curve=6, gamma=2, shade=10, mix=1, sharp=3, noise=2); AT = {}; N_ = 1 + len(ON)
for _n in ON: AT[_n] = slice(N_, N_ + WIDE[_n]); N_ += WIDE[_n]
key = lambda A: np.ascontiguousarray(np.asarray(A, np.float32)[:, 2:5]).view(np.uint32)          # A: real1.py's seven numbers a crop; 2 to 4 are its jitter
def draw(K, p=P):
    """(n, N_) float32: shift | switches | the numbers of each change, always all of them, so that a switch never moves the others' draws"""
    o = np.zeros((len(K), N_), np.float32)
    for j, q in enumerate(K):
        r = np.random.default_rng([870777] + [int(v) for v in q]); u = r.random(20); z = r.standard_normal(15); g = .7 + .3 * u[9] if u[10] < .5 else 1 + .5 * u[9]
        o[j] = np.r_[np.floor(u[0] * 5) - 2, u[1:9] < p, np.exp(np.log(.62) + np.log(1.3 / .62) * u[11]), np.exp(np.log(.45) + np.log(2.5 / .45) * u[12]), z[:3] * .15, z[3:6] * .3 * SD, g, u[13] < 1 / 3, .3 * SD * u[14], z[6:15], .1 + .3 * u[15], u[16] < .5, .3 + 1.2 * u[17], .1 + 1.4 * u[17], .2 * SD * u[18], u[19]]
    return o
def row(name=None, shift=0, *v):
    """one crop's numbers with a single change switched on, at strength v (for tests)"""
    o = np.zeros((1, N_), np.float32); o[0, 0] = shift; o[0, AT['stretch']] = o[0, AT['profile']] = o[0, AT['gamma'].start] = 1
    if name: o[0, 1 + ON.index(name)] = 1; o[0, AT[name]] = v
    return o
def only(d, name):
    """the same draws with one change alone at work"""
    o = d.copy(); o[:, 0] = d[:, 0] if name == 'shift' else 0; o[:, 1:1 + len(ON)] = 0
    if name in ON: o[:, 1 + ON.index(name)] = 1
    return o
def _smooth(x, sd, torch, r=5):
    """x (B, L, H, W): each crop blurred in the sheet by its own sd (px)"""
    F = torch.nn.functional; B, L, H, W = x.shape; t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32); w = torch.exp(-t[None] ** 2 / (2 * sd.clamp(min=.05)[:, None] ** 2)); w = w / w.sum(1, keepdim=True); y = F.pad(x.transpose(0, 1), (r, r, r, r), mode='reflect'); return F.conv2d(F.conv2d(y, w.view(B, 1, -1, 1), groups=B), w.view(B, 1, 1, -1), groups=B).transpose(0, 1), w
def _layers(x, src, torch):
    """each crop read at its own layer positions src (B, L), linear between layers, mirrored beyond the ends"""
    E = x.shape[1] - 1; src = E - (E - src.abs()).abs(); i = src.floor().clamp(0, E - 1).long(); f = (src - i)[..., None, None]; ix = lambda q: q[..., None, None].expand(-1, -1, *x.shape[2:]); return x.gather(1, ix(i)) * (1 - f) + x.gather(1, ix(i + 1)) * f
def look(X, hole, d, K, torch):
    """X (B, L, H, W) scaled crops, hole (B, H, W) bool, d from draw(K) -> changed crops. The noise comes from a generator set by the batch's first key"""
    F = torch.nn.functional; B, L, H, W = X.shape; D = X.device; q = torch.from_numpy(d).to(D); on = {n: q[:, 1 + i] > 0 for i, n in enumerate(ON)}; v1 = lambda a: a.view(-1, 1, 1, 1); at = lambda name, new, old: torch.where(v1(on[name]), new, old); c = lambda n: q[:, AT[n]].unbind(1); h = hole[:, None]; keep = (~h).float(); m = keep.sum((2, 3)).clamp(min=1); mean = lambda a: ((a * keep).sum((2, 3)) / m)[..., None, None]
    x = X * keep; x = torch.where(h, mean(x).expand_as(x), X)          # a hole holds its layer's mean papyrus grey while the look changes
    z = torch.arange(L, device=D, dtype=torch.float32)[None]; mid = (L - 1) / 2; t, = c('stretch'); x = _layers(x, (z - mid) / torch.where(on['stretch'], t, torch.ones_like(t))[:, None] + mid + q[:, :1], torch)
    a, = c('profile'); u = mean(x); x = at('profile', x + (v1(a) - 1) * (u - u.mean(1, keepdim=True)), x)
    cu = q[:, AT['curve']]; u = z / (L - 1) * 2; i = u.floor().clamp(max=1).long().expand(B, -1); f = u - i; line = lambda a: (a.gather(1, i) * (1 - f) + a.gather(1, i + 1) * f)[..., None, None]; x = at('curve', x * torch.exp(line(cu[:, :3])) + line(cu[:, 3:]), x)
    ga, neg = c('gamma'); s = v1(1 - 2 * neg); y = x * s; lo, hi = v1(y.flatten(1).amin(1)), v1(y.flatten(1).amax(1)); y = ((y - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1) ** v1(ga); ms = lambda a: (v1(a.flatten(1).mean(1)), v1(a.flatten(1).std(1))); (m1, s1), (m0, s0) = ms(y), ms(x * s); x = at('gamma', ((y - m1) / s1.clamp(min=1e-6) * s0 + m0) * s, x)
    sh = q[:, AT['shade']]; x = at('shade', x + F.interpolate(sh[:, 1:].reshape(B, 1, 3, 3), size=(H, W), mode='bilinear', align_corners=True) * v1(sh[:, 0]), x)
    w, = c('mix'); w = v1(w); e = torch.cat([x[:, :1], x, x[:, -1:]], 1); x = at('mix', (1 - w) * x + w * .5 * (e[:, :-2] + e[:, 2:]), x)
    wh, bl, am = c('sharp'); y, _ = _smooth(x, torch.where(wh > 0, bl, torch.ones_like(bl)), torch); x = at('sharp', torch.where(v1(wh) > 0, y, x + v1(am) * (x - y)), x)
    ns, wi = c('noise'); G = torch.Generator(device=D); G.manual_seed(int(np.random.SeedSequence([870778] + [int(v) for v in K[0]]).generate_state(1)[0])); e, w = _smooth(torch.randn(X.shape, generator=G, device=D), wi, torch); x = at('noise', x + e / v1((w ** 2).sum(1)) * v1(ns), x)
    return torch.where(h, X, x)
def dress(V, L, A, finish, torch, p=P):
    """real1.finish and then the look: raw crops V, labels L (0 bare, 1 ink, 255 ignore), numbers A -> crops, labels. While they are turned, a hole is marked in the labels: 254 where the label is 'ignore', else the label plus 2; afterwards every label is as finish gives it"""
    hole = (V == 0).all(1); X, Y = finish(V, torch.where(hole, torch.where(L == 255, torch.full_like(L, 254), L + 2), L), A, torch); h = (Y > 1) & (Y != 255); K = key(A.cpu().numpy()); return look(X, h, draw(K, p), K, torch), torch.where(h, torch.where(Y == 254, torch.full_like(Y, 255), Y - 2), Y)
def test():
    import torch; torch.set_num_threads(1); torch.use_deterministic_algorithms(True); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); g = torch.Generator().manual_seed(1); F = torch.nn.functional; e = F.avg_pool2d(torch.randn(6 * 17, 1, 130, 130, generator=g), 3, 1).view(6, 17, 128, 128); X = e / e.std() * SD + .8 * torch.exp(-(torch.arange(17) - 8.) ** 2 / 18)[None, :, None, None]; hole = torch.zeros(6, 128, 128, dtype=torch.bool); hole[1, 40:90, 100:] = True; hole[2, :, :60] = True; X = torch.where(hole[:, None], torch.full_like(X, -5.), X)
    A = np.random.default_rng(3).standard_normal((4000, 7)).astype(np.float32) * .1; K = key(A); d = draw(K[:6]); k6 = K[:6]; run = lambda dd, Z=X, kk=k6: look(Z, hole, dd, kk, torch); a = run(d); far = ~hole[:, None].expand_as(X)
    say('nothing switched on: not a bit changes', torch.equal(run(only(d, 'none')), X) and torch.equal(look(X[:1], hole[:1], row(), k6[:1], torch), X[:1])); say('the same crop number gives the same bits, another one another look', torch.equal(a, run(d)) and np.array_equal(d, draw(K[:6])) and not np.array_equal(d, draw(K[6:12])) and not torch.equal(a, run(draw(K[6:12]), X, K[6:12])))
    say('a hole keeps its value', bool((a[~far] == -5.).all())); say("what lies in a hole can't reach the papyrus", torch.equal(run(d, torch.where(hole[:, None], torch.full_like(X, 9.), X))[far], a[far]))
    big = draw(K); c = big[:, 1:1 + len(ON)]; say(f'switches: each on in {c.mean(0).round(2).tolist()}, shifts {np.unique(big[:, 0]).tolist()}, {c.sum(1).mean():.1f} changes a crop beside the shift; sheets {big[:, AT["stretch"]].min():.2f} to {big[:, AT["stretch"]].max():.2f}, contrast {big[:, AT["profile"]].min():.2f} to {big[:, AT["profile"]].max():.2f}', abs(c.mean() - .5) < .01 and len(np.unique(big[:, 0])) == 5)
    one = lambda *q: look(X[:1], hole[:1], row(*q), k6[:1], torch)[0]; y = one(None, 2); say('a shift by 2: layer 5 shows layer 7, layer 15 shows the mirrored 15', torch.equal(y[5], X[0, 7]) and torch.equal(y[14], X[0, 16]) and torch.equal(y[15], X[0, 15]) and torch.equal(y[16], X[0, 14]))
    pr = lambda a: a.mean((1, 2)); wd = lambda a: (lambda on: 1 + sum(int(on[8:8 + i + 1].all()) + int(on[8 - i:9].all()) for i in range(1, 9)))(pr(a) > (pr(a).max() + pr(a).min()) / 2); o = one('stretch', 0, .62); w0, w1 = wd(X[0]), wd(o); say(f'a sheet .62 times as thick is seen in {w1} layers instead of {w0}, and the mirrored end brings the next sheet closer, as on 0211', abs(w1 / w0 - .62) < .15 and pr(o)[16] > pr(o)[13])
    r0, r1 = [float((a - pr(a)[:, None, None]).std() / (pr(a).max() - pr(a).min())) for a in (X[0], one('profile', 0, 2.))]; say(f'contrast times 2: texture over contrast {r0:.2f} becomes {r1:.2f}', abs(r1 / r0 - .5) < .01)
    t = {n: float((run(only(d, n)) - X)[far].abs().mean() / X[far].std()) for n in ('shift',) + ON}; say('every change acts by itself: ' + ', '.join(f'{k} {v:.2f}' for k, v in t.items()), all(v > .002 for v in t.values()))
    n_ = one('noise', 0, .1, .6) - X[0]; say(f'noise has the drawn spread ({float(n_.std()):.4f} against .1)', abs(float(n_.std()) / .1 - 1) < .03); y = one('gamma', 0, 1.5, 0); say('gamma keeps mean and spread', abs(float(y.mean() - X[0].mean())) < 1e-4 and abs(float(y.std() / X[0].std()) - 1) < 1e-3)
    hf = lambda a: float((a - F.avg_pool2d(a[None], 3, 1, 1)[0]).std()); b0, b1, b2 = hf(X[0]), hf(one('sharp', 0, 1, 1.5, 0)), hf(one('sharp', 0, 0, 0, 1.5)); say(f'blur takes the finest detail away, sharpening adds to it ({b1 / b0:.2f}, {b2 / b0:.2f})', b1 < .4 * b0 and b2 > 1.3 * b0)
    import real1 as R; V = (X.clamp(-3, 3) * 30 + 120).to(torch.uint8); V[hole[:, None].expand_as(V)] = 0; Lb = torch.randint(0, 2, (6, 128, 128), generator=g, dtype=torch.uint8); Lb[hole] = 255; Lb[1, 41:60, 101:110] = 1; Lb[1, 61:70, 101:110] = 0; Q = torch.from_numpy(np.c_[np.full(6, 120.), np.full(6, 30.), A[:6, 2:5], np.arange(6) % 4, np.arange(6) % 2].astype(np.float32)); x0, y0 = R.finish(V, Lb, Q, torch); x1, y1 = dress(V, Lb, Q, R.finish, torch, p=0.); x2, y2 = dress(V, Lb, Q, R.finish, torch); s = d[:, 0] == 0; hf = R.finish(V, hole.to(torch.uint8), Q, torch)[1] == 1
    say('in the trainer: labels stay as they were, even those on a hole, a crop without a change comes out bit for bit as before', torch.equal(y0, y1) and torch.equal(y0, y2) and (not s.any() or torch.equal(x0[torch.from_numpy(s)], x1[torch.from_numpy(s)]))); say('in the trainer: holes keep their value in every turn and mirror', torch.equal(x2[hf[:, None].expand_as(x2)], x0[hf[:, None].expand_as(x0)]))
    print(f'{sum(ok)} of {len(ok)} PASS'); all(ok) or __import__('sys').exit(1)
if __name__ == '__main__':
    import sys, os; os.environ.setdefault('DEV', 'cpu'); test() if sys.argv[1:] == ['test'] else print(__doc__)
