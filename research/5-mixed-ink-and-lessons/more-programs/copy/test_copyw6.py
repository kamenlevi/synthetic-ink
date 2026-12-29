"""test_copyw.py PART (lab copy): made-up weights and crops, tiny net, processor. Every part has a planted fault that must be seen.
  same    without switches: four updates end bit for bit as trainw.py's        switch   each switch does what its line says        resume   stopped and taken up with all switches on: the same bit for bit"""
import os, sys, copy; os.environ['OMP_NUM_THREADS'] = '1'; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, trainw_69e7 as A, copyw_v6 as B; torch.set_num_threads(1); ok = []
C = dict(w=(8, 8, 16, 16, 24), n=(1,) * 5, d=(1,) * 4); A.RIM = B.RIM = 8; P = 48
def tell(t, c): ok.append(bool(c)); print('PASS' if c else 'FAIL', t, flush=True)
def food(s, n=16): r = np.random.default_rng(s); y = np.kron(r.choice([0, 1, 255], (n, 4, 4), p=[.5, .2, .3]), np.ones((8, 8))).astype(np.uint8); return r.integers(40, 200, (n, 16, P, P)).astype(np.uint8), y, np.where((y == 0) & (r.random(y.shape) < .3), 4., 1.).astype(np.float32)
how = lambda M, **k: dict(M.RULE, **{**dict(updates=8, peak=1e-3, bits='f32', warm=3), **k}); S = A.made(3, C)
NORMS = [k[:-7] for k, q in A.shapes(C).items() if len(q) == 1 and k.endswith('.weight')]
STAT = {k: np.stack([np.zeros(np.gcd(32, len(S[k + '.weight']))), np.full(np.gcd(32, len(S[k + '.weight'])), .7)]).astype(np.float32) for k in NORMS}
def learn(M, n=3, start=S, **k): N = M.Grower(start, how(M, **k), ['cpu'], C, *([STAT] if M is B else [])); L = [N.update(food(i)) for i in range(n)]; return N, L
gap = lambda a, b: max(float((a.S[k] - b.S[k]).abs().max()) for k in a.S)
def same():
    a, la = learn(A); b, lb = learn(B); tell(f'no switch: weights apart {gap(a, b)}, losses equal', gap(a, b) == 0 and la == lb); c, _ = learn(B, dice=.4); tell('   planted fault: another share of the overlap: seen', gap(a, c) > 0)
def switch():
    a, la = learn(B); h, _ = learn(B, hold=2); off = [k for k in S if k.startswith(('stem', 'enc.0', 'enc.1', 'down.0', 'down.1'))]; tell('hold=2: the front is untouched, all else moves', all(torch.equal(h.S[k], S[k]) for k in off) and all(not torch.equal(h.S[k], S[k]) for k in S if k not in off) and h.off == set(off)); tell('   planted fault: without hold the front moves', all(not torch.equal(a.S[k], S[k]) for k in off))
    K = B.kernels(S, torch.float32, 'cpu'); Z = B.Grower(S, how(B, hold=2), ['cpu'], C); G = {k: torch.zeros_like(v) for k, v in S.items()}; H_ = {k: torch.zeros_like(v) for k, v in S.items()}; o = [None] * 4; Z.pull('cpu', food(1), [0], G, o); B.Grower(S, how(B), ['cpu'], C).pull('cpu', food(1), [0], H_, o); tell('and what still learns gets the same pull as before', all(torch.allclose(G[k], H_[k], rtol=1e-5, atol=1e-8) for k in S if k not in off))
    g, _ = learn(B, front=2); on = [k for k in S if S[k].dim() < 5 or k in off]; tell('front=2: the front, all norms and the layer weights move, no deep filter does', all(not torch.equal(g.S[k], S[k]) for k in on) and all(torch.equal(g.S[k], S[k]) for k in S if k not in on))
    d, ld = learn(B, 1, depth='px'); tell('depth=px: the same first loss, and the new filter learns', abs(ld[0][0] - la[0][0]) < 1e-6 and float(d.S['depthpx.weight'].abs().max()) > 0)
    x = torch.rand(1, 16, P, P); f = B.Grower(S, how(B, norm='fixed'), ['cpu'], C, STAT); fix = f.share(5, 'cpu'); K = B.kernels(S, torch.float32, 'cpu', grad=False); x2 = x.clone(); x2[..., :4] = 0; far = lambda q: float((B.net(x, K, C, q) - B.net(x2, K, C, q))[..., -1].abs().max()); u, v = far(None), far((1., fix[1])); q1, q2 = B.net(x, K, C, (1., fix[1])), B.net(x, K, C, (1 - 1e-12, fix[1])); tell(f'fixed: the short way equals the long way ({float((q1 - q2).abs().max()):.1e})', float((q1 - q2).abs().max()) < 1e-4); tell('   planted fault: other spreads give other answers', float((B.net(x, K, C, (1., {k: (a, b * 2) for k, (a, b) in fix[1].items()})) - q1).abs().max()) > 1e-3)
    e = copy.deepcopy(STAT); w = [B.Grower(S, how(B, norm='fixed', over=4), ['cpu'], C, e).share(k, 'cpu')[0] for k in (0, 2, 4, 9)]; tell(f'over=4 slides {w}', w == [0., .5, 1., 1.])
    r = B.Grower(S, how(B, fall='root', warm=4), ['cpu'], C); w = [r.rate(k) / 1e-3 for k in (0, 3, 15, 63)]; tell(f'fall=root {w}', np.allclose(w, [.25, 1, .5, .25]))
def resume():
    k = dict(norm='fixed', over=3, hold=1, depth='px', dice=.2, fall='root'); a, _ = learn(B, 5, **k); b, _ = learn(B, 2, **k); Q, n = b.state(); Q = {q: v.clone() for q, v in Q.items()}; c = B.Grower(S, how(B, **k), ['cpu'], C, STAT); c.take(Q, n); [c.update(food(i)) for i in range(2, 5)]; tell(f'all switches on, stopped after 2 of 5: apart {gap(a, c)}', gap(a, c) == 0); c = B.Grower(S, how(B, **k), ['cpu'], C, STAT); c.take(Q, dict(n, k=0)); [c.update(food(i)) for i in range(2, 5)]; tell('   planted fault: the counter forgotten: seen', gap(a, c) > 0)
for p in sys.argv[1:] or ('same', 'switch', 'resume'): globals()[p]()
print('TEST', sum(ok), 'of', len(ok))
