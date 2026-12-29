"""lab learned4 critic.py: WHERE does the painter fall short? No reader. FILED BEFORE ITS NUMBERS, 22 Dec 09:0x. Prints only, no gate and no word for the reading.
The painter refills REAL strokes in their own place (switch on ink) and far bare spots (switch on bare): same papyrus round it, same outline, same seams. A small network of our own then has to tell the refill from the original, trained on three quarters of the teaching places, tested on the last quarter, four times round, so every letter is judged by a critic that never saw its place. Letters: teaching half only (side B, half 1); the painted half and its unread letters are not touched.
  AUC .5 = the critic finds nothing wrong; near 1 = the paint can be told at a glance. Ink refill, bare refill and the linear painter alone stand side by side: ink much worse than bare = the INK is wrong; both alike = the PAPYRUS is.
Controls: original against the same original plus a trace of noise a thousandth of the papyrus' spread (.5), and originals whose fine pattern was made 8 % weaker (must be found, else the critic is too weak to say anything).
"""
import sys, os, time, glob; AV = sys.argv[1:]; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2, gen4c as G, paint4c as P; torch.set_num_threads(1); NL = 160
def stock(): pl, X, D, get = G.store('B', '0'); J = np.sort(np.random.default_rng(972217).permutation(len(pl))[:NL]); return pl, get, J, D
def fill(part, of, steps=30):
    pl, get, J, D = stock(); J = J[int(part)::int(of)]; M = P.net(); N = dict(ink=(M, 0, 1.), bare=(M, 2, 0.), lin=(P.alone(M), 0, 1.), lin_t=(P.alone(M), 2, 0.)); O = {k: [] for k in N}; t = time.time()
    for k in range(0, len(J), 4):
        j = J[k:k + 4]; R, K = (torch.from_numpy(v) for v in G.region(D[j]))
        for n, (net, a, w) in N.items(): x = torch.from_numpy(np.stack([get(i, a)[0] for i in j])); z = torch.stack([torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(972218 + int(i))) for i in j]); O[n].append(np.clip(np.rint(P.fill(net, x, R, K, torch.full((len(j),), w), z, int(steps), 'two').numpy() * G.SD + G.MU), 1, 255).astype(np.uint8))
    np.savez(f'{L4}/big/CRIT_{part}.npz', idx=J, **{k: np.concatenate(v) for k, v in O.items()}); print(len(J), 'letters refilled', f'{time.time() - t:.0f} s')
class Critic(nn.Module):
    def __init__(s, w=(24, 32, 48)): super().__init__(); s.a, s.b, s.c = nn.Conv2d(18, w[0], 3, padding=1), nn.Conv2d(w[0], w[1], 3, padding=1), nn.Conv2d(w[1], w[2], 3, padding=1); s.n = nn.ModuleList(nn.GroupNorm(8, q) for q in w); s.o = nn.Linear(2 * w[2], 1)
    def forward(s, x, K): h = torch.cat([x, K[:, None]], 1); h = F.avg_pool2d(F.silu(s.n[0](s.a(h))), 2); h = F.avg_pool2d(F.silu(s.n[1](s.b(h))), 2); h = F.silu(s.n[2](s.c(h))); m = F.avg_pool2d(K[:, None], 4); q = lambda v: (v * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1e-3); return s.o(torch.cat([q(h), q(h * h).clamp(min=1e-6).sqrt()], 1))[:, 0]
def race(A, B, K, pl, epochs=24, seed=0, tag=''):
    """A originals, B refills (n, 17, 96, 96) in the painter's units -> AUC over places never seen"""
    u = np.random.default_rng(972219 + seed).permutation(np.unique(pl)); s = np.zeros((2, len(A))); A, B, K = (torch.from_numpy(np.asarray(v, np.float32)) for v in (A, B, K)); g = np.random.default_rng(seed)
    for f in range(4):
        te = np.isin(pl, u[f::4]); tr = np.flatnonzero(~te); torch.manual_seed(seed * 10 + f); M = Critic(); n = epochs * (len(tr) // 8); o = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); h = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, total_steps=n, pct_start=.2)
        for _ in range(n):
            j = g.choice(tr, 8, False); x = torch.cat([A[j], B[j]]); k = torch.cat([K[j], K[j]]); d = [q for q in (2, 3) if g.random() < .5]; x, k = (x.flip(d), k.flip([q - 1 for q in d])) if d else (x, k); l = F.binary_cross_entropy_with_logits(M(x, k), torch.cat([torch.zeros(8), torch.ones(8)])); o.zero_grad(); l.backward(); o.step(); h.step()
        M.eval(); i = np.flatnonzero(te)
        with torch.no_grad(): s[0, i], s[1, i] = M(A[i], K[i]).numpy(), M(B[i], K[i]).numpy()
    hit = (s[1] > s[0]) * 1.; w = np.unique(pl); I = [np.flatnonzero(pl == p) for p in w]; r = np.random.default_rng(1); b = [hit[np.concatenate([I[k] for k in r.integers(0, len(w), len(w))])].mean() for _ in range(1000)]; print(f'{tag:8s} refill told from its own original in {hit.mean():.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}] of {len(hit)} pairs, {len(w)} places', flush=True); return hit.mean()
def weaker(x, f=.92): m = np.stack([[cv2.GaussianBlur(l, (0, 0), 2.) for l in v] for v in x]); return m + f * (x - m)
def judge(what):
    t = time.time(); pl, get, J, D = stock(); a = 0 if what in ('ink', 'lin', 'weak', 'null') else 2; A = np.stack([get(i, a)[0] for i in J]); K = G.region(D[J])[1]; R = G.region(D[J])[0][:, None]
    if what == 'weak': B = np.where(R > 0, weaker(A), A)
    elif what == 'null': B = A + np.random.default_rng(4).normal(0, 1e-3, A.shape).astype(np.float32)
    else: Z = [np.load(f) for f in sorted(glob.glob(f'{L4}/big/CRIT_*.npz'))]; ix = np.concatenate([z['idx'] for z in Z]); X = np.concatenate([z[what] for z in Z]); o = np.argsort(ix); assert np.array_equal(ix[o], J); B = (X[o].astype(np.float32) - G.MU) / G.SD
    race(A, B, K, pl[J], tag=what); print(f'{time.time() - t:.0f} s')
def test():
    g = np.random.default_rng(0); mk = lambda n: np.stack([cv2.GaussianBlur(g.standard_normal((96, 96)).astype(np.float32), (0, 0), 1.2) * 2.5 for _ in range(17 * n)]).reshape(n, 17, 96, 96); n = 40; A = mk(n); K = np.zeros((n, 96, 96), np.float32); K[:, 30:66, 30:66] = 1; pl = np.arange(n) // 2; a = race(A, np.where(K[:, None] > 0, mk(n), A), K, pl, 8, tag='same'); b = race(A, np.where(K[:, None] > 0, weaker(A, .8), A), K, pl, 8, tag='weaker'); print('PASS' if a < .72 and b > .85 else 'FAIL', 'fresh grain of the same kind is not found, 20 % weaker grain is')
if __name__ == '__main__': dict(fill=lambda: fill(*AV[1:]), judge=lambda: judge(AV[1]), test=test)[AV[0]]()
