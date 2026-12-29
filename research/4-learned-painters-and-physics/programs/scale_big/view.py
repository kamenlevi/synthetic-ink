"""view.py (lab scale-BIG), the test page: the best linear reader for a faint piece of stroke on real bare papyrus. view.py test (made-up papyrus with a known answer) | view.py list (which windows, no number) | view.py run"""
import os; [os.environ.setdefault(k, '1') for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')]
import sys, json, time, resource, numpy as np, torch; torch.set_num_threads(1)
PK = 'LABS/first_painters/data/cgen5/pack'; SPLIT = 'DISK/prizes_renders/the painter lab/a3main/kit_0B/SPLIT3.json'; OUT = 'LABS/scale_big/out'; L, N, G, LAG = 17, 128, 256, 80; VIEWS = (32, 64, 128); KINDS = ('none', 'depth', 'depth x page', 'full')          # everything on 2 x 2 px averages: N = 256 px spots, views 64 / 128 / 256 px; a 40 px stroke loses nothing
def stroke(up):
    y, x = np.mgrid[:N, :N] - (N - 1) / 2; x, y = (x, y) if up else (y, x); sg = lambda t: 1 / (1 + np.exp(-t / .75)); u = np.zeros(L); u[5:8] = 6; u[[4, 8]] = 3; return torch.tensor(u[:, None, None] * sg(10 - np.abs(x)) * sg(20 - np.abs(y)), dtype=torch.float32)
def links(X):
    """spots (list of (17,256,256) arrays, already minus their window's layer means) -> full cross-spectrum (G, G/2+1, 17, 17), from links up to LAG px"""
    h = torch.hann_window(N, periodic=False); h = h[:, None] * h; P = torch.zeros(L, L, G, G // 2 + 1, dtype=torch.complex64)
    for x in X:
        f = torch.fft.rfft2(torch.as_tensor(np.asarray(x), dtype=torch.float32) * h, s=(G, G))
        for i in range(L): P[i] += f[i] * f.conj()
    acf = torch.fft.irfft2(torch.fft.rfft2(h, s=(G, G)).abs() ** 2, s=(G, G)); d = torch.minimum(torch.arange(G), G - torch.arange(G)).float(); r = torch.sqrt(d[:, None] ** 2 + d ** 2); win = torch.where(r < LAG, .5 + .5 * torch.cos(np.pi * r / LAG), 0.); q = win / acf.clamp(min=acf.max() * 1e-3)
    for i in range(L): P[i] = torch.fft.rfft2(torch.fft.irfft2(P[i] / len(X), s=(G, G)) * q)
    o = torch.empty(G, G // 2 + 1, L, L, dtype=P.dtype)
    for i in range(L): o[:, :, i] = P[i].permute(1, 2, 0)
    return o
def readers(P):
    """the four assumptions as (S, S^-1) on the frequency grid"""
    lo = 1e-3 * P.diagonal(dim1=2, dim2=3).real.mean(); inv = torch.empty_like(P)          # P is overwritten: one copy of each matrix only
    for k in range(0, G, 16): a = P[k:k + 16]; w, v = torch.linalg.eigh((a + a.mH) / 2); w = w.clamp(min=lo); P[k:k + 16] = (v * w[..., None, :]) @ v.mH; inv[k:k + 16] = (v / w[..., None, :]) @ v.mH
    full = P; wt = torch.full((G // 2 + 1,), 2.); wt[0] = wt[-1] = 1; C = sum((full[k].real * wt[:, None, None]).sum(0) for k in range(G)) / G ** 2; Ci = torch.linalg.inv(C); rho = torch.stack([torch.einsum('ij,xji->x', Ci, full[k].real) for k in range(G)]) / L; I = torch.eye(L)
    one = torch.ones_like(rho); return {'none': (I, one, I, one), 'depth': (C, one, Ci, one), 'depth x page': (C, rho, Ci, 1 / rho), 'full': (full, None, inv, None)}
def mul(M, h, f):
    """f (17,G,G/2+1) times a matrix a frequency, or one matrix and a number a frequency"""
    return torch.stack([(M[k] @ f[:, k].T[..., None])[..., 0].T for k in range(G)], 1) if h is None else torch.complex(*[(M @ q.flatten(1)).view_as(q) * h for q in (f.real, f.imag)])
def solve(S, h, Si, hi, s, V, it=150, tol=5e-3):
    """w inside a V x V view with S w = s there (conjugate gradients)"""
    a = (N - V) // 2; cut = lambda t: t[:, :V, :V]; b = s[:, a:a + V, a:a + V]; ap = lambda M, m, t: cut(torch.fft.irfft2(mul(M, m, torch.fft.rfft2(t, s=(G, G))), s=(G, G))); w = torch.zeros_like(b); r = b.clone(); z = ap(Si, hi, r); p = z.clone(); rz = (r * z).sum(); r0 = r.norm()
    for k in range(it):
        q = ap(S, h, p); al = rz / (p * q).sum(); w += al * p; r -= al * q
        if r.norm() < tol * r0: break
        z = ap(Si, hi, r); n = (r * z).sum(); p = z + n / rz * p; rz = n
    return w, float(r.norm() / r0)
def spots():
    st = json.load(open(f'{PK}/STORES.json'))['stores']; J = json.load(open(SPLIT)); ok = set(J['cells']['0B']['train']); comp = J['comp']; sv, T, Pp = (np.load(f'{PK}/{n}_0.npy', mmap_mode='r') for n in ('sv', 't', 'pap')); import cv2; o = []
    for w, (k, i) in sorted(st.items()):
        if k != '0' or w not in ok or w.split('_')[1] != '0139': continue
        t = np.asarray(T[i]); pap = np.unpackbits(np.asarray(Pp[i]), axis=-1).astype(bool); good = (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 24) & pap; I = cv2.integral(good.astype(np.uint8)); r = np.random.default_rng([893970, i]); ys, xs = np.nonzero((I[M2:, M2:] - I[:-M2, M2:] - I[M2:, :-M2] + I[:-M2, :-M2]) == M2 * M2); take = []
        for j in r.permutation(len(ys)):
            if all(abs(ys[j] - y) >= N or abs(xs[j] - x) >= N for y, x in take): take.append((int(ys[j]), int(xs[j])))
            if len(take) == 6: break
        if take: m = np.array([sv[i, l, ::8, ::8][good[::8, ::8]].mean() for l in range(L)], np.float32)[:, None, None]; o += [dict(win=w, scroll=w.split('_')[1], seg=str(comp[w]), i=i, y=y, x=x, m=m) for y, x in take]
    return o, sv
M2 = 2 * N; pool = lambda a: a.reshape(L, N, 2, N, 2).mean((2, 4))
class Cut:
    def __init__(s, o, sv): s.o, s.sv = o, sv
    def __len__(s): return len(s.o)
    def __getitem__(s, k): q = s.o[k]; return pool(np.asarray(s.sv[q['i'], :, q['y']:q['y'] + M2, q['x']:q['x'] + M2]).astype(np.float32)) - q['m']
def study(fit, test, tag, kinds=KINDS, views=VIEWS):
    """-> {(kind, view, up): (answer to the stroke, answers on the test spots)}"""
    R = readers(links([fit[i] for i in range(len(fit))] if isinstance(fit, list) else fit)); W = {}
    for kd in kinds:
        for V in views:
            for up in (0, 1): s = stroke(up); w, e = solve(*R[kd], s, V); a = (N - V) // 2; W[kd, V, up] = (w, float((w * s[:, a:a + V, a:a + V]).sum())); e > .05 and print('not solved', kd, V, up, round(e, 3))
    del R; O = {k: [] for k in W}
    for j in range(len(test)):
        x = torch.as_tensor(test[j])
        for (kd, V, up), (w, g) in W.items(): a = (N - V) // 2; O[kd, V, up].append(float((w * x[:, a:a + V, a:a + V]).sum()))
    print(tag, 'done', round(time.time() - T0), 's, peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20, flush=True); return {k: (W[k][1], np.array(O[k])) for k in W}
T0 = time.time()
def dp(g, a): return g / np.sqrt((a ** 2).mean() + 1e-9)          # spread round zero: a shift of all bare spots counts as error too
def table(D, segs, name, B=1000):
    """D: list of (result of study, segment of each test spot). d' for each kind and view, mean of lying and standing; ratios with segments redrawn"""
    ks = sorted({k[:2] for k in D[0][0]}, key=lambda k: (KINDS.index(k[0]), k[1])); allseg = sorted({s for _, q in D for s in q}); r = np.random.default_rng(893971)
    def val(cnt): return {k: np.mean([np.sqrt(sum(cnt[q].sum() for _, q in D) / sum((cnt[q] * (R[(*k, up)][1] / R[(*k, up)][0]) ** 2).sum() for R, q in D)) for up in (0, 1)]) for k in ks}
    D = [(R, np.array([allseg.index(s) for s in q])) for R, q in D]; one = val(np.ones(len(allseg))); bo = [val(np.bincount(r.integers(0, len(allseg), len(allseg)), minlength=len(allseg)).astype(float)) for _ in range(B)]
    print(f'\n{name}: {sum(len(q) for _, q in D)} bare spots, {len(allseg)} places'); [print(f"  {k[0]:13s} view {2 * k[1]:3d}: d' {one[k]:.2f} [{np.nanpercentile([b[k] for b in bo], 2.5):.2f}, {np.nanpercentile([b[k] for b in bo], 97.5):.2f}]") for k in ks]; return one, bo
def ratio(a, b, name): f = lambda p, q: p / q; x = [f(p[a[1]], q[b[1]]) for p, q in zip(a[0][1], b[0][1])]; print(f'  {name}: x {a[0][0][a[1]] / b[0][0][b[1]]:.3f} [{np.nanpercentile(x, 2.5):.3f}, {np.nanpercentile(x, 97.5):.3f}]', flush=True)
def test():
    """papyrus with known links: layers mixed, fine pattern linked over other layers than the coarse one. The full reader must reach the known best d', the simpler ones less"""
    g = torch.Generator().manual_seed(3); A, B = [torch.eye(L) + .5 * torch.randn(L, L, generator=g) for _ in range(2)]; fy = torch.fft.fftfreq(N * 2)[:, None]; fx = torch.fft.rfftfreq(N * 2); f = torch.sqrt(fy ** 2 + fx ** 2); a, b = torch.exp(-(f / .02) ** 2) * 20, torch.exp(-(f / .2) ** 2) * 4 + .3
    def draw(): e = torch.fft.rfft2(torch.randn(2, L, 2 * N, 2 * N, generator=g)); return torch.fft.irfft2(torch.einsum('ij,jyx->iyx', A.to(e.dtype), e[0]) * a + torch.einsum('ij,jyx->iyx', B.to(e.dtype), e[1]) * b)[:, :N, :N].numpy()
    X, Y = [draw() for _ in range(90)], [draw() for _ in range(60)]; S = (A @ A.T) * a[..., None, None] ** 2 + (B @ B.T) * b[..., None, None] ** 2; s = stroke(1); w, _ = solve(S.to(torch.complex64), None, torch.linalg.inv(S).to(torch.complex64), None, s, 64); best = float((w * s[:, 32:96, 32:96]).sum()) ** .5; R = study(X, Y, 'test', views=(64,)); d = {k[0]: dp(*R[k]) for k in R if k[2] == 1}; print({k: round(float(v), 2) for k, v in d.items()}, 'known best', round(best, 2)); ok = [abs(d['full'] / best - 1) < .12, d['depth x page'] > 1.5 * d['none']]; print('PASS' if all(ok) else 'FAIL', ok); sys.exit(not all(ok))
def run(go=True):
    o, sv = spots(); sg = sorted({q['seg'] for q in o}); np.random.default_rng(893972).shuffle(sg); half = [set(sg[::2]), set(sg[1::2])]; H = [[q for q in o if q['seg'] in h] for h in half]; W = sorted({(q['win'], q['seg'], i) for i in (0, 1) for q in H[i]}); open(f'{OUT}/VIEW_WINDOWS.txt', 'w').write('window\tplace\thalf\n' + ''.join(f'{a}\t{b}\t{c}\n' for a, b, c in W)); print('bare spots', [len(h) for h in H], 'places', [len(h) for h in half], 'windows', len(W), flush=True)
    if min(map(len, half)) < 10 or min(map(len, H)) < 40: print('TOO FEW')
    if not go: return
    own = [(study(Cut(H[i], sv), Cut(H[1 - i], sv), f'half {i} read by the other'), [q['seg'] for q in H[1 - i]]) for i in (0, 1)]; A = table(own, sg, '0139, training half of cell 0B')
    print('\nratios'); ratio((A, ('full', 128)), (A, ('full', 64)), 'view 256 / 128, full'); ratio((A, ('depth x page', 128)), (A, ('depth x page', 64)), 'view 256 / 128, depth x page'); ratio((A, ('full', 64)), (A, ('full', 32)), 'view 128 / 64, full'); ratio((A, ('full', 64)), (A, ('depth x page', 64)), 'full / depth x page, 128'); ratio((A, ('depth x page', 64)), (A, ('depth', 64)), 'depth x page / depth only, 128'); ratio((A, ('depth', 64)), (A, ('none', 64)), 'depth only / none, 128')
if __name__ == '__main__': test() if sys.argv[1] == 'test' else run(sys.argv[1] == 'run')
