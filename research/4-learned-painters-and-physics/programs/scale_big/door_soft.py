"""door_soft.py (lab scale-BIG), rule the test page: door_real.py d017ffd0 with strokes as SOFT as a scan would make them; only 8 reference crops, links 12. A drawn stroke with edges sharper than the scanner can record lies where papyrus has no pattern at all, and a full grain step would shine there for the wrong reason
how well do the big reader's two grain steps work on REAL bare papyrus of 0139 with as few reference crops as a reader really gets? No letter, no training.
door_soft.py test shared | own | door_soft.py run (~2 GB, 1 core)"""
import sys, time, resource, numpy as np, torch, big2 as big, big4, big5; torch.set_num_threads(1); L, S = 17, 128; T0 = time.time()
yy, xx = torch.meshgrid(torch.arange(S) - 63.5, torch.arange(S) - 63.5, indexing='ij'); prof = torch.zeros(L); prof[5:8] = 1; prof[[4, 8]] = .5
STR = torch.stack([prof[:, None, None] * torch.sigmoid((w - a.abs()) / 1.5) * torch.sigmoid((40 - b.abs()) / 1.5) for w in (4., 10., 20.) for a, b in ((xx, yy), (yy, xx))])
def soften(U, s):
    """the same blur in depth and in the page (all three axes are 9.36 um steps); outside the 17 layers there is no ink"""
    if not s: return U
    d = torch.arange(-int(4 * s) - 1, int(4 * s) + 2); k = torch.exp(-.5 * (d / s) ** 2); k /= k.sum(); f = torch.nn.functional.conv3d; p = len(k) // 2; U = U[:, None]; return f(f(f(U, k.view(1, 1, -1, 1, 1), padding=(p, 0, 0)), k.view(1, 1, 1, -1, 1), padding=(0, p, 0)), k.view(1, 1, 1, 1, -1), padding=(0, 0, p))[:, 0]
BLUR = (0., 1., 2., 3.); STR = torch.cat([soften(STR, s) for s in BLUR])          # 6 strokes: 8 / 20 / 40 px wide, upright and lying
SAFE = big4.Big4(**big.SIZES['B_small']).door; STEPS = ('layers only', 'layers, then page (now)', 'full, links 12')
def templates(R):
    """R (K,17,128,128) references -> {step: strokes after the step (6,17,128,128)}: the reader's weights for these strokes"""
    m, W, ks = SAFE.study(R[None]); U = torch.einsum('ij,sjyx->siyx', W[0], STR); back = lambda t: torch.einsum('ij,siyx->sjyx', W[0], t); o = {'layers only': back(U)}; k = ks[0][0][0]
    o[STEPS[1]] = back(torch.nn.functional.conv2d(torch.nn.functional.pad(U.reshape(-1, 1, S, S), [3] * 4, mode='reflect'), k[None, None]).view_as(U)); Z = torch.einsum('ij,kjyx->ikyx', W[0], R - R.mean((0, 2, 3))[None, :, None, None])[None]
    for lag in (12,): q = big5.full_study(Z, lag, 24, (.1,))[0]; o[f'full, links {lag}'] = back(big5.full_filt(U.transpose(0, 1)[None], q)[0].transpose(0, 1)); MIXES.setdefault((len(R) if len(R) < 9 else 'all', lag), []).append(big5.full_study.mix[0])
    return o
MIXES = {}
def measure(X, place, half, sets=4, Ks=(8,)):
    """X (N,4,17,128,128) callable by index -> prints; X[i] = the four quarters of spot i, minus its window's layer means"""
    N = len(place); up = np.unique(place); rng = np.random.default_rng(893975); A = {}          # (K, step) -> [(test spots, answers (n,4,6), gains (6))]
    for h in (0, 1):
        fit = np.nonzero(half != h)[0]; tst = np.nonzero(half == h)[0]; TX = [X(i) for i in tst]
        for K in Ks:
            for r in range(1 if K == 'all' else sets):
                if K == 'all': R = torch.cat([X(i)[:1] for i in fit])          # one quarter of each spot
                else: pl = rng.permutation(np.unique(place[fit]))[:K]; R = torch.stack([X(int(rng.choice(fit[place[fit] == p])))[rng.integers(4)] for p in pl])
                for s, w in templates(R).items(): A.setdefault((K, s), []).append((tst, torch.stack([torch.einsum('syxl,qyxl->qs', w.permute(0, 2, 3, 1), x.permute(0, 2, 3, 1)) for x in TX]).numpy(), (w * STR).sum((1, 2, 3)).numpy()))
        print('half', h, 'done', round(time.time() - T0), 's, peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20, flush=True)
    cnt = np.concatenate([np.ones((1, len(up))), np.random.default_rng(893976).multinomial(len(up), np.ones(len(up)) / len(up), 1000)]); ix = np.searchsorted(up, place); V = {}
    for k, ls in A.items(): V[k] = np.mean([[(g / np.sqrt((c[ix[t]][:, None, None] * a ** 2).sum((0, 1)) / max(c[ix[t]].sum() * 4, 1))) for t, a, g in ls] for c in cnt], 1).reshape(len(cnt), len(BLUR), 3, 2).mean(3)          # stand-out by stroke width, mean over reference sets
    print('stand-out of a known stroke, 8 / 20 / 40 px wide, against layers only; and full / now, mean of the widths')
    for n, s in enumerate(BLUR):
        b = V[8, STEPS[0]][:, n]; f = lambda q: f'{q[0]:.2f} [{np.percentile(q[1:], 2.5):.2f}, {np.percentile(q[1:], 97.5):.2f}]'; print(f'  stroke blurred by {s:.0f} px:', *(f"{st}: " + ' '.join(f((V[8, st][:, n] / b)[:, i]) for i in range(3)) + ' |' for st in STEPS[1:]), 'FULL / NOW', f((V[8, STEPS[2]][:, n] / V[8, STEPS[1]][:, n]).mean(1)))
    print('share of the simple description the papyrus chose:', {k: round(float(np.mean(v)), 2) for k, v in MIXES.items()}); return V
def test():
    F = torch.nn.functional; g = torch.Generator().manual_seed(1); bl = torch.exp(-.5 * (torch.arange(-16, 17) / 6.) ** 2); bl /= bl.pow(2).sum().sqrt(); blur = lambda e: torch.cat([F.conv2d(F.conv2d(q, bl.view(1, 1, 1, -1)), bl.view(1, 1, -1, 1)) for q in e.split(4)])          # in two passes, 4 at a time: little memory
    def mk(shared): c = blur(torch.randn(4 if shared else 68, 1, S + 32, S + 32, generator=g)).view(4, -1, S, S); return c + F.conv2d(torch.randn(68, 1, S + 2, S + 2, generator=g), torch.ones(1, 1, 3, 3) / 3).view(4, 17, S, S)
    ok = []
    for shared in [sys.argv[2] == 'shared']:
        X = [mk(shared) for _ in range(24)]; pl = np.arange(24); V = measure(lambda i: X[i], pl, pl % 2, 1, (8,)); r = float(V[8, STEPS[2]][0, 0].mean() / V[8, STEPS[1]][0, 0].mean()); ok.append(r > 1.1 if shared else .93 < r < 1.07); print('coarse unevenness', 'shared by all layers: the full step must win' if shared else 'own to each layer: the two steps must be equal', round(r, 2), flush=True)
    print('PASS' if all(ok) else 'FAIL', ok)
def run():
    import view; o, sv = view.spots(); sg = sorted({q['seg'] for q in o}); np.random.default_rng(893972).shuffle(sg); h0 = set(sg[::2]); q_ = lambda t: torch.stack([t[:, a:a + S, b:b + S] for a in (0, S) for b in (0, S)])
    X = lambda i: q_(torch.from_numpy(np.asarray(sv[o[i]['i'], :, o[i]['y']:o[i]['y'] + 256, o[i]['x']:o[i]['x'] + 256]).astype(np.float32) - o[i]['m'])); pl = np.array([q['seg'] for q in o]); print('0139, training half of cell 0B:', len(o), 'bare spots,', len(sg), 'places', flush=True); measure(X, pl, np.array([0 if q['seg'] in h0 else 1 for q in o]))
if __name__ == '__main__': test() if sys.argv[1] == 'test' else run() if sys.argv[1] == 'run' else None
