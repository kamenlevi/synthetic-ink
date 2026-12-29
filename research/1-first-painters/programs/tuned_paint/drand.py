"""DR1: domain-randomised, UNTUNED synthetic ink (a wide physical range per crop; nothing fitted to a judge). Uses family2 (6eff92af) unchanged.
make(x (N,28,S,S) uint8, tv (N,S,S) mask 0..255, bin, seed, arm) -> uint8 (N,28,S,S), theta.
arm 'ink'  : ranges below, per crop uniform. Faint pattern (edge stacks, split A, exploratory) enters only as a RANGE: surface rise dz (ridge), rough rise dr, finest-band gain above the surface.
arm 'null' : ACTIVE non-ink control = the same crop, seed and effect sizes, but every signed effect gets a random direction per crop (no physical direction left), then scaled so its rms inside the mask equals the ink arm's.
             (v1 scrambled the sign in 8-px blocks; its seams were visible to texture statistics, .87-.95 vs blank, so it was dropped before any use.)
arm 'blank': untouched."""
import sys; sys.path.insert(0, 'LABS/TUNERS/code')
import numpy as np, torch, zlib, family2 as T
N_ = {n: i for i, n in enumerate(T.NAMES)}
BASE = dict(dz=(-.3, 1.2), dr=(0., 1.2), dl=(1.5, 8.), lvd=(-3., 3.), lvs=(-2., 5.), lva=(-1., 5.), rho=(-.15, .2), coh=(-.3, .3), rs=(0., .25), mj=(0., .4), ml=(2., 12.), er=(-1.5, 1.5), tw=(.7, 3.), sc=(1.5, 3.), tp=(-.1, .4), tn=(-.1, .4),
            fa=(0., 7.), fb=(-2., 6.), fr=(-2., 2.5), fw=(.9, 3.), fo=(0., .8), fl=(1.5, 8.), fs=(-.5, .7), fc=(0., .5), g0d=(-.1, .2), g0s=(-.1, .35), g0a=(0., .35), g1d=(-.1, .2), g1s=(-.15, .35), g1a=(-.05, .35),
            g2s=(-.2, .35), g2a=(-.1, .35), g3s=(-.2, .4), g3a=(-.1, .35), g4s=(-.25, .35), g4a=(-.15, .3), g5s=(-.2, .25))
AMP = dict(faint=(.15, .45), mid=(.2, .6), strong=(.3, .75))      # one scale on every signed effect, per crop: faint ink = the same physics, less of it
SC = [n for n in BASE if n[0] in 'gl' and n not in ('ml',) or n in ('dz', 'dr', 'fa', 'fb', 'tp', 'tn', 'rho', 'coh', 'rs', 'mj')]
def theta(n, st, seed):
    r = np.random.default_rng(zlib.crc32(f'DR1|{st}|{seed}'.encode())); t = np.repeat(T.NEUTRAL[None], n, 0); a = r.uniform(*AMP[st], n)
    for k, (lo, hi) in BASE.items(): v = r.uniform(lo, hi, n); t[:, N_[k]] = v * a if k in SC else v
    return np.clip(t, T.LO, T.HI)
def make(x, tv, st, seed, arm='ink', dev='cpu'):
    if arm == 'blank': return x.copy(), None
    th = theta(len(x), st, seed); X = torch.from_numpy(np.array(x)).to(dev).float(); y = T.apply(T.prep(X), torch.from_numpy(tv).to(dev), torch.from_numpy(th).float().to(dev), zlib.crc32(f'f|{seed}'.encode()) % 2 ** 31)
    if arm == 'null':
        g = np.random.default_rng(zlib.crc32(f'n|{st}|{seed}'.encode())); t2 = th.copy()
        for k in SC: j = N_[k]; t2[:, j] = np.clip(T.NEUTRAL[j] + (th[:, j] - T.NEUTRAL[j]) * g.choice([-1., 1.], len(x)), T.LO[j], T.HI[j])
        P = T.prep(X); tv_ = torch.from_numpy(tv).to(dev); t2_ = torch.from_numpy(t2).float().to(dev); m = (tv_ >= 128)[:, None].float(); rm = lambda q: (((q - X)[:, 6:22] ** 2 * m).sum((1, 2, 3)) / (16 * m.sum((1, 2, 3)))).sqrt(); r0 = rm(y); s = torch.ones(len(x), device=dev); sd = zlib.crc32(f'f|{seed}'.encode()) % 2 ** 31
        for _ in range(4): z = T.apply(P, tv_, t2_, sd, strength=s.view(-1, 1, 1)); s = (s * r0 / rm(z).clamp(min=.3)).clamp(.1, 4.)
        y = T.apply(P, tv_, t2_, sd, strength=s.view(-1, 1, 1)); th = t2
    return y.round().byte().cpu().numpy(), th
