"""Diagnostic 0: where does argus3's ink cue live? REAL + untouched blank crops of split A only; input ablations; probe refitted per ablation."""
import sys; sys.path.insert(0, 'LABS/TUNERS/code')
from judge import *; import family as T, time
dev = 'mps'; A3.load(dev, 4); O = f'{ROOT}/data/A'; rec = json.load(open(f'{O}/rec.json'))['rec']; sv = np.load(f'{O}/sv.npy', mmap_mode='r'); ST = np.array([r['st'] for r in rec]); SG = np.array([r['seg'] for r in rec]); fo = folds(SG)
def phase(x, seed, lo=None):   # same random phase for every layer: keeps per-layer power, cross-layer correlation, destroys 2-D pattern
    X = torch.fft.rfft2(x); g = torch.Generator().manual_seed(seed); n = torch.fft.rfft2(torch.randn(x.shape[0], 1, *x.shape[2:], generator=g)).to(x.device); p = n / n.abs().clamp(min=1e-6); p[:, :, 0, 0] = 1; return torch.fft.irfft2(X * p, s=x.shape[-2:])
def bands(x): G = [x] + [T.blur(x, s) for s in T.BSG]; return [G[i] - G[i + 1] for i in range(5)] + [G[5]]
def ab(name, x, i):
    if name == 'none': return x
    if name == 'phase_all': return phase(x, i)
    if name == 'zmean': return x[:, 6:23].mean(1, keepdim=True).expand(-1, 28, -1, -1) + 0
    if name == 'layershuf': p = torch.from_numpy(6 + np.random.default_rng(1).permutation(17)); y = x.clone(); y[:, 6:23] = x[:, p]; return y
    if name == 'zflip': y = x.clone(); y[:, 6:23] = x[:, 6:23].flip(1); return y
    B = bands(x)
    if name.startswith('drop'): return x - sum(B[int(k)] for k in name[4:])
    if name.startswith('phase'): k = [int(c) for c in name[5:]]; s = sum(B[j] for j in k); return x - s + phase(s, i)
    if name.startswith('tex'): a, b = {'texdeep': (6, 11), 'texsurf': (11, 16), 'texair': (16, 23)}[name]; y = x.clone(); y[:, a:b] = B[5][:, a:b]; return y
ABL = ['none', 'drop0', 'drop01', 'drop012', 'drop2', 'drop3', 'drop4', 'drop5', 'phase01', 'phase23', 'phase4', 'phase_all', 'zmean', 'layershuf', 'zflip', 'texdeep', 'texsurf', 'texair']
res = {}; store = {}
for nm in ABL:
    t0 = time.time(); Fp, Fn = [], []
    for i in range(0, len(rec), 16):
        x = torch.from_numpy(np.array(sv[i:i + 16, :2])).to(dev).float()
        Fp.append(a3feat(ab(nm, x[:, 0], i))); Fn.append(a3feat(ab(nm, x[:, 1], i + 7)))
    Fp, Fn = np.concatenate(Fp), np.concatenate(Fn); store[nm + '_p'], store[nm + '_n'] = Fp, Fn; sp, sn = xfit(Fp, Fn, SG, ST, fo); res[nm] = {st: bauc(sp[ST == st], sn[ST == st], SG[ST == st]) for st in BINS}
    print(f'{nm:10s}', {st: res[nm][st] for st in BINS}, round(time.time() - t0), 's', flush=True)
json.dump(res, open(f'{ROOT}/data/DIAG0.json', 'w'), indent=1); np.savez(f'{ROOT}/data/diag0_feats.npz', **store)
