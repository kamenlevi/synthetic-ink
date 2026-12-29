"""lab learned3 copies.py: GUARDS.md guard 1, near copies of training letters. Fine pattern (patch - 2 px blur, layers 8-12, layer means inside the stroke removed) of a patch against every clear training letter of the side from ANOTHER place: best correlation over all shifts up to 8 px, on at least 300 shared stroke px.
arm SIDE ARM N [FILE] -> big/CP_<side>_<arm>.npy      ARM: bare | real | full | half | anything with FILE (npz with idx, X uint8 (n, 17, 128, 128))
  full, half = the CONTROL: a random training letter's own fine pattern laid on the host inside the stroke, moved by up to 6 px; full replaces the host's, half = the two mixed (each x .707)
read SIDE ARM [ARM ...]: line = highest 1 % of bare spots; control first. k 913000"""
import sys, os, time
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, torch, cv2; torch.set_num_threads(1); cv2.setNumThreads(1); B = 'LABS/learned3/big'; FB = 'LABS/fine/big'; S0, c, SH, R = 96, slice(16, 112), 8, 300
def fine(p, m):
    """p (17, 128, 128), m (96, 96) stroke -> (5, 96, 96), 0 outside the stroke"""
    x = np.moveaxis(p[8:13], 0, -1).astype(np.float32); f = (x - cv2.GaussianBlur(x, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101))[c, c]; f = (f - f[m].mean(0)) * m[..., None]; return np.moveaxis(f, -1, 0)
def ft(a): return torch.fft.rfft2(torch.from_numpy(a), s=(128, 128))
class Bank:
    """all training letters of the side, their transforms kept in half precision to stay small"""
    def __init__(s, side):
        M = np.load(f'{FB}/FM_clear{side}.npz'); s.place = M['place'].astype(str); s.m = (M['sd'] <= -2)[:, c, c]; s.A = np.load(f'{FB}/F_clear{side}.npy', mmap_mode='r'); n = len(s.place); s.F, s.E, s.M = [], [], []
        for i in range(0, n, 32): f = np.stack([fine(s.A[j, 0], s.m[j]) for j in range(i, min(i + 32, n))]); s.F.append(ft(f)); s.E.append(ft((f * f).sum(1))); s.M.append(ft(s.m[i:i + 32].astype(np.float32)))
    def best(s, f, m, place):
        """highest correlation with any letter of another place, any shift"""
        Ff, Fe, Fm = ft(f), ft((f * f).sum(0)), ft(m.astype(np.float32)); o = []; ix = np.r_[0:SH + 1, 128 - SH:128]; cut = lambda q: torch.fft.irfft2(q, s=(128, 128))[:, ix][:, :, ix]
        for G, E, M in zip(s.F, s.E, s.M): num = cut((Ff[None] * G.conj()).sum(1)); a = cut(Fe[None] * M.conj()); b = cut(Fm[None] * E.conj()); n = cut(Fm[None] * M.conj()); q = num / torch.sqrt((a * b).clamp(min=1e-3)); q[n < R] = -1; o.append(q.amax((1, 2)))
        o = torch.cat(o).numpy(); o[s.place == place] = -1; return o
if __name__ == '__main__' and sys.argv[1] == 'arm':
    s, arm, N = sys.argv[2], sys.argv[3], int(sys.argv[4]); t0 = time.time(); K = Bank(s); t1 = time.time(); n = len(K.place); g = np.random.default_rng([913000, ord(s)]); J = g.permutation(n); X = None
    if len(sys.argv) > 5: z = np.load(sys.argv[5]); I = z['idx']; X = z['X']; p = {int(i): k for k, i in enumerate(I)}; J = np.array([j for j in J if int(j) in p])
    J = J[:N]; out = []
    for j in J:
        m = K.m[j]
        if m.sum() < R: continue
        host = K.A[j, 1]; h = np.random.default_rng([913100, ord(s), int(j)])
        if arm == 'real': f = fine(K.A[j, 0], m)
        elif arm == 'bare': f = fine(host, m)
        elif arm in ('full', 'half'):
            o = np.flatnonzero(K.place != K.place[j]); i = int(h.choice(o)); a, b = h.integers(-6, 7, 2); q = K.A[i, 0]; x = np.moveaxis(np.array(q[8:13]), 0, -1).astype(np.float32); d = x - cv2.GaussianBlur(x, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101); d = np.roll(d, (a, b), (0, 1)); y = np.moveaxis(np.array(host[8:13]), 0, -1).astype(np.float32); lo = cv2.GaussianBlur(y, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101); e = d if arm == 'full' else .7071 * (d + (y - lo)); w = np.zeros((128, 128, 1), np.float32); w[c, c, 0] = cv2.dilate(m.astype(np.uint8), np.ones((5, 5))); P = np.array(host); P[8:13] = np.clip(np.rint(np.moveaxis(y * (1 - w) + w * (lo + e), -1, 0)), 1, 255); f = fine(P, m)
        else: f = fine(X[p[int(j)]], m)
        r = K.best(f, m, K.place[j]); out.append((j, r.max(), int(r.argmax()), i if arm in ('full', 'half') else -1))
    import resource; np.save(f'{B}/CP_{s}_{arm}.npy', np.array(out)); print(f'{s} {arm}: {len(out)} patches, bank {t1 - t0:.0f} s, {(time.time() - t1) / max(len(out), 1):.2f} s a patch, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
elif __name__ == '__main__':
    s = sys.argv[2]; L = {a: np.load(f'{B}/CP_{s}_{a}.npy') for a in ('bare', 'full', 'half', *sys.argv[3:])}; line = np.quantile(L['bare'][:, 1], .99); print(f'side {s}: line {line:.3f} = highest 1 % of {len(L["bare"])} bare spots (their middle {np.median(L["bare"][:, 1]):.3f})')
    for a, v in L.items(): print(f'  {a:8s} {len(v):4d} | middle {np.median(v[:, 1]):.3f}, largest {v[:, 1].max():.3f} | above the line {(v[:, 1] > line).mean():.3f}' + (f' | points at the very letter that was copied {(v[:, 2] == v[:, 3]).mean():.2f}' if v[0, 3] >= 0 else ''))
    ok = (L['full'][:, 1] > line).mean() >= .9 and (L['half'][:, 1] > line).mean() >= .8; print('  CONTROL', 'PASSES' if ok else 'FAILS: NO WORD')
