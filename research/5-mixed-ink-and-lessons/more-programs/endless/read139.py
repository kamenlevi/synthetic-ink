"""lab endless read139.py DIR: from the finished files, apart from the maker: how many labelled px (ink crop 1, twin 0) lie where the 1.129 um label map was never read (LABELSCAN_0139 as it is, not shrunk) or on px the public label calls ink (pack1 b0)?"""
import sys, numpy as np
D = sys.argv[1]; z = np.load(D + '/WHAT.npz'); L = np.load('LABS/real3b/LABELSCAN_0139.npz'); R = [0,1,3,4,5,6,7,8,10,11,12,13,14,15,16,17,18,19,20,21,22,25]; W = np.load('LABS/endless/BANK_0139.npz')['wins'].astype(str).tolist(); b = np.load(D + '/b.npy', mmap_mode='r'); p = np.load('DISK/Prizes/freegpu/pack1/b0.npy', mmap_mode='r'); v0 = np.load('DISK/Prizes/freegpu/pack1/v0.npy', mmap_mode='r'); v = np.load(D + '/v.npy', mmap_mode='r'); n = u = k = 0; same = []
M = {w: np.kron(np.unpackbits(L[f'pack1_{r}'], axis=-1)[:64, :64], np.ones((16, 16), np.uint8)).astype(bool) for w, r in zip(W, R)}
for i in range(len(b)):
    w = str(z['win'][i]); y, x = z['yx'][i]; s = (slice(y, y + 256), slice(x, x + 256)); l = np.array(b[i]) != 255; n += l.sum(); u += (l & ~M[w][s]).sum(); k += (l & (np.array(p[R[W.index(w)]][s]) == 1)).sum()
    if i % 40 == 0: same.append((np.array(v0[R[W.index(w)]][(slice(None), *s)])[:, ~l][:, ::50] == np.array(v[i])[:, ~l][:, ::50]).mean())
bw = z['bare']; A = z['area']; print(f'labelled px {n}, on papyrus never read {u} ({100 * u / n:.2f} %), on public ink {k} ({100 * k / n:.2f} %); ground off the labels equal to the scan at the named place: {min(same):.1%} at least')
