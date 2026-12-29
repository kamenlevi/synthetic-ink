"""DR2b = DR2 (drand2.py bbca717c) with ONE change: the edge offset er is capped at .74 tw. Above .75 tw family2.taper is > 0 everywhere, so 9.9 % of DR2 draws edited the whole crop. All other draws are byte-identical to DR2.
DR2: domain-randomised ink as a SIGN PAIR (no judge tunes it). Built on drand.py's ranges and family2 (6eff92af), unchanged.
1. D = the DR1 edit of the crop (wide random physical ranges; drand.theta + family2.apply, no dither).
2. f = a smooth random 'ink density' over the letter, independent of D: Gaussian noise of sigma 6-14 px (per crop), zero mean over the mask, scaled to unit rms there, clipped at +-2.5.
3. ink  = x + |f| D;  null = x + f D. Both are rounded the same way (the same integer size at every voxel), so the two arms have IDENTICAL change sizes everywhere and differ only in sign.
Where f changes sign the edit is zero, so the null has no seams (DR1's block null failed on them). The null keeps the letter's place, depth range, patchiness and size of change; what it loses is a consistent direction."""
import sys; sys.path.insert(0, 'LABS/TUNERS/code')
import numpy as np, torch, zlib, family2 as T, drand as Q; from scipy import ndimage as ndi
def make(x, tv, st, seed, dev='cpu'):
    """x (N, 28, S, S) uint8, tv (N, S, S) 0..255 -> dict(ink, null) uint8"""
    th = Q.theta(len(x), st, seed); th[:, Q.N_['er']] = np.minimum(th[:, Q.N_['er']], .74 * th[:, Q.N_['tw']]); X = torch.from_numpy(np.array(x)).to(dev).float(); y = T.apply(T.prep(X), torch.from_numpy(tv).to(dev), torch.from_numpy(th).float().to(dev), zlib.crc32(f'f|{seed}'.encode()) % 2 ** 31, dither=False); D = (y - X).cpu().numpy(); g = np.random.default_rng(zlib.crc32(f'DR2|{st}|{seed}'.encode())); F = np.zeros(tv.shape, 'f4')
    for i in range(len(x)):
        m = tv[i] >= 128; f = ndi.gaussian_filter(g.standard_normal(m.shape), g.uniform(6, 14)); f = f - f[m].mean() if m.any() else f; F[i] = np.clip(f / max(np.sqrt((f[m] ** 2).mean()) if m.any() else f.std(), 1e-9), -2.5, 2.5)
    A = np.abs(F)[:, None] * D; mag = np.floor(np.abs(A) + g.random(A.shape)).astype('i2'); sg = np.sign(A).astype('i2'); s2 = sg * np.where(F >= 0, 1, -1)[:, None].astype('i2'); xi = x.astype('i2'); mag = np.minimum(mag, np.minimum(xi, 255 - xi))     # never clips, so both arms keep the same size
    return dict(ink=(xi + sg * mag).astype('u1'), null=(xi + s2 * mag).astype('u1'))
