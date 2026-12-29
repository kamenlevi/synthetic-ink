"""st0211.py: numbers of 0211's BARE papyrus, by the judge's line 2026-12-23 17:29:48 (the test rules's ground: class 1, below 3,900, 160 voxels clear of the 27 fields). Opens x.npy, y.npy of lab ink0211's ground crops and lab grow's GROUND.npz (allow); no stroke, no map. Prints numbers only. Two halves by piece."""
import sys, time; sys.path.insert(0, '.'); import dress as D, own as O, numpy as np
G = 'DISK/Prizes/READERWORK11/INK0211_ground'; GR = 'DISK/Prizes/OURREADER_W/MOVED/GROUND.npz'
class Crop:
    def __init__(s, x, m): s.x = x; s.open = np.zeros((1024, 1024), bool); s.open[:256, :256] = (x != 0).all(0); s.bare = np.zeros((1024, 1024), bool); s.bare[:256, :256] = m; s.bare4 = O.quarter(s.bare).all((1, 3)); s.open4 = O.quarter(s.open).all((1, 3))
    def cut(s, y, x): return s.x[:, y:y + 64, x:x + 64]
if __name__ == '__main__':
    t = time.time(); x, y = np.load(f'{G}/x.npy', mmap_mode='r'), np.load(f'{G}/y.npy', mmap_mode='r'); z = np.load(GR); A = z['allow']; P = np.array([str(s).split('|')[0] for s in z['src']]); assert x.shape[1:] == (17, 256, 256), x.shape; r = np.random.default_rng(3); u = np.unique(P); h = dict(zip(u, r.permutation(len(u)) % 2)); m = lambda i: np.unpackbits(A[i], axis=1).astype(bool) & (np.asarray(y[i]) == 0)
    for s in (0, 1):
        J = [i for i in r.permutation(len(P)) if h[P[i]] == s]; J = [i for i in J if m(i).mean() > .3][:150]; q = D.stats((Crop(np.array(x[i]), m(i)) for i in J), r, most=4); np.savez(f'out/ST_0211_{"learn judge".split()[s]}.npz', **q); print('0211 bare, half', s, len(J), 'crops on', len({P[i] for i in J}), 'pieces;', len(q['m']), 'patches; tops', q['tops'], 'grey', q['m'].mean(0).round(0), f'{time.time() - t:.0f} s', flush=True)
