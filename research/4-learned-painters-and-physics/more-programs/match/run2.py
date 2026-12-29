""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint2 as P; from read_clear import Boot
s = sys.argv[1]; S = Side(s); o = np.load(f'{HERE}/out/ST_{s}.npz')['o']; D = json.load(open(f'{HERE}/out/D2_{s}.json'))[s]; wb = np.array([P.weight(S.sd[i])[core(S.sd[i])].mean() for i in range(S.n)])
def bright(sel):
    v = o[sel, 0, 0] - o[sel, 1:4, 0].mean(1); B = Boot(S.place[sel]); q = np.array([B(v[:, l]) for l in range(17)]); m = q[:, 0]; se = (q[:, 2] - q[:, 1]) / 3.92; k = np.array([1, 2, 1]) / 4; m = np.convolve(np.pad(m, 1, 'edge'), k, 'valid'); m = m * m * m / (m * m + se * se); return (m / wb[sel].mean()).round(3).tolist()
D['0']['d'], D['1']['d'], D['all']['d'] = bright(~S.fit), bright(S.fit), bright(np.ones(S.n, bool)); json.dump({s: D}, open(f'{HERE}/out/D2d_{s}.json', 'w'), indent=1); print(s, 'd all', D['all']['d'])
I = np.load(f'{HERE}/out/P1s_{s}.npz')['idx']; np.savez(f'{HERE}/out/P2s_{s}.npz', idx=I, X=np.stack([P.paint(S.x(i)[1], S.sd[i], D['0' if S.fit[i] else '1']) for i in I]))
