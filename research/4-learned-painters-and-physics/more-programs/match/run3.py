"""version 3: shape dials N per side, then one factor s per layer so that the mean FINE log ratio in the core equals real's (letter - mean of the three bare spots, smoothed 1-2-1), solved on 60 letters of the fitting half. Paints the same 240 letters, each with the other half's dials.
"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint3 as P
s, tag, N = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); S = Side(s); o = np.load(f'{HERE}/out/ST_{s}.npz')['o']; D = json.load(open(f'{HERE}/out/D2d_{s}.json'))[s]; lf = .5 * np.log(o[:, :, 1])
def scale(sel, Dk, n=60, it=4):
    t = (lf[sel, 0] - lf[sel, 1:4].mean(1)).mean(0); t = np.maximum(np.convolve(np.pad(t, 1, 'edge'), np.array([1, 2, 1]) / 4, 'valid'), 0); I = np.random.default_rng([900050, ord(s)]).permutation(np.flatnonzero(sel))[:n]; C = []; q = np.ones(17)
    for i in I: x = np.moveaxis(S.x(i)[1], 0, -1).astype(np.float32); m = core(S.sd[i]); C.append((x, S.sd[i], m, P.shaped(x, S.sd[i], Dk, N), lf[i, 1]))
    for _ in range(it):
        g = []
        for x, sd, m, Y, l0 in C: y = np.clip(np.rint(x + P.change(x, sd, dict(Dk, s=q), N, Y=Y)), 0, 255); g.append(.5 * np.log(((y - P.G(y, 2.))[m] ** 2).mean(0)) - l0)
        g = np.mean(g, 0); q = np.clip(q * np.clip((t + .01) / (g + .01), .5, 2), 0, 3)
    print(s, 'largest miss before the last step', abs(g - t).max().round(4), 's', q.round(2), flush=True); return q.round(4).tolist()
for f, sel in (('0', ~S.fit), ('1', S.fit), ('all', np.ones(S.n, bool))): D[f]['N'] = N; D[f]['s'] = scale(sel, D[f])
json.dump({s: D}, open(f'{HERE}/out/D{tag}_{s}.json', 'w'), indent=1); I = np.load(f'{HERE}/out/P1s_{s}.npz')['idx']; np.savez(f'{HERE}/out/P{tag}s_{s}.npz', idx=I, X=np.stack([P.paint(S.x(i)[1], S.sd[i], D['0' if S.fit[i] else '1'], N) for i in I])); print('painted')
