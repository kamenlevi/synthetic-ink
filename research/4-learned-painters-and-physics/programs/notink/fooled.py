"""lab notink fooled.py (the test page): are argus3 and the readers that may screen 0211 fooled by the OTHER kinds of disturbed bare papyrus? No ink in any arm but the yardstick.

Letters, crops, surroundings, map shift, score, yardstick, control and words are lab seen's: argus2.py dacfefd6 as argus2c.py 86c0f77d changes it (processor, first 50 of the USED side B letters, one crop at a time). New are only the arms: cracks.py d8bafe6b (round 9), disorder.py 0d371904 (round 5), probe.py ec49ee2d (round 4), and two nets with wider meshes made here."""
import sys, os, hashlib, json; SEEN = 'LABS/seen'; ME = 'LABS/notink'; AV = sys.argv[1:]; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
PIN = {'argus2c.py': '86c0f77d21d70a79785350fdf62729af', 'argus2.py': 'dacfefd6c82f126aab19091dd8214a35', 'cracks.py': 'd8bafe6b4f8a9624df2d8880aacba240', 'argus.py': '957db112d78d09808968e493e6203753', 'cuts.py': 'f80eed1b0d63ad41902aac3b08fe1b4d', 'probe.py': 'ec49ee2d331850a3927b0580661a69bc', 'disorder.py': '0d371904a3389caab0883c5afdbce003'}
assert all(md5f(f'{SEEN}/code/{f}') == h for f, h in PIN.items()), 'a pinned file changed'
_c = open(f'{SEEN}/code/argus2c.py').read(); G2 = {'__name__': 'a2c'}; exec(_c[:_c.index('_a = sys.argv[1]')], G2); S2 = G2['S2'].rsplit("if __name__ ==", 1)[0]
def _r(a, b):
    global S2; assert S2.count(a) == 1, a; S2 = S2.replace(a, b)
_r("f'{ROOT}/LOCK_ARGUS2C.txt'", f"'{ME}/LOCK_FOOLED.txt'"); _r("_m('argus2c.py') in t", f"hashlib.md5(open('{ME}/code/fooled.py', 'rb').read()).hexdigest() in t"); _r("f'{ROOT}/out/ARGUS_R2C.npz'", f"'{ME}/out/FOOLED_argus3.npz'")
sys.argv = ['argus2', 'none', 'cpu']; exec(S2)
P9 = {'__name__': 'p9'}; sys.argv = ['x', 'none']; exec(open(f'{SEEN}/code/cracks.py').read().rsplit("if __name__ ==", 1)[0], P9)
F9 = ('half', 'blur7', 'bend4w', 'step15', 'plate15', 'soft15', 'crack5', 'crack10', 'crack20', 'ridge10'); F5 = ('bend4', 'step8'); F4 = ('b0_2x0',); FN = ('net16', 'net32'); Q1, Q2, Q3 = [], [*F9, *F5, *F4, *FN], []
def net(N, g, d, depth):
    """bare papyrus with dark lines 1 px wide along the borders of irregular cells about d px wide, layers 4 to 13, as cracks.py's crack arms but with a wider mesh"""
    n = 128 * 128 // d ** 2; p = g.uniform(0, 128, (n, 2)); GR = P9['GR']; c_ = ((GR[0][..., None] - p[:, 0]) ** 2 + (GR[1][..., None] - p[:, 1]) ** 2).argmin(-1); b = np.zeros((128, 128), np.float32); b[:-1] = c_[:-1] != c_[1:]; b[:, :-1] = np.maximum(b[:, :-1], c_[:, :-1] != c_[:, 1:]); return N - depth * b[..., None] * P9['LW'], b
def arms(S, i, q):
    n9, V9, k, *_ = P9['probes'](S, i, q); D9 = dict(zip(n9, V9)); n5, V5, k5, *_ = P5['probes'](S, i, q); D5 = dict(zip(n5, V5)); n4, V4, k4, *_ = P4['probes'](S, i, q); D4 = dict(zip(n4, V4)); assert all(np.array_equal(D9[a], D5[a]) and np.array_equal(D9[a], D4[a]) for a in BASE) and np.array_equal(k, k5) and np.array_equal(k, k4), 'the codes disagree on the shared arms'
    O = {a: D9[a] for a in BASE}; O.update({a: D9[a] for a in F9}); O.update({a: D5[a] for a in F5}); O.update({a: D4[a] for a in F4}); N = np.moveaxis(S.x(i)[1].astype(np.float32), 0, -1); w = np.interp(S.sd[i], (0, 6), (1, 0)).astype(np.float32)[..., None]
    for a, d in zip(FN, (16, 32)): M, _ = net(N, np.random.default_rng([900090, int(i), d]), d, 20); O[a] = np.moveaxis(np.clip(np.rint(np.where(N == 0, 0, N + w * (M - N))), 0, 255), -1, 0)          # 20 grey deep, as crack20
    return O, k
FAC = 'LABS/first_painters/'; W = {**{f'R2AR_{s}': (f'{FAC}/data/pod_out/r2-ar-{s}/out/T3__R2AR__0B__s{s}.pt', m) for s, m in ((511, '45f512f4a065f72f6575cf5b534bec31'), (512, '3bec8e6a3b434c0b5567d2ee3842839b'), (513, '1c6d6d26196e1ef02946804e1e6e7e50'))}, **json.load(open(f'{ME}/READERS.json'))}
def small(names):
    """the same crops through the painter lab-type small readers, cuts.py's own score() (96 px crops, window scale)"""
    t = open(f'{ME}/LOCK_FOOLED.txt').read(); assert '[the checker]' in t and 'PASS' in t and md5f(f'{ME}/code/fooled.py') in t, 'REFUSED: no PASS on file'
    import torch, time, resource; torch.set_num_threads(1); sys.path.insert(0, f'{FAC}/code/proxy4'); import a3data as A, stem3; cg5, px, a2, run = A.frozen(); stem3.add(px, a2); stem3.full_precision(); M = {}
    for x in names: f, m = W[x]; assert md5f(f) == m, x; assert not os.path.exists(f'{ME}/out/FOOLED_{x}.npz'), 'already run'; n = px.build_net(a2.NETS['HS']); n.load_state_dict(torch.load(f, map_location='cpu')); M[x] = n.eval()
    S = side(); q = tabs(); J = S.J[:NL]; R = {x: [] for x in M}; t0 = time.time()
    for i in J: O, k = arms(S, i, q); V = np.stack(list(O.values())); [R[x].append(score(n, px.smooth, V, list(O), [], S.st[S.win[i]], k, k)[0]) for x, n in M.items()]
    for x in M: np.savez(f'{ME}/out/tmp_{x}.npz', names=np.array(list(O)), r=np.array(R[x], np.float32), place=S.place[J], idx=J); os.replace(f'{ME}/out/tmp_{x}.npz', f'{ME}/out/FOOLED_{x}.npz')
    print('small', list(M), len(J), 'letters', len(O), 'arms', f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def test():
    ok = []; S = side(); q = tabs()
    for i in S.J[:2]:
        O, k = arms(S, i, q); N = S.x(i)[1]; sd = S.sd[i]; far = sd >= 6; D = {a: O[a].astype(np.float32) - N for a in FN}; ok += [('the letter is only in real and own', list(O) == [*BASE, *Q2]), ('nothing beyond 6 px', all((O[a][:, far] == N[:, far]).all() for a in O if a not in ('real', 'far1', 'far2'))), ('nets: only 0 or 20 grey darker inside, layers 4 to 13 only', all(set(np.unique(D[a][4:14][:, (sd <= 0) & (N > 20).all(0)])) <= {-20., 0.} and (D[a][:4] == 0).all() and (D[a][14:] == 0).all() for a in FN))]
        c = [float((D[a][8][k] < 0).mean()) for a in FN]; c8 = float((O['crack20'][8].astype(float) - N[8])[k].__lt__(0).mean()); ok.append((f'the net gets thinner as its mesh gets wider: 8, 16, 32 px', c8 > c[0] > c[1] >= 0)); print('share of the stroke under a line', round(c8, 3), np.round(c, 3)); ok.append(('the same arms twice', all(np.array_equal(a, b) for a, b in zip(arms(S, i, q)[0].values(), O.values()))))
    g = np.random.default_rng(3); n = [*BASE, *Q2]; mk = lambda r: dict(names=np.array(n), r=np.clip(r, 0, 1), place=np.array([f'p{i % 33}' for i in range(50)])); r = g.normal(.5, .05, (50, len(n), 100)); [r.__setitem__((slice(None), n.index(a)), r[:, n.index(a)] + v) for a, v in dict(real=.4, own=.35, crack20=.3, blur7=-.2).items()]; c1, o = read2(mk(r)); ok.append(('planted answers come back', bool(c1) and o['crack20'] == 'LOOKS LIKE INK' and o['blur7'] == 'LOOKS LESS LIKE INK' and o['net32'] == 'NOTHING MUCH')); r[:, n.index('own_t')] -= .3; c2, o = read2(mk(r)); ok.append(('a sinking twin voids every word', not c2 and set(o.values()) == {'NO WORD'}))
    ag = {}; [ag.setdefault(a, []).append(bool(b)) for a, b in ok]; [print('PASS' if all(b) else 'FAIL', a, len(b)) for a, b in ag.items()]; print(len(n), 'arms'); sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test() if AV[0] == 'test' else read2(np.load(f'{ME}/out/FOOLED_{AV[1]}.npz')) if AV[0] == 'read' else small(AV[1].split(',')) if AV[0] == 'small' else go2('cpu', AV[0] == 'argusdry')
