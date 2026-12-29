"""lab learned3 ring.py: what did the core-only measures miss? Per letter, arms real | near bare | far 1 | version 9's paint (P11), all on the letter's own outline.
CORE = l3.measures inside the stroke; RING = the same 3 to 14 px outside; STEP = CORE - RING (same patch, so the spot's own level drops out). Then the ridge judge with squares, places left out.
"""
import sys, os, time; av = sys.argv[1:]; sys.argv = ['x']; H3 = 'LABS/learned3'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, f'{H3}/code'); import numpy as np
ARMS = ('real', 'near', 'far', 'paint'); c = slice(8, 120)
if av[0] == 'make':
    import torch, l3; torch.set_num_threads(1); from base import Side, core; import wide; s = av[1]; S = Side(s); P = wide.paper(s); t = time.time(); C, R = [], []
    with torch.no_grad():
        for i in range(S.n):
            X = S.x(i); Y = torch.from_numpy(np.stack([X[0], X[1], X[2], P[i]])[:, :, c, c].astype(np.float32)); sd = S.sd[i][c, c]; m = [core(S.sd[i])[c, c], (sd >= 3) & (sd <= 14)]; a = [l3.measures(Y, torch.from_numpy(k.astype(np.float32)).expand(4, 112, 112)).numpy() for k in m]; C.append(a[0]); R.append(a[1])
    np.savez(f'{H3}/big/RG_{s}.npz', core=np.stack(C), ring=np.stack(R), place=S.place); print(s, S.n, f'{time.time() - t:.0f} s')
else:
    import grain as Q; auc = Q.mine('judge').auc; boot = Q.mine('judge').boot; s = av[1]; Z = np.load(f'{H3}/big/RG_{s}.npz'); C, R, pl = Z['core'], Z['ring'], Z['place']; F = dict(core=C, step=C - R, both=np.concatenate([C, C - R], -1), step_brightness=(C - R)[..., :17], step_bands=(C - R)[..., 17:119])
    for n, f in F.items(): print(f'side {s} {n:16s} {f.shape[-1]:4d} |', ' | '.join(f'{t} %.3f [%.3f, %.3f]' % boot(Q.scores(f[:, a], f[:, b], f[:, 1:3].reshape(-1, f.shape[-1]), pl), pl) for a, b, t in ((1, 0, 'REAL against near bare'), (3, 0, 'REAL against paint'), (2, 1, 'far against near bare'))), flush=True)
    d = (C - R)[..., :17] * 10; g = lambda v: ' '.join('%+5.1f' % x for x in v); print('  brightness step (grey), layers 0-16: real  ', g(np.median(d[:, 0], 0))); print('                                       bare  ', g(np.median(d[:, 1], 0))); print('                                       paint ', g(np.median(d[:, 3], 0))); print('  its letter-to-letter sd: real', g(d[:, 0].std(0)), '\n                           bare', g(d[:, 1].std(0)))
