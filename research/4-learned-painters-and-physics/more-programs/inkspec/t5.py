"""lab inkspec t5.py: true memory peak of one letter of score1's work (all arms, three readers, fast way); prints memory and seconds only, no score"""
import sys, time, resource; from score1 import *; SP = 'LABS/speed/check1'; sys.path.insert(0, SP)
import torch, proof as P, fastcpu; torch.set_num_threads(1); fastcpu.on(); pk = lambda s: print(s, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), 'processor s', round(time.process_time(), 1), flush=True)
S, J = letters(); T = tables(S, J); lib = Lib(S, J); pk('loaded'); ms = [P.reader(e) for e in (511, 512, 513)]; i = J[0]; g = np.random.default_rng(0); O, k, info = arms_r1(S, lib, i, T[bool(S.tune[i])]); n = list(O); pk('built'); V = np.moveaxis(np.stack([O[a] for a in n]), -1, 1); V = g.permutation(V.reshape(-1)).reshape(V.shape)
for m, px in ms: score(m, px.smooth, V, n, [], S.st[S.win[i]], k, k); pk('read noise')
