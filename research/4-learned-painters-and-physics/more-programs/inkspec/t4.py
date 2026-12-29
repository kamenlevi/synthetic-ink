"""lab inkspec t4.py: the same made-up crops (coloured noise, no papyrus) through readers 511-513 and cuts.score(), PyTorch against lab speed's fastcpu; differences only"""
import sys, time; from build import *; SP = 'LABS/speed/check1'; sys.path.insert(0, SP)
import torch, proof as P, fastcpu; torch.set_num_threads(1); S, J = letters(); i = J[0]; g = np.random.default_rng(3); n = list('abcd')
V = g.normal(110, 25, (4, 17, 128, 128)); V = np.clip(np.cumsum(V - 110, 2) * .3 + V, 0, 255).astype(np.uint8); m0 = np.zeros((128, 128), bool); m0[40:80, 40:60] = 1
for e in (511, 512, 513):
    m, px = P.reader(e); a = lambda: score(m, px.smooth, V, n, [], S.st[S.win[i]], m0, m0)[0]; t = time.process_time(); p = np.array(a()); t1 = time.process_time(); fastcpu.on(); q = np.array(a()); t2 = time.process_time(); fastcpu.off(); print(e, f'PyTorch {t1 - t:.2f} s, fast {t2 - t1:.2f} s, largest difference of a score {np.abs(p - q).max():.1e}', fastcpu.COUNT, flush=True)
