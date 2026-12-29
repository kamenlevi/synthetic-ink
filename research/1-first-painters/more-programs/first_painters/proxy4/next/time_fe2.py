""""""
import sys, json, argparse, os, time, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms12 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed')]; a = p.parse_args(); s = int(a.seed); s == 511 or sys.exit('seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(1); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
for md in ('FE', 'FE2', 'FE'):
    Q.MODE, Q.LOG = md, None; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); t = time.time()
    for k in range(60): pl.duo(np.random.default_rng([seed, 8686, 1000 + k, 0]))
    print(f'{md}: {(time.time() - t) / 60:.3f} s a pair', flush=True)
