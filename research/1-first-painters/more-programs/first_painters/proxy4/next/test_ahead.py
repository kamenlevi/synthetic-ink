""""""
import json, os, signal, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, gate4 as G, cutter as C
if __name__ == '__main__':
    cg5, px, a2, run = G.A.frozen(); pack, split, root = sys.argv[1:4]; SP = json.load(open(split)); D, TU, W, src, ink = G.world(pack, px, a2, '1B', split, root, SP, 1)
    for arm in 'BR':
        p = G.pool(arm, a2, px, D, TU, W, 5, ink, src); a = [p.batch(None) for _ in range(14)]; q = C.Ahead(p, 3, 14); b = [q.batch(None) for _ in range(14)]; assert all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b)); assert (a[0][0] != a[1][0]).any(); print(arm, '14 batches identical with 3 helpers')
    q = C.Ahead(p, 2, 100); q.batch(None); os.kill(q.P[1][0].pid, signal.SIGKILL)
    try: [q.batch(None) for _ in range(12)]; print('FAILED: a dead helper was not noticed')
    except AssertionError as e: print('dead helper noticed:', e)
