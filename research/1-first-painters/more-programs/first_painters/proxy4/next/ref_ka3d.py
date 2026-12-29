""""""
import argparse, json, os, sys; import numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import train3d as T, ka_child as K; A = T.A; cg5, px, a2, run = A.frozen(); T.stem3.add(px, a2); T.stem3.full_precision(); sp = json.load(open(sys.argv[2])); O = {}
for s in (131, 132): D, TU, W, src, ink = T.world(argparse.Namespace(pack=sys.argv[1], split=sys.argv[2], ink=sys.argv[3]), px, a2, '1B', s, sp, None); O |= K.prints(px, a2, T.pool('RP', a2, px, D, TU, W, '1B', s, src, None), s)
np.savez(sys.argv[4], **O); print(sorted(O))
