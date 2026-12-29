"""under 1 GB, no painter: weights load, the scorer works on made-up crops with an untrained net, the real scores load and pass their checks (no score is printed)"""
import importlib.util, os, sys, types; H = os.path.dirname(os.path.abspath(__file__)); sys.argv = sys.argv[:1]; sp = importlib.util.spec_from_file_location('m', f'{H}/score_1b.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); import numpy as np
sys.path.insert(0, m.NX); os.environ['DV_NEXT'] = m.NX; import dv_run_v8 as T; cg5, px, a2, run = T.A.frozen(); T.stem3.add(px, a2); import torch; torch.set_num_threads(2); T.stem3.full_precision(); T.F0.m0_check()
P = m.Painter.__new__(m.Painter); P.T, P.px, P.a2, P.torch = T, px, a2, torch
for (c, s), h in m.WMD5.items(): m.md5f(m.PT(c, s)) == h or sys.exit(f'weight {c} {s}'); P.net(m.PT(c, s))
print('11 weights load'); torch.manual_seed(1); n = P.net(); X = np.random.default_rng(0).normal(size=(2, 17, 128, 128)).astype(np.float32); la = np.full((128, 128), 255, np.uint8); la[20:50, 20:40] = 1; la[70:100, 60:90] = 0; lb = np.where(la == 255, 255, 1 - np.minimum(la, 1)).astype(np.uint8)
g = np.stack([X[0], X[0]]); q = P.score(n, g, np.stack([la, lb])); print('same crop, labels swapped: scores cancel', abs(sum(q)) < 1e-6); fake = types.SimpleNamespace(score=lambda *a: None)
class N(torch.nn.Module):
    def forward(s, x): return x[:, 0]
Y = X.copy(); Y[0, 0][la == 1] += 50; Y[1, 0][lb == 1] += 50; q = P.score(N(), Y, np.stack([la, lb])); print('a perfect reader scores .5:', [round(v, 3) for v in q]); o, pl = m.real_scores(); print('real scores load:', {c: v.shape for c, v in o.items()}, len(set(pl.tolist())), 'places'); import resource; print('peak GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
