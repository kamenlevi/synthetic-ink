"""drop_check.py: loads a list twice, the second time as if LEARNED4's rows lay in its folder as DROP.npy (only in memory; no file is written)"""
import sys, os, numpy as np; sys.path.insert(0, 'LABS/ink0211/v11/code'); import lesson2 as L
F, D = sys.argv[1:3]; rows = np.load(D).astype(int); n0 = [(o.name, len(o.k), len(o.g)) for o in (lambda P: P.K + P.G)(L.load(F))]; ex, ld = os.path.exists, np.load; hit = lambda p: str(p).endswith('LEARNED4_moved0139/DROP.npy')
os.path.exists = lambda p: hit(p) or ex(p); np.load = lambda p, *a, **k: rows if hit(p) else ld(p, *a, **k)
P = L.load(F); o = P.K[0]; t = set(rows.tolist()); print('before', n0, '| with the', len(t), 'rows out', [(q.name, len(q.k), len(q.g)) for q in P.K + P.G]); print('dropped rows still in use:', len(t & (set(np.asarray(o.k).tolist()) | set(np.asarray(o.pair)[np.asarray(o.k)].tolist()))))
