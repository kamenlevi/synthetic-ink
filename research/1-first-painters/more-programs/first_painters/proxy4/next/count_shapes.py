""""""
import json, sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); pack, split, ink = sys.argv[1:4]; SP = json.load(open(split))
for c in S.CELLS:
    D = A.Data(pack, int(c[0])); TU = A.units(px, D, D.names); w = SP['cells'][c]; d = f'{ink}/ink_{c}'; src = S.sources(D, d, c, w['train']); K = M.Ink(d, c, pack, D, A.md5f(split), False); n = np.unique(K.I[:, 2], return_counts=True)[1]; allr = sum(TU[x]['n'] for x in w['train'] if TU[x]); print(f'{c}: real letters in the training half {allr}, in the painter source windows {sum(TU[x]["n"] for x in src if TU[x])} ({len(src)} windows) | painted crops {len(K.I)} from {len(n)} distinct outlines, each used {n.mean():.1f} times on average, at most {n.max()}')
    for a in ('RP', 'RP25', 'RP6'):
        o = []
        for s in S.SEEDS[c]: u = S.real_part(a2, D, TU, src, s, S.ARMS[a]); o.append((len(u), int(sum(TU[x]['n'] for x in u if TU[x])), len({int(k) for k, q in zip(K.I[:, 2], K.I[:, 3]) if D.names[q] in set(u)})))
        print(f'   {a:4s} windows {[x[0] for x in o]}  distinct real letters {[x[1] for x in o]}  mean {np.mean([x[1] for x in o]):.0f} | of the {len(n)} painted outlines, seen as real ink by this arm: {[x[2] for x in o]}  mean {np.mean([x[2] for x in o]):.0f}')
