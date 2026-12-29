"""count_px.py SEED N: the test page's promise. Labels only: ink and blank px in the loss test's real training batches (stream DVA4, slots 0-15 public, 16-31 painted), and the weights BASE and TWIN give them (ftr.weigh itself). No letter, no score, no reader, no GPU."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ftr as T, numpy as np, torch
s, N = int(sys.argv[1]), int(sys.argv[2]); R2, px, a2, _ = T.Q.frozen(); T.Q.pins(); z = T.build('DVA4', s, px, a2, R2); r = []
for k in range(N):
    Y = torch.from_numpy(np.ascontiguousarray(z.batch(None)[1])); ink, bl = (Y == 1).float(), (Y == 0).float(); q = [float(v.sum()) for v in (ink[:16], ink[16:], bl[:16], bl[16:])]
    for a in ('X.BASE', 'X.TWIN'): i, b = T.weigh(a, ink, bl); I, B = float(i.sum()), float(b.sum()); q += [B / I * float(b[16:].max()) ** -1 if a == 'X.TWIN' else B / I, float(b[:16].sum()) / B, .5 * float(i[16:].sum()) / I + .5 * float(b[16:].sum()) / B]
    r.append(q)
m = np.mean(r, 0); sd = np.std(r, 0, ddof=1) / N ** .5; nm = ['public ink px', 'painted ink px', 'public blank px', 'twin blank px', 'BASE painted px / twin px', 'BASE public share of blank half', 'BASE painted pairs share of loss', 'TWIN painted px / twin px', 'TWIN public share of blank half', 'TWIN painted pairs share of loss']
print('batches', N, 'seed', s); [print(f'{n:36s} {a:10.3f} +- {b:.3f}') for n, a, b in zip(nm, m, sd)]
