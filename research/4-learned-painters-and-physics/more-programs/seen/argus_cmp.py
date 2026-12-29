""""""
import sys, os; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src'); sys.argv = ['cuts', 'none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0])
import torch; sys.path[:0] = ['LABS/first_painters/code']; import a3k0; S = side(); q = tabs(); Z = []
for i in S.J[:3]: n, V, *_ = crops(S, i, q, 1); Z += [a3k0.norm(np.pad(V[n.index(a)], ((0, 0), (64, 64), (64, 64)), mode='reflect').astype(np.float32)) for a in ('real', 'near', 'own', 'paint1')]
O = []
for dev in ('cpu', 'mps'):
    a3k0.load(dev, 2)
    with torch.no_grad(): O.append(np.concatenate([torch.sigmoid(a3k0.fwd(torch.from_numpy(z)[None, None].to(a3k0.dev)).float()).cpu().numpy().ravel() for z in Z]))
d = float(np.abs(O[0] - O[1]).max()); print('largest difference graphics card - processor, 12 crops:', round(d, 5)); sys.exit(0 if d < .01 else 5)
