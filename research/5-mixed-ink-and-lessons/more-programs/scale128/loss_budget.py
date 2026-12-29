"""loss_budget.py (lab scale128): made-up world, same 300 test crops as wall.py. Takes one ability at a time away from the best possible reader and prints what is left: which step is worth how much?"""
import sys; sys.path.insert(0, 'LABS/scale128/code'); import torch, wall; from toy import prof, auc, L, S; torch.set_num_threads(1); D = torch.float64
P = torch.eye(S * S, dtype=D); ker = torch.zeros(S * S, (S + 2) ** 2, dtype=D)
for y in range(S):
    for x in range(S):
        for a in range(3):
            for b in range(3): ker[y * S + x, (y + a) * (S + 2) + x + b] = wall.K3[0, 0, a, b]
SS = ker @ ker.T; Si = torch.linalg.inv(SS + 1e-4 * P); yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij'); g = torch.Generator().manual_seed(1); t = torch.rand(1500, generator=g) * 3.1416; o = (torch.rand(1500, generator=g) - .5) * 10
M = (((xx - 7.5) * t.cos()[:, None, None] + (yy - 7.5) * t.sin()[:, None, None] - o[:, None, None]).abs() < 1.6).to(D).flatten(1); U = prof(300, 1.5, 4., torch.Generator().manual_seed(9)).to(D); G = 150
X, m, f, A, u = wall.world(G, 2, 2, torch.Generator().manual_seed(5), raw=True); X = X.to(D).flatten(2); I = torch.eye(L, dtype=D); C = torch.linalg.inv((A @ A.transpose(1, 2)).to(D)); amp = 1.1
def refcov(R, e=.02): R = R - R.mean(2, keepdim=True); return torch.linalg.inv(R @ R.transpose(1, 2) / R.shape[2] + e * I)
Ce = refcov(f.to(D).transpose(1, 2).reshape(G, L, -1)); Own = refcov(X).to(D)          # Own: the crop itself as its only reference, ink included
pd = (SS.diagonal().mean()); blur = SS.sum(1).mean()          # white assumption: evidence divided by how far noise is shared between neighbours
def post(x, c, space=True, line=True, V=U):
    s = V @ c @ x; k = ((V @ c) * V).sum(1)
    if line: Q = Si if space else P / blur; MS = M @ Q; l = amp * (s @ MS.T) - .5 * amp ** 2 * k[:, None] * (MS * M).sum(1)[None]; return torch.softmax(l.flatten(), 0).view_as(l).sum(0) @ M
    l = amp * (s @ Si if space else s) - .5 * amp ** 2 * k[:, None] * (Si.diagonal()[None] if space else 1); return torch.logsumexp(l, 0)
T = {'everything': lambda i, j: post(X[i], C[j]), 'papyrus learned from 2 bare crops': lambda i, j: post(X[i], Ce[j]), 'papyrus learned from the crop itself': lambda i, j: post(X[i], Own[i]), 'bare crops, but NO sharpening (grain left in)': lambda i, j: post(X[i], Ce[j], space=False), 'bare crops, but each pixel alone (no strokes)': lambda i, j: post(X[i], Ce[j], line=False), 'bare crops, neither': lambda i, j: post(X[i], Ce[j], False, False), 'no papyrus knowledge, sharpening and strokes kept': lambda i, j: post(X[i], C.mean(0))}
for n, q in T.items(): v = [a for i in range(2 * G) for a in auc(q(i, i // 2)[None], m[i][None])]; print(f'{n:52s} {sum(v)/len(v):.4f}', flush=True)
