import sys, time; sys.path.insert(0, 'LABS/scale128/code'); import torch, wall, grain2 as g; torch.set_num_threads(1)
X, M, f, A, u = wall.world(4, 4, 2, torch.Generator().manual_seed(1)); w0, c0 = time.time(), time.process_time(); [wall.world(4, 4, 2, torch.Generator().manual_seed(1)) for _ in range(3)]; print(f'world {(time.process_time()-c0)/3*1000:.0f} ms of CPU')
c0 = time.process_time(); [g.study(f, 16, 16, 3, True) for _ in range(3)]; print(f'study {(time.process_time()-c0)/3*1000:.0f}')
for n, k in dict(now={}, lean=dict(K=6, A=8, r=5, floors=(.02, .2)), lean3=dict(K=6, A=8, r=5, floors=(.01, .05, .3))).items():
    m = g.Grain2(**k); c0, w0 = time.process_time(), time.time(); [m(X, f).mean().backward() for _ in range(3)]; print(n, f'{(time.process_time()-c0)/3*1000:.0f} ms CPU, {(time.time()-w0)/3*1000:.0f} ms on the clock')
P = torch.randn(4, 256, 256).double(); P = P @ P.transpose(1, 2) + 256 * torch.eye(256).double(); c0 = time.process_time(); [torch.cholesky_inverse(torch.linalg.cholesky(P)) for _ in range(3)]; print(f'one floor inverse {(time.process_time()-c0)/3*1000:.0f}')
from torch.profiler import profile; m = g.Grain2(K=6, A=8, r=5, floors=(.02, .2))
with profile() as p: m(X, f).mean().backward()
print(p.key_averages().table(sort_by='self_cpu_time_total', row_limit=7, max_name_column_width=40)[:1800])
