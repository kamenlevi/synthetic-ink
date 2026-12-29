import time, torch, torch.nn as nn, sys; sys.path.insert(0, 'LABS/ownink'); torch.set_num_threads(1); import found
print('mkldnn', torch.backends.mkldnn.is_available(), flush=True)
def go(name, n, x, k=3):
    n(x).mean().backward(); t, w = time.process_time(), time.time(); [n(x).mean().backward() for _ in range(k)]; print(f'{name:34s} {(time.process_time() - t) / k / len(x) * 1e3:6.1f} core ms a crop, clock {(time.time() - w) / k / len(x) * 1e3:6.1f}', flush=True)
x = torch.randn(16, 17, 128, 128); go('now, 128 px', found.net(), x); go('now, inner 96 px', found.net(), x[..., 16:112, 16:112]); go('channels last, 96', found.net().to(memory_format=torch.channels_last), x[..., 16:112, 16:112].contiguous(memory_format=torch.channels_last))
def light(c=16):
    G = lambda n: nn.GroupNorm(4, n); return nn.Sequential(nn.Conv2d(17, c, 4, 2, 1), G(c), nn.SiLU(), nn.Conv2d(c, 2 * c, 4, 2, 1), G(2 * c), nn.SiLU(), nn.Conv2d(2 * c, 2 * c, 3, 1, 1), G(2 * c), nn.SiLU(), nn.Conv2d(2 * c, 2 * c, 3, 2, 1), G(2 * c), nn.SiLU(), nn.Conv2d(2 * c, 1, 1))
go('light, 96', light(), x[..., 16:112, 16:112]); go('light, 128', light(), x)
