"""wgrad.py (lab copy, 23 Dec 2026): the pull on a flat 3 x 3 filter worked out in several ways. On this Mac's card PyTorch's own way runs at 1.4 to 2.6 TFLOP/s in the first three stages, the forward filter at 8 to 22 (card_forms.log).
The pull is a product: pull[o, i, dy, dx] = sum over all px of g[o, px] x[i, px + (dy, dx)]. x (B, I, H, W), g (B, O, H, W), padding 1, step 1
  wgrad.py bench [mps|cpu] [small]     seconds, TFLOP/s and error against PyTorch's own way in 32 bit"""
import sys, time, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); import torch; from torch.nn import functional as F
def own(x, g, k): return torch.ops.aten.convolution_backward(g, x, k, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False])[1]
def nine(x):
    """(B, I, H, W) -> the nine shifts, one after the other (B, I, H, W)"""
    y = F.pad(x, (1, 1, 1, 1)); H, W = x.shape[2:]; return [y[:, :, a:a + H, b:b + W] for a in range(3) for b in range(3)]
def bmm(x, g, k, acc=torch.float32):
    """crop by crop, layer by layer: (B, O, px) x (B, px, 9 I), then the sum over B in 32 bit"""
    B, I, H, W = x.shape; O = g.shape[1]; X = torch.stack(nine(x), 2).reshape(B, I * 9, H * W); return torch.bmm(g.reshape(B, O, H * W), X.transpose(1, 2)).to(acc).sum(0).view(O, I, 9).view(O, I, 3, 3)
def flat(x, g, k, part=1):
    """one product over all px of 'part' crops at a time"""
    B, I, H, W = x.shape; O = g.shape[1]; s = 0; n = B // part
    for a in range(0, B, n): X = torch.stack([y.transpose(0, 1) for y in nine(x[a:a + n])], 1).reshape(I * 9, -1); s = s + (g[a:a + n].transpose(0, 1).reshape(O, -1) @ X.T).float()
    return s.view(O, I, 9).view(O, I, 3, 3)
def one(x, g, k, ch=1024):
    """as a FORWARD filter of 1 x 1, the kind the card is quick at: px are the channels, x's channels and the nine shifts are the picture; g is the filter. Groups of ch px, summed in 32 bit"""
    B, I, H, W = x.shape; O = g.shape[1]; P = B * H * W; m = P // ch; X = torch.stack([y.transpose(0, 1).reshape(I, P) for y in nine(x)], 2).permute(1, 0, 2); G = g.transpose(0, 1).reshape(O, P); s = 0; big = 8 * ch
    for a in range(0, P, big): s = s + F.conv2d(X[a:a + big][None], G[:, a:a + big][:, :, None, None]).float()
    return s[0].view(O, I, 9).view(O, I, 3, 3)
def nhwc(x, g, k): c = torch.channels_last; return own(x.contiguous(memory_format=c), g.contiguous(memory_format=c), k.contiguous(memory_format=c))
def in32(x, g, k): return own(x.float(), g.float(), k.float())
def fold(x, g, k, f=2):
    """PyTorch's own way on smaller fields: the picture cut into f x f parts laid into the batch (x with its rim of 1 px)"""
    B, I, H, W = x.shape; h, w = H // f, W // f; y = F.pad(x, (1, 1, 1, 1)); X = torch.cat([y[:, :, a * h:a * h + h + 2, b * w:b * w + w + 2] for a in range(f) for b in range(f)]); G = torch.cat([g[:, :, a * h:a * h + h, b * w:b * w + w] for a in range(f) for b in range(f)]); return torch.ops.aten.convolution_backward(G, X, k, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [False, True, False])[1]
WAYS = dict(own=own, in32=in32, nhwc=nhwc, bmm=bmm, flat1=flat, flat8=lambda *a: flat(*a, part=8), one=one, fold2=fold, fold4=lambda *a: fold(*a, f=4))
def bench(dev='mps', small=None):
    t00 = time.time(); D = torch.device(dev); wait = lambda: torch.mps.synchronize() if dev == 'mps' else None; bits = torch.bfloat16; T = [(48, 128, 64), (96, 64, 64), (192, 32, 64), (384, 16, 64)] if not small else [(8, 16, 4), (12, 8, 4)]
    for C, H, B in T:
        torch.manual_seed(1); x = torch.randn(B, 3 * C, H, H) + .3; g = torch.randn(B, C, H, H) * 1e-3 + 1e-4 * x[:, :C]; k = torch.zeros(C, 3 * C, 3, 3); r = own(x.to(D), g.to(D), k.to(D)).cpu(); x, g, k = (q.to(D, bits) for q in (x, g, k)); fl = 2 * 9 * 3 * C * C * H * H * B
        for n, f in WAYS.items():
            try:
                y = f(x, g, k); wait(); t = time.perf_counter(); m = 1 if small else 5
                for _ in range(m): y = f(x, g, k)
                wait(); s = (time.perf_counter() - t) / m; e = float((y.float().cpu() - r).norm() / r.norm()); print(f'{time.time() - t00:5.1f} s  C {C:3d} field {H:3d} {n:6s} {s * 1e3:7.1f} ms {fl / s / 1e12:6.1f} TFLOP/s  error {e:.1e}', flush=True)
            except Exception as q: print('  ', n, type(q).__name__, str(q)[:120], flush=True)
            if dev == 'mps': torch.mps.empty_cache()
    print('WGRAD DONE', flush=True)
if __name__ == '__main__': bench(*sys.argv[2:])
