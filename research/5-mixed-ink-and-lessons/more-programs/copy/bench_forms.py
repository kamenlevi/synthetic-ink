"""bench_forms.py SECONDS (lab copy): seconds a teaching pass (forward and back, no optimiser) of the winner's net in several forms, MADE-UP weights and crops. DEV=mps | cpu. Small and short: one pass is a quarter of an update (4 windows of 128 px, or one of 256)
  parts   what one filter costs in each stage: forward, pull at the input, pull at the filter
  forms   now        trainw.py's own Unit, norm over the crop          fixed    norm by fixed numbers (no sums over the crop, 16 bit throughout)
          now256, fixed256   one window of 256 px instead of four of 128: 5.4 against 4 times 96 x 96 taught px
          back.N     fixed, stages 0 to N-1 of the encoder and the stem don't learn (no way back through them)"""
import os, sys, time, math; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, trainw_69e7 as M; from torch.nn import functional as F
torch.set_num_threads(1); T0 = time.time(); LIMIT = float(sys.argv[1]); DEV = os.environ.get('DEV', 'mps'); SM = DEV == 'cpu'; SH = dict(w=(4, 4, 8, 4, 4), n=(1,) * 5, d=(1,) * 4) if SM else M.FULL; DT = torch.float32 if SM else torch.float16; left = lambda: LIMIT - (time.time() - T0)
say = lambda *a: print(f'{time.time() - T0:6.1f} s', *a, flush=True); sync = lambda: DEV == 'mps' and torch.mps.synchronize()
def take(f, n=3):
    f(); sync(); t = []
    for _ in range(n): sync(); a = time.perf_counter(); f(); sync(); t.append(time.perf_counter() - a)
    return float(np.median(t))
class Fix(torch.autograd.Function):
    """scale and shift by px-free numbers, SiLU, filter, all in the filter's bits; keeps x alone"""
    @staticmethod
    def feed(x, a, b, k, s): x = F.silu(torch.addcmul(b.to(k.dtype).view(1, 1, -1, 1, 1), x, a.to(k.dtype).view(1, 1, -1, 1, 1))); return M.stack(x, s) if k.shape[-1] == 3 else x.flatten(0, 1)
    @staticmethod
    def forward(c, x, a, b, k, o, s, st): c.save_for_backward(x, a, b, k, o); c.s, c.st = s, st; y = F.conv2d(Fix.feed(x, a, b, k, s), k, o, stride=st, padding=k.shape[-1] // 2); return y.view(x.shape[0], -1, *y.shape[1:])
    @staticmethod
    def backward(c, g):
        x, a, b, k, o = c.saved_tensors; p = k.shape[-1] // 2
        with torch.enable_grad(): L = [t.detach().requires_grad_() for t in (x, a, b)]; q = Fix.feed(*L, k, c.s)
        gq, gk, go = torch.ops.aten.convolution_backward(g.flatten(0, 1), q.detach(), k, [k.shape[0]] if o is not None else None, [c.st] * 2, [p] * 2, [1, 1], False, [0, 0], 1, [True, True, o is not None]); G = torch.autograd.grad(q, L, gq); return (*G, gk, go, None, None)
OLD = M.Unit
class Pick:
    how = 'now'
    @staticmethod
    def apply(x, a, b, k, o, s, st): return (Fix if Pick.how != 'now' and a is not None else OLD).apply(x, a, b, k, o, s, st)
M.Unit = Pick
def parts():
    r = {}
    for i in range(5):
        C, D, P = SH['w'][i], (16, 16, 8, 4, 2)[i], tuple(q // (4 if SM else 1) for q in (128, 64, 32, 16, 8))[i]; B = 4 * D; q, k, g = torch.randn(B, 3 * C, P, P, device=DEV, dtype=DT), torch.randn(C, 3 * C, 3, 3, device=DEV, dtype=DT), torch.randn(B, C, P, P, device=DEV, dtype=DT); back = lambda m: torch.ops.aten.convolution_backward(g, q, k, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, m); n = 2 * (SH['n'][i] + (SH['d'][3 - i] if i < 4 else 0)); a, b, c = take(lambda: F.conv2d(q, k, padding=1)), take(lambda: back([True, False, False])), take(lambda: back([False, True, False])); gm = B * P * P * 27 * C * C / 1e12
        say(f'stage {i}: {n} filters of {C}: forward {a * 1e3:.1f} ms, back to the input {b * 1e3:.1f}, to the filter {c * 1e3:.1f} each; {2 * gm / a:.1f} / {2 * gm / b:.1f} / {2 * gm / c:.1f} TFLOP/s; the stage in one pass {n * (a + b + c):.2f} s'); r[i] = n * (a + b + c); del q, k, g
    say(f'all filters of one pass of four windows: {sum(r.values()):.2f} s')
def forms():
    S = M.made(5, SH); K = {}
    for k in list(S): K[k] = (M.flat(S[k]) if S[k].dim() == 5 else S[k]).to(DEV, DT if S[k].dim() == 5 else torch.float32); S.pop(k)
    def go(how, P, frozen=0):
        R_ = 8 if SM else 16; big = P == 256; P = P // (4 if SM else 1); Pick.how = 'now' if how == 'now' else 'fixed'; B = 1 if big else 4; x = torch.rand(B, 16, P, P, device=DEV, dtype=DT); y = (torch.rand(B, P - 2 * R_, P - 2 * R_, device=DEV) < .2).to(torch.uint8); w = torch.ones_like(y, dtype=torch.float32); off = tuple(f'{q}.{i}.' for i in range(frozen) for q in ('enc', 'down')) + (('stem',) if frozen else ()); [v.requires_grad_(not (off and k.startswith(off))) for k, v in K.items()]
        def f():
            l = M.loss(M.net(x, K, SH)[:, R_:-R_, R_:-R_], y, w); l.backward()
            for v in K.values(): v.grad = None
        t = take(f, 2 if SM else 3); px = B * (P - 2 * R_) ** 2; mem = torch.mps.driver_allocated_memory() / 2 ** 30 if DEV == 'mps' else 0; say(f'{how}{256 if big else ""}{f".back{frozen}" if frozen else ""}: {t:.3f} s a pass, {px / 9216 / t:.2f} fields of 96 px a second, {mem:.1f} GB held'); DEV == 'mps' and torch.mps.empty_cache(); return t
    R = {}
    for q in (('now', 128), ('fixed', 128), ('now', 256), ('fixed', 256), ('fixed', 128, 2), ('now', 128)):
        if left() < 8 * max(list(R.values()) or [4.]): say('no time left for', q); continue
        R[q] = go(*q)
WHAT = sys.argv[2] if len(sys.argv) > 2 else 'both'
if WHAT != 'forms': parts()
if WHAT != 'parts': forms()
say('BENCH DONE')
