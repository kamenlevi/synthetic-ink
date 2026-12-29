"""PLAN2_LARGER_TEST.md step 1: SPEED of the larger reader (3D stem, width L) on one rented RTX 4090, at 16, 24 and 32 crops a step; width S beside it, to compare with its known 46.9 ms. speed3b.py ed35a099 without painting, pip and scroll code. NO SCROLL DATA: random numbers, untrained networks, no score; only times and memory are kept. TRUE FP32, asserted.

Exit: OK 0 | FAIL_CUDA_HOST 10 | FAIL_KIT 11 | FAIL_BENCH 13 | WALL_GUARD 17."""
import contextlib, hashlib, json, math, os, subprocess, sys, time
def full():
    import torch
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False; assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
NL, CR, TR, MIX = 17, 160, 128, (.45, .80)
def readers(kind):
    import torch, torch.nn as nn, torch.nn.functional as F
    ch = (44, 88, 132, 176) if kind[-1] == 'L' else (24, 48, 72, 96); kind = 'stem' if kind.startswith('stem') else 'S'; blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
    class Stem(nn.Module):
        def __init__(s, c=8): super().__init__(); f = lambda a: [nn.Conv3d(a, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(1e-2, inplace=True)]; s.f = nn.Sequential(*f(1), *f(c)); s.a = nn.Conv3d(c, 1, 1)
        def forward(s, x): h = s.f(x[:, None]); return torch.cat([(h * torch.softmax(s.a(h).float(), 2)).sum(2), h.amax(2)], 1)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.st = Stem() if kind == 'stem' else nn.Identity(); s.e = nn.ModuleList([blk(a, b) for a, b in zip((16 if kind == 'stem' else NL,) + ch[:-1], ch)]); s.d = nn.ModuleList([blk(ch[i + 1] + ch[i], ch[i]) for i in (2, 1, 0)]); s.o = nn.Conv2d(ch[0], 1, 1)
        def forward(s, x):
            x = s.st(x); h = []
            for i, b in enumerate(s.e): x = b(x if i == 0 else F.max_pool2d(x, 2)); h.append(x)
            h.pop()
            for b in s.d: x = b(torch.cat([F.interpolate(x, scale_factor=2.0, mode='nearest'), h.pop()], 1))
            return s.o(x)[:, 0]
    return Net()
def child(kind, sec, start, dev):
    kind, nb = kind.split(':'); nb = int(nb)
    import numpy as np, torch, torch.nn.functional as F; full()
    r = np.random.default_rng(1); n = 64; V = r.integers(0, 256, (n, NL, CR, CR), np.uint8); L = r.integers(0, 2, (n, CR, CR), np.uint8); z = np.linspace(-1, 1, NL, dtype=np.float32)[:, None, None]; torch.manual_seed(1); net = readers(kind).to(dev).train(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sync = torch.cuda.synchronize if dev == 'cuda' else (torch.mps.synchronize if dev == 'mps' else lambda: None)
    def batch():                                                                                     # the work of px.batch: crop, normalise, gain / offset / tilt, quarter turn, flip
        X = np.empty((nb, NL, TR, TR), np.float32); Y = np.empty((nb, TR, TR), np.uint8)
        for j in range(nb):
            u = r.random(6); g, o, t = r.standard_normal(3) * .1; i = int(u[1] * n); y, x = int(u[2] * (CR - TR + 1)), int(u[3] * (CR - TR + 1)); k = int(u[4] * 4); a = (V[i][:, y:y + TR, x:x + TR].astype(np.float32) - 128.) / 40. * np.float32(np.exp(g)) + np.float32(o) + np.float32(t) * z; b = L[i][y:y + TR, x:x + TR]
            a = np.rot90(a, k, axes=(1, 2)); b = np.rot90(b, k); X[j] = a[..., ::-1] if u[5] < .5 else a; Y[j] = b[..., ::-1] if u[5] < .5 else b
        return X, Y
    def step():
        t = time.time(); X, Y = batch(); d = time.time() - t; x, y = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev); z_ = net(x); ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(z_, ink * .95 + (1 - ink) * .05, reduction='none')
        loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); return d
    [step() for _ in range(3 if sec < 5 else 20)]; sync()
    while time.time() < start: time.sleep(.01)
    late = time.time() - start; t0 = time.time(); k = 0; d = 0.
    while time.time() - t0 < sec:
        for _ in range(1 if sec < 5 else 10): d += step(); k += 1
        sync()
    el = time.time() - t0; net.eval(); W = torch.randn(1, NL, 576, 576); w = 2; t = time.time()
    with torch.no_grad():
        for _ in range(4 * w): net(W.to(dev)).cpu()
    print(json.dumps(dict(net=kind, crops=nb, ms_per_step=1000 * el / k, steps=k, loader_share=d / el, late_s=max(0, late) if start else 0, read_window_s=(time.time() - t) / w, params=sum(p.numel() for p in net.parameters()), peak_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == 'cuda' else None)))
if sys.argv[1] == '--child': child(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]); sys.exit(0)
T0 = time.time(); KIT, OUT, MAXMIN = sys.argv[1], sys.argv[2], float(sys.argv[3]); SMOKE = '--smoke' in sys.argv; DEV = 'cpu' if SMOKE else 'cuda'; os.makedirs(OUT, exist_ok=True); R = dict(job='a3-speedL', smoke=SMOKE, data='random numbers only', torch_threads=2); PY = sys.executable; ENV = dict(os.environ, OMP_NUM_THREADS='2')
def save(): json.dump(R, open(f'{OUT}/SPEEDL.json', 'w'), indent=1)
def end(s, rc): R.update(status=s, total_s=round(time.time() - T0)); save(); print(f'{time.time() - T0:5.0f}s END', s, flush=True); sys.exit(rc)
def guard():
    if (time.time() - T0) / 60 > MAXMIN - 2: end('WALL_GUARD', 17)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
if not SMOKE:
    q = subprocess.run([PY, '-c', "import torch; a = torch.randn(4, 64, 160, 160, device='cuda'); s = float(torch.nn.Conv2d(64, 64, 3, padding=1).cuda()(a).sum().detach()); assert s == s; print(torch.__version__, '|', torch.cuda.get_device_name(0), '|', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')"], capture_output=True, text=True, timeout=180); R['gpu'] = (q.stdout or q.stderr)[-300:].strip()
    if q.returncode: end('FAIL_CUDA_HOST', 10)
M = json.load(open(f'{KIT}/MANIFEST.json')); R['kit'] = M
if set(M) != {'README.txt'} or any(md5(f'{KIT}/{n}') != h for n, h in M.items()): end('FAIL_KIT', 11)
try: a, b = open('/sys/fs/cgroup/cpu.max').read().split(); R['cpus'] = min(os.cpu_count(), int(a) / int(b))
except Exception: R['cpus'] = os.cpu_count()
SEC = 2. if SMOKE else 20.
for kind in ('stem:16', 'stemL:16', 'stemL:24', 'stemL:32', 'stemL:16', 'stem:16') if not SMOKE else ('stem:16', 'stem:16'):
    for n in (1,):
        guard(); st = time.time() + (8 if SMOKE else 12); P = [subprocess.Popen([PY, os.path.abspath(__file__), '--child', kind, str(SEC), str(st), DEV], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV) for _ in range(n)]; o = [p.communicate(timeout=240) for p in P]
        if any(p.returncode for p in P): R['error'] = o[0][1][-900:]; end('FAIL_BENCH', 13)
        J = [json.loads(x[0].strip().split('\n')[-1]) for x in o]; ms = sum(j['ms_per_step'] for j in J) / n; R[f'{kind}' + ('_again' if kind in R else '')] = dict(ms_per_step_each=ms, ms_per_step_effective=ms / n, loader_share=sum(j['loader_share'] for j in J) / n, read_window_s=J[0]['read_window_s'], params=J[0]['params'], peak_gb=J[0]['peak_gb'], late_s=max(j['late_s'] for j in J)); save(); print(f'{time.time() - T0:5.0f}s {kind}, {n} at once: {ms:.1f} ms per step each', flush=True)
R['tf32'] = 'off, asserted in every measured process'; R['not_measured'] = "scoring's CPU part, start-up, download, the real loader"; end('OK', 0)
