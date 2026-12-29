"""PLAN_RESOLUTION.md step 1, the test rules: what N, U and candidate W bodies cost a step on one rented RTX 4090 (true fp32, 16 crops). speed4L.py 9b8156c9 with screen_res.py's networks. NO SCROLL DATA: random numbers, untrained networks, no score.
W IS CHOSEN BY THIS RULE, fixed before the run: of the WIDE list, the body whose step alone (mean of two rounds) is nearest to U's. Within 10 %: PLACE_C stays as filed. Otherwise PLACE_C is worded with the share measured here.

Exit: OK 0 | FAIL_CUDA_HOST 10 | FAIL_KIT 11 | FAIL_BENCH 13 | WALL_GUARD 17."""
import contextlib, hashlib, json, math, os, subprocess, sys, time
def full():
    import torch
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False; assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
NL, CR, TR, MIX = 17, 160, 128, (.45, .80)
NATIVE = (24, 48, 72, 96); WIDE = dict(W64=(64, 128, 256, 384), W72=(72, 144, 288, 432), W80=(80, 160, 320, 480), W96=(96, 192, 384, 576), W112=(112, 224, 448, 672))
def readers(kind):
    import torch, torch.nn as nn, torch.nn.functional as F
    ch = WIDE.get(kind, NATIVE); up = kind == 'U'; assert up or kind == 'N' or kind in WIDE; blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.ModuleList([blk(a, b) for a, b in zip((NL,) + ch[:-1], ch)]); s.d = nn.ModuleList([blk(ch[i + 1] + ch[i], ch[i]) for i in (2, 1, 0)]); s.o = nn.Conv2d(ch[0], 1, 1)
        def forward(s, x):
            h = []
            if up: x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
            for i, b in enumerate(s.e): x = b(x if i == 0 else F.max_pool2d(x, 2)); h.append(x)
            h.pop()
            for b in s.d: x = b(torch.cat([F.interpolate(x, scale_factor=2.0, mode='nearest'), h.pop()], 1))
            x = s.o(x)
            return F.avg_pool2d(x, 2)[:, 0] if up else x[:, 0]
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
T0 = time.time(); KIT, OUT, MAXMIN = sys.argv[1], sys.argv[2], float(sys.argv[3]); SMOKE = '--smoke' in sys.argv; DEV = 'cpu' if SMOKE else 'cuda'; os.makedirs(OUT, exist_ok=True); R = dict(job='res-speed', smoke=SMOKE, data='random numbers only', torch_threads=2); PY = sys.executable; ENV = dict(os.environ, OMP_NUM_THREADS='2')
def save(): json.dump(R, open(f'{OUT}/SPEED_RES.json', 'w'), indent=1)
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
SEC = 2. if SMOKE else 12.; ms = {}
def bench(kinds):
    guard(); st = time.time() + (8 if SMOKE else 12); P = [subprocess.Popen([PY, os.path.abspath(__file__), '--child', f'{k}:16', str(SEC), str(st), DEV], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV) for k in kinds]; o = [p.communicate(timeout=240) for p in P]
    if any(p.returncode for p in P): R['error'] = o[0][1][-900:]; end('FAIL_BENCH', 13)
    J = [json.loads(x[0].strip().split('\n')[-1]) for x in o]; R.setdefault('runs', []).append(J); save(); print(f'{time.time() - T0:5.0f}s', ' + '.join(f"{j['net']} {j['ms_per_step']:.1f} ms" for j in J), flush=True); return [j['ms_per_step'] for j in J]
for rnd in range(2):
    for k in ('N', 'U') + tuple(WIDE) if not SMOKE else ('N', 'U', 'W64'): ms.setdefault(k, []).append(bench([k])[0])
m = {k: sum(v) / len(v) for k, v in ms.items()}; W = min((k for k in m if k in WIDE), key=lambda k: abs(m[k] / m['U'] - 1)); R.update(alone_ms=m, rounds=ms, W=W, W_body=WIDE[W], W_share_of_U=m[W] / m['U'], W_within_10pct=abs(m[W] / m['U'] - 1) <= .1); save()
for q in (['N', 'U'], ['N', 'U', W], ['U', W], ['N', 'N', 'U', 'U']): bench(q)
R['tf32'] = 'off, asserted in every measured process'; R['not_measured'] = 'scoring, start-up, download, the real loader'; end('OK', 0)
