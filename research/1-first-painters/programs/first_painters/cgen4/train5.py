"""cgen v5 trainer (DESIGN_V5.md). Against v4: 15,000 steps, low-pass loss term, ink strength on the INNER windows in the log every 2,500 steps (never used to choose anything), noise drawn on the CPU (same numbers on every target), mps, resume.
cgen v4 trainer: ONE fold, ONE device. Opens only its own fold's files. Fixed step count; the only evaluated model is final.pt (EMA at --steps).
Data and noise are pure functions of (seed, step), so a resumed run sees the same batches. Exit 0 done; 3 non-finite / no CUDA; 4 wall guard (last.pt saved; --resume).
"""
import argparse, json, math, os, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cg5 as cg4
import torch
import concurrent.futures as cf
CF = cg4.CFG; LP, LP_SIGMA = CF['low_pass_weight'], CF['low_pass_sigma']
ap = argparse.ArgumentParser(); A = ap.add_argument
A('--data', required=True); A('--fold', type=int, required=True, choices=[0, 1]); A('--out', required=True); A('--steps', type=int, default=CF['steps']); A('--bs', type=int, default=CF['bs'])
A('--lr', type=float, default=CF['lr']); A('--warm', type=int, default=CF['warm']); A('--ema', type=float, default=CF['ema']); A('--device', default='cuda'); A('--max_min', type=float, default=345); A('--seed', type=int, default=CF['seed'])
A('--resume', action='store_true'); A('--nwin', type=int, default=0); A('--ch', default='64,128,192,256'); A('--workers', type=int, default=2); A('--last_every', type=int, default=CF['resume_every']); A('--ckpt_every', type=int, default=CF['ema_every']); A('--ink_every', type=int, default=CF['ink_log_every']); A('--ink_n', type=int, default=CF['ink_log_letters']); A('--ink_steps', type=int, default=CF['sampler_steps']); A('--fp16', type=int, default=-1, help='-1: on for cuda, off elsewhere')
A('--log_every', type=int, default=50); A('--stop_at', type=int, default=0, help='smoke: save last.pt and exit 4 after this step, as the wall guard does')
SAME = ('ch', 'fold', 'steps', 'seed', 'segs', 'wins', 'manifest_md5', 'cg4_md5', 'train_md5', 'cfg5_md5', 'bs')              # a resumed run must match these; the device may change
def lr_at(a, s): return a.lr * min(1, (s + 1) / a.warm) * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
def draw(a, step):
    """time and noise of one step, on the CPU: the same numbers on every target; drawn one step ahead in a thread"""
    r = np.random.default_rng([a.seed, a.fold, 1, step]); t = np.where(r.random(a.bs) < .2, r.random(a.bs), 1 / (1 + np.exp(-r.standard_normal(a.bs)))).astype(np.float32); return t, torch.randn((a.bs, cg4.NL, cg4.S, cg4.S), generator=torch.Generator().manual_seed(int(r.integers(2 ** 62))))
class DS(torch.utils.data.Dataset):
    def __init__(s, P, a, start): s.P, s.a, s.st = P, a, start
    def __len__(s): return (s.a.steps - s.st) * s.a.bs
    def __getitem__(s, i): return s.P.item([s.a.seed, s.a.fold, s.st * s.a.bs + i])
def main():
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); cuda = a.device == 'cuda'; mps = a.device == 'mps'; amp = cuda if a.fp16 < 0 else bool(a.fp16)
    if cuda:
        if not torch.cuda.is_available(): print('NO CUDA'); sys.exit(3)
        print('cuda', torch.cuda.get_device_name(0), float((torch.ones(64, 64, device='cuda') @ torch.ones(64, 64, device='cuda')).sum()), 'torch', torch.__version__, flush=True)
    else:
        torch.set_num_threads(6)
        if mps and not torch.backends.mps.is_available(): print('NO MPS'); sys.exit(3)
    torch.manual_seed(a.seed); P = cg4.Pack(a.data, a.fold, 'train', a.nwin or None, verify=not a.nwin); Q = cg4.Pack(a.data, a.fold, 'inner', min(a.nwin, 4) or None, verify=not a.nwin); assert not set(P.names) & set(Q.names); ink = cg4.ink_items(Q, a.ink_n); del Q; ch = tuple(map(int, a.ch.split(',')))
    net = cg4.build(ch).to(a.device); ema = {k: v.detach().clone() for k, v in net.state_dict().items()}; opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01, betas=(.9, .99))
    sc = torch.amp.GradScaler(a.device, enabled=amp and not a.device == 'cpu'); step = 0; cfg = dict(ch=ch, fold=a.fold, steps=a.steps, seed=a.seed, version=cg4.VERSION, segs=sorted(set(P.segs)), wins=sorted(P.names), manifest_md5=cg4.md5f(f'{a.data}/MANIFEST_V5.json'), cfg5=CF, cfg5_md5=cg4.CFG_MD5, bs=a.bs, device=a.device, fp16=amp, cg4_md5=cg4.md5f(cg4.__file__), train_md5=cg4.md5f(os.path.abspath(__file__)))
    pri = cg4.prior_fit(P); LQ, WQ = (torch.from_numpy(pri[k]).to(a.device) for k in ('L', 'W')); print('prior', pri['n'], 'blank crops, var', round(pri['var'], 3), flush=True)
    if a.resume:
        k = torch.load(f'{a.out}/last.pt', map_location='cpu', weights_only=False); assert {q: k['cfg'][q] for q in SAME} == {q: cfg[q] for q in SAME}, 'resume config'
        net.load_state_dict(k['net']); opt.load_state_dict(k['opt']); sc.load_state_dict(k['sc']); step = k['step']; ema = {q: v.to(a.device) for q, v in k['ema'].items()}
    gk = torch.exp(-.5 * (torch.arange(-18, 19, device=a.device, dtype=torch.float32) / LP_SIGMA) ** 2); gk = (gk / gk.sum()); lo = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x.flatten(0, 1)[:, None], gk[None, None, None], padding=(0, 18)), gk[None, None, :, None], padding=(18, 0)).view_as(x)
    def save(n, full):
        d = dict(ema={k: v.cpu() for k, v in ema.items()}, step=step, cfg=cfg, prior=pri)
        if full: d.update(net=net.state_dict(), opt=opt.state_dict(), sc=sc.state_dict())
        torch.save(d, f'{a.out}/{n}.tmp'); os.replace(f'{a.out}/{n}.tmp', f'{a.out}/{n}')
    print(f'fold {a.fold} windows {P.N} comps {len(P.comps)} by bin { {b: len(v) for b, v in P.by.items()} } params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M start {step} load {time.time() - t0:.0f}s', flush=True)
    dl = iter(torch.utils.data.DataLoader(DS(P, a, step), batch_size=a.bs, num_workers=a.workers, pin_memory=cuda, persistent_workers=False, multiprocessing_context='spawn' if a.workers and sys.platform == 'darwin' else None, **(dict(prefetch_factor=2) if a.workers else {}))); H = []; tl = time.time(); bad = 0; wait = 0.; NZ = {}; pool = cf.ThreadPoolExecutor(2)
    while step < a.steps:
        tw = time.time(); c, y, m, (neg, st, _) = next(dl); wait += time.time() - tw; c, y, m = (q.to(a.device, non_blocking=True) for q in (c, y, m)); B = len(c); NZ[step + 1] = NZ.get(step + 1) or pool.submit(draw, a, step + 1); t, zn = (NZ.pop(step, None) or pool.submit(draw, a, step)).result(); tt = torch.from_numpy(t).to(a.device);
        z = cg4.color(zn.to(a.device, non_blocking=True), LQ); tv = tt[:, None, None, None]; h = (m > 0).float(); xt = ((1 - tv) * z + tv * y) * h
        for q in opt.param_groups: q['lr'] = lr_at(a, step)
        with torch.autocast(a.device, dtype=torch.float16, enabled=amp): v = net(xt, tt, c)
        er = (v.float() - (y - z)) * m.sqrt(); n = m.sum((1, 2, 3)) * cg4.NL; e = .5 * (er ** 2).sum((1, 2, 3)) + .5 * (cg4.color(er, WQ) ** 2).sum((1, 2, 3)); el_ = (lo(er) ** 2).sum((1, 2, 3)); e = e + LP * el_; loss = e.sum() / n.sum()
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); step += 1
        bad = 0 if torch.isfinite(loss) else bad + 1
        if bad >= 20: print('NON-FINITE LOSS x20: stop (last good last.pt kept)', flush=True); sys.exit(3)
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for k, v_ in net.state_dict().items(): ema[k].lerp_(v_.float(), 1 - d) if v_.is_floating_point() else ema[k].copy_(v_)
        pl = (e / n).detach().cpu().numpy(); ng = neg.numpy(); H.append([pl.mean(), pl[ng].mean() if ng.any() else np.nan, pl[~ng].mean() if (~ng).any() else np.nan, pl[t < .5].mean() if (t < .5).any() else np.nan, pl[t >= .5].mean() if (t >= .5).any() else np.nan, float(gn), float((LP * el_.detach()).sum() / e.detach().sum())])
        el = (time.time() - t0) / 60
        if step % a.log_every == 0:
            h = np.nanmean(H, 0); H = []; rec = dict(step=step, min=round(el, 2), loss=h[0], neg=h[1], pos=h[2], t_lo=h[3], t_hi=h[4], gn=h[5], low_share=h[6], wait_share=round(wait / max(time.time() - tl, 1e-6), 3), lr=lr_at(a, step), s_per_step=round((time.time() - tl) / a.log_every, 3), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else round(torch.mps.driver_allocated_memory() / 1e9, 2) if mps else None)
            tl = time.time(); wait = 0.; print(json.dumps({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()}), flush=True); open(f'{a.out}/train_log.jsonl', 'a').write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in rec.items()}) + '\n')
        if a.ink_n and (step % a.ink_every == 0 or step == a.steps):                              # EMA weights, inner windows, w = 1; own noise seeds, so the training stream is untouched
            t1 = time.time(); E = cg4.build(ch).to(a.device); E.load_state_dict(ema); E.eval(); E.prior, E.w = LQ, 1.0; s_ = dict(step=step, ink_strength_inner=cg4.ink_strength(E, ink, a.device, 1.0, steps=a.ink_steps)); del E; s_['s'] = round(time.time() - t1); print(json.dumps(s_), flush=True); open(f'{a.out}/ink_log.jsonl', 'a').write(json.dumps(s_) + '\n'); tl = time.time()
        if step % a.last_every == 0: save('last.pt', True)
        if step % a.ckpt_every == 0 and step < a.steps: save(f'ema_{step:06d}.pt', False)
        if step < a.steps and (el > a.max_min or (a.stop_at and step >= a.stop_at)): save('last.pt', True); print(f'WALL GUARD at step {step} / {a.steps}: last.pt saved, resume with --resume; NOT a finished model', flush=True); sys.exit(4)
    save('last.pt', True); save('final.pt', False); print('DONE', step, f'{(time.time() - t0) / 60:.1f} min', flush=True)
if __name__ == '__main__': main()
