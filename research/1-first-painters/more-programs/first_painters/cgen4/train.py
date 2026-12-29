"""cgen v4 trainer: ONE fold, ONE device. Opens only its own fold's files. Fixed step count; the only evaluated model is final.pt (EMA at --steps).
Data and noise are pure functions of (seed, step), so a resumed run sees the same batches. Exit 0 done; 3 non-finite / no CUDA; 4 wall guard (last.pt saved; --resume).
"""
import argparse, json, math, os, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cg4
import torch
ap = argparse.ArgumentParser(); A = ap.add_argument
A('--data', required=True); A('--fold', type=int, required=True, choices=[0, 1]); A('--out', required=True); A('--steps', type=int, default=10000); A('--bs', type=int, default=16)
A('--lr', type=float, default=2e-4); A('--warm', type=int, default=500); A('--ema', type=float, default=.999); A('--device', default='cuda'); A('--max_min', type=float, default=290); A('--seed', type=int, default=20261215)
A('--resume', action='store_true'); A('--nwin', type=int, default=0); A('--ch', default='64,128,192,256'); A('--workers', type=int, default=2); A('--last_every', type=int, default=250); A('--ckpt_every', type=int, default=2000)
A('--log_every', type=int, default=50); A('--stop_at', type=int, default=0, help='smoke: save last.pt and exit 4 after this step, as the wall guard does')
def lr_at(a, s): return a.lr * min(1, (s + 1) / a.warm) * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
class DS(torch.utils.data.Dataset):
    def __init__(s, P, a, start): s.P, s.a, s.st = P, a, start
    def __len__(s): return (s.a.steps - s.st) * s.a.bs
    def __getitem__(s, i): return s.P.item([s.a.seed, s.a.fold, s.st * s.a.bs + i])
def main():
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); cuda = a.device == 'cuda'
    if cuda:
        if not torch.cuda.is_available(): print('NO CUDA'); sys.exit(3)
        print('cuda', torch.cuda.get_device_name(0), float((torch.ones(64, 64, device='cuda') @ torch.ones(64, 64, device='cuda')).sum()), 'torch', torch.__version__, flush=True)
    else: torch.set_num_threads(6)
    torch.manual_seed(a.seed); P = cg4.Pack(a.data, a.fold, a.nwin or None); ch = tuple(map(int, a.ch.split(',')))
    net = cg4.build(ch).to(a.device); ema = {k: v.detach().clone() for k, v in net.state_dict().items()}; opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01, betas=(.9, .99))
    sc = torch.amp.GradScaler('cuda', enabled=cuda); step = 0; cfg = dict(ch=ch, fold=a.fold, steps=a.steps, seed=a.seed, version=cg4.VERSION, segs=sorted(set(P.segs)), cg4_md5=cg4.md5f(cg4.__file__), train_md5=cg4.md5f(os.path.abspath(__file__)))
    pri = cg4.prior_fit(P); LQ, WQ = (torch.from_numpy(pri[k]).to(a.device) for k in ('L', 'W')); print('prior', pri['n'], 'blank crops, var', round(pri['var'], 3), flush=True)
    if a.resume:
        k = torch.load(f'{a.out}/last.pt', map_location='cpu', weights_only=False); assert {q: k['cfg'][q] for q in ('ch', 'fold', 'steps', 'seed', 'segs')} == {q: cfg[q] for q in ('ch', 'fold', 'steps', 'seed', 'segs')}, 'resume config'
        net.load_state_dict(k['net']); opt.load_state_dict(k['opt']); sc.load_state_dict(k['sc']); step = k['step']; ema = {q: v.to(a.device) for q, v in k['ema'].items()}
    def save(n, full):
        d = dict(ema={k: v.cpu() for k, v in ema.items()}, step=step, cfg=cfg, prior=pri)
        if full: d.update(net=net.state_dict(), opt=opt.state_dict(), sc=sc.state_dict())
        torch.save(d, f'{a.out}/{n}.tmp'); os.replace(f'{a.out}/{n}.tmp', f'{a.out}/{n}')
    print(f'fold {a.fold} windows {P.N} comps {len(P.comps)} by bin { {b: len(v) for b, v in P.by.items()} } params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M start {step} load {time.time() - t0:.0f}s', flush=True)
    dl = iter(torch.utils.data.DataLoader(DS(P, a, step), batch_size=a.bs, num_workers=a.workers, pin_memory=cuda, persistent_workers=False, **(dict(prefetch_factor=2) if a.workers else {}))); H = []; tl = time.time(); bad = 0
    while step < a.steps:
        c, y, m, (neg, st) = next(dl); c, y, m = (q.to(a.device, non_blocking=True) for q in (c, y, m)); r = np.random.default_rng([a.seed, a.fold, 1, step]); B = len(c)
        t = np.where(r.random(B) < .2, r.random(B), 1 / (1 + np.exp(-r.standard_normal(B)))).astype(np.float32); tt = torch.from_numpy(t).to(a.device); g = torch.Generator(device=a.device).manual_seed(int(r.integers(2 ** 62)))
        z = cg4.color(torch.randn(y.shape, generator=g, device=a.device), LQ); tv = tt[:, None, None, None]; h = (m > 0).float(); xt = ((1 - tv) * z + tv * y) * h
        for q in opt.param_groups: q['lr'] = lr_at(a, step)
        with torch.autocast(a.device, dtype=torch.float16, enabled=cuda): v = net(xt, tt, c)
        er = (v.float() - (y - z)) * m.sqrt(); n = m.sum((1, 2, 3)) * cg4.NL; e = .5 * (er ** 2).sum((1, 2, 3)) + .5 * (cg4.color(er, WQ) ** 2).sum((1, 2, 3)); loss = e.sum() / n.sum()
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); step += 1
        bad = 0 if torch.isfinite(loss) else bad + 1
        if bad >= 20: print('NON-FINITE LOSS x20: stop (last good last.pt kept)', flush=True); sys.exit(3)
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for k, v_ in net.state_dict().items(): ema[k].lerp_(v_.float(), 1 - d) if v_.is_floating_point() else ema[k].copy_(v_)
        pl = (e / n).detach().cpu().numpy(); ng = neg.numpy(); H.append([pl.mean(), pl[ng].mean() if ng.any() else np.nan, pl[~ng].mean() if (~ng).any() else np.nan, pl[t < .5].mean() if (t < .5).any() else np.nan, pl[t >= .5].mean() if (t >= .5).any() else np.nan, float(gn)])
        el = (time.time() - t0) / 60
        if step % a.log_every == 0:
            h = np.nanmean(H, 0); H = []; rec = dict(step=step, min=round(el, 2), loss=h[0], neg=h[1], pos=h[2], t_lo=h[3], t_hi=h[4], gn=h[5], lr=lr_at(a, step), s_per_step=round((time.time() - tl) / a.log_every, 3), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None)
            tl = time.time(); print(json.dumps({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()}), flush=True); open(f'{a.out}/train_log.jsonl', 'a').write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in rec.items()}) + '\n')
        if step % a.last_every == 0: save('last.pt', True)
        if step % a.ckpt_every == 0 and step < a.steps: save(f'ema_{step:06d}.pt', False)
        if step < a.steps and (el > a.max_min or (a.stop_at and step >= a.stop_at)): save('last.pt', True); print(f'WALL GUARD at step {step} / {a.steps}: last.pt saved, resume with --resume; NOT a finished model', flush=True); sys.exit(4)
    save('last.pt', True); save('final.pt', False); print('DONE', step, f'{(time.time() - t0) / 60:.1f} min', flush=True)
if __name__ == '__main__': main()
