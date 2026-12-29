"""holes.py (lab scale128): does a hole in the papyrus change what a reader says about good papyrus far away from it? No letter, no label, no score. The same crop of TRAINING papyrus (Paris 4, half P4A, no blanked px) is read twice: whole, and with a hole pasted in (the shape of a blanked patch of 0814; all 17 layers zero, as in the scans). Away from the hole both answers should agree.
  run START N [KINDS]     KINDS from S (REAL1's small reader RALLP), Sr (same weights; the first layers take mean and spread from papyrus px only: lab firstink's seenorm.py), H (the 107 M reader RALLP_H as it is), Hr (same weights; all whole-crop steps on papyrus only: the small part as in Sr, the first step of the big part, and what every block sets its answer against), H1 / H2 (only the big part's first step / its blocks as well)
  test                    self-checks
Printed for px of the middle 64 x 64 that lie 16 (32) px or more from the hole: how far the chance of ink moves on average; how far the crop's level moves (in logits, spread over crops) against how much the answers differ from px to px anyway; how well the order of the px is kept."""
import sys, os; os.environ['DEV'] = 'cpu'; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, hashlib, numpy as np, torch, torch.nn.functional as F, big1 as B, door_k2 as DA, kill2 as KB, bigmap as M
SN = 'LABS/firstink/code'; hashlib.md5(open(f'{SN}/seenorm.py', 'rb').read()).hexdigest() == '3925f44ca5a3a016003d7f7d965cb045' or sys.exit('REFUSED: seenorm.py changed'); sys.path.append(SN); import seenorm
torch.set_num_threads(1); L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LK = f'{L}/out/big1/look'; PO = 'LABS/first_painters/data/pod_out'; D = torch.float64; R = DA.R; LAG = DA.LAG; sg = lambda a: 1 / (1 + np.exp(-np.clip(np.asarray(a, np.float64), -60, 60)))
@torch.no_grad()
def study_p(x, keep, floors, eps=.01):
    """door_k2.study, but only px with papyrus (keep) are counted, and the layer table is summed in 64 bit. Without a hole it is the same table"""
    Bn, Ln, H, W = x.shape; w = keep.flatten(1).to(D); n = w.sum(1).clamp(min=1).view(-1, 1, 1); X = x.flatten(2).to(D); X = (X - (X * w[:, None]).sum(2, keepdim=True) / n) * w[:, None]; C = X @ X.transpose(1, 2) / n; C = C + (eps * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-6) * torch.eye(Ln, dtype=D); Wh = torch.linalg.solve_triangular(torch.linalg.cholesky(C), torch.eye(Ln, dtype=D).expand(Bn, -1, -1), upper=False); z = (Wh @ X).view(Bn, Ln, H, W).float(); f = torch.fft.rfft2(z, s=(2 * H, 2 * W)); a = torch.fft.irfft2((f.real ** 2 + f.imag ** 2).mean(1), s=(2 * H, 2 * W)) / n.float()
    i, j = (torch.arange(-LAG, LAG + 1) % (2 * q) for q in (H, W)); T = a[:, i[:, None], j].flatten(1).to(D); t = T[:, T.shape[1] // 2].view(-1, 1, 1); I = torch.eye(len(DA.IDX), dtype=D); S = T[:, DA.IDX]; o = []
    for fl in floors: p = torch.linalg.solve(S + (fl * t + 1e-9) * I, I[len(I) // 2].expand(Bn, -1)[..., None])[..., 0]; p = p / p[:, len(I) // 2:len(I) // 2 + 1].clamp(min=1e-9).sqrt(); o.append(p.view(Bn, 1, 2 * R + 1, 2 * R + 1).float())
    return z, Wh.float(), o
def front_p(s, x, keep):
    """door_k2.DoorAddon._front, papyrus only: averages in a 4 px cell count its papyrus px, cells without papyrus get the mean of the others, and the quiet part is chosen among cells with papyrus"""
    Bn, Ln, H, W = x.shape; z, Wh, P = study_p(x, keep, s.fl); w = keep[:, None].float(); c = F.avg_pool2d(w, 4); av = lambda a: F.avg_pool2d(a * w, 4) / c.clamp(min=1 / 16); V = s.looks @ Wh.transpose(1, 2); V = V / V.norm(dim=2, keepdim=True); za = F.conv2d(z.reshape(Bn * Ln, 1, H, W), s.a, padding=1).view(Bn, Ln, s.J, H, W); ez = (V @ z.flatten(2)).view(Bn, -1, H, W); f = [av(ez), .5 * torch.log(av(ez * ez) + 1e-3)]; zp = F.pad(z, [R] * 4, mode='reflect'); n = keep.flatten(1).float().sum(1).clamp(min=1).view(-1, 1, 1, 1) * Ln
    for i, p in enumerate(P):
        y = F.conv2d(zp.transpose(0, 1), p, groups=Bn).transpose(0, 1) * w; m = y.sum((1, 2, 3), keepdim=True) / n; y = y / (((y - m) ** 2 * w).sum((1, 2, 3), keepdim=True) / (n - 1)).sqrt().clamp(min=1e-3); e = (V @ y.flatten(2)).view(Bn, -1, H, W); yb = F.conv2d(y.reshape(Bn * Ln, 1, H, W), s.b[i * s.J:(i + 1) * s.J], padding=1).view(Bn, Ln, s.J, H, W); lw = torch.softmax(s.lw[i * s.J:(i + 1) * s.J], 1); q = torch.einsum('bljhw,bljhw,jl->bjhw', za, yb, lw); f += [av(e), .5 * torch.log(av(e * e) + 1e-3), av(q)]
    h = torch.cat(f, 1); g = (c > 0).float(); mean = (h * g).sum((2, 3), keepdim=True) / g.sum((2, 3), keepdim=True).clamp(min=1); h = h * g + mean * (1 - g); a = s.q(h).masked_fill(g == 0, -1e9); a = torch.softmax(a.flatten(2), 2).view(Bn, 1, H // 4, W // 4); return torch.cat([h, h - (h * a).sum((2, 3), keepdim=True)], 1)
def block_p(b, x, g):
    """kill2.Block, but the crop's own response is counted on papyrus cells only (g: share of papyrus a cell, 0 or 1)"""
    h = b.d(x).float(); h = (h - h.mean(1, keepdim=True)) * b.g / torch.sqrt(h.var(1, keepdim=True) + 1e-5); h = F.gelu(b.a(h)).float(); e = torch.sqrt((h * h * g).sum((2, 3), keepdim=True) / g.sum((2, 3), keepdim=True).clamp(min=1) + 1e-6); return x + b.b(h * (1 + b.c * e / (e.mean(1, keepdim=True) + 1e-6)))
def addon(s, x, keep, blocks):
    """kill2.Reader.forward with the two repairs; blocks = False: only the first step is repaired"""
    h = front_p(s.door, x, keep)
    if s.f is not None: q = s.f(x); h = torch.cat([h, F.avg_pool2d(q, 4), .5 * torch.log(F.avg_pool2d(q * q, 4) + 1e-3)], 1)
    c = F.avg_pool2d(keep[:, None].float(), 4); g1, g2 = (c > 0).float(), (F.avg_pool2d(c, 2) > 0).float(); run = lambda b, h, g: block_p(b, h, g) if blocks else b(h); h = s.p(h)
    for b in s.t: h = run(b, h, g1)
    if s.w2:
        g = s.dn(h)
        for b in s.m: g = run(b, g, g2)
        h = run(s.e, h + F.pixel_shuffle(s.up(g), 2), g1)
    return F.pixel_shuffle(s.o(h).float(), 4)[:, 0]
def load(f, kind):
    """finished weights, mapped from the file, so that the 107 M reader stays under 1 GB"""
    R2, px, a2, _ = B.Q.frozen(); M.exact(torch); torch.manual_seed(0); n = px.build_net(a2.NETS['HS'])
    if kind != 'S':
        with torch.device('meta'): n.addon = KB.NET[kind]()
    n.load_state_dict(torch.load(f, map_location='cpu', weights_only=True, mmap=True), assign=True); return n.eval()
@torch.no_grad()
def answer(n, x, keep, how):
    seenorm.seen(keep[0].numpy() if how in ('Sr', 'Hr') else None); u = n.body(n.stem(x[:, None])); seenorm.seen(None); return (u if how in ('S', 'Sr') else u + n.addon(x) if how == 'H' else u + addon(n.addon, x, keep, how != 'H1'))[0].numpy()
def crops(N, seed=893998):
    """N whole crops of training papyrus with their window's middle and spread, each with one hole shape from 0814's scans"""
    r = np.random.default_rng(seed); R2, px, a2, _ = B.Q.frozen(); DP = R2.A.Data(f'{B.Q.P4D}/kits/kit_P4B', 0); K = json.load(open(f'{LK}/KEY.json')); ho = [k for k, n in sorted(K.items()) if not n.startswith('P4_')]; o = []; Z = {}
    while len(o) < N:
        w = DP.names[int(r.integers(len(DP.names)))]; y, x = (int(q) for q in r.integers(0, 897, 2)); v = np.array(DP.V(w)[:, y:y + 128, x:x + 128]); pap = np.asarray(DP.P(w), bool)
        if (v == 0).all(0).any() or not pap[y:y + 128, x:x + 128].all(): continue
        for _ in range(400):
            k = ho[int(r.integers(len(ho)))]; Z.setdefault(k, (np.load(f'{LK}/w{k}.npy', mmap_mode='r')[:] == 0).all(0)); a, b = (int(q) for q in r.integers(0, 897, 2)); h = Z[k][a:a + 128, b:b + 128]
            if .1 <= h.mean() <= .6 and not h[32:96, 32:96].all(): break
        q = np.asarray(DP.V(w)[:, ::8, ::8])[:, pap[::8, ::8]]; lo, m, hi = np.percentile(q, [25, 50, 75]); o.append((v, float(m), float(max(hi - lo, 1)), h.copy()))
    return o
def cmd_run(start, N, kinds='S,Sr,H,Hr'):
    import cv2; from scipy.stats import spearmanr; s, N = int(start), int(N); kinds = kinds.split(','); C = crops(N); t = time.time(); T = {k: {d: [] for d in (16, 32)} for k in kinds}; net = {}
    if {'S', 'Sr'} & set(kinds): net['S'] = load(f'{PO}/c1222-real-{s}/out/out/T3__RALLP__0B__s{s}.pt', 'S')
    if set(kinds) - {'S', 'Sr'}: net['H'] = load(f'{PO}/c1222-big1-{s}/out/out/T3__RALLP_H__0B__s{s}.pt', 'H')
    for v, m, sd, h in C:
        x = torch.from_numpy((v.astype(np.float32) - m) / sd)[None]; xh = torch.from_numpy((np.where(h[None], 0, v).astype(np.float32) - m) / sd)[None]; k1, kh = torch.ones(1, 128, 128, dtype=torch.bool), torch.from_numpy(~h)[None]; far = cv2.distanceTransform((~h).astype(np.uint8), cv2.DIST_L2, 5)[32:96, 32:96]; base = {}
        for k in kinds:
            f = k[0]; n = net[f]
            if f not in base: base[f] = answer(n, x, k1, f)[32:96, 32:96]
            a, b = base[f], answer(n, xh, kh, k)[32:96, 32:96]
            for d in T[k]:
                q = far >= d
                if q.sum() >= 200: T[k][d].append((np.abs(sg(b) - sg(a))[q].mean(), (b - a)[q].mean(), a[q].std(), spearmanr(a[q], b[q])[0], a[q].mean(), h.mean()))
    print(f'START {s}, {N} crops of training papyrus, hole share {np.mean([c[3].mean() for c in C]):.2f} on average; {time.time() - t:.0f} s'); print('reader  px from the hole | crops | chance of ink moves by | level moves (logits): mean, spread over crops | px to px spread in a crop; crop to crop | order kept (rank correlation: mean, worst tenth)')
    for k in kinds:
        for d, r in T[k].items(): r = np.array(r); print(f'{k:3s}  >= {d:2d} px | {len(r)} | {r[:, 0].mean():.4f} | {r[:, 1].mean():+.3f}, {r[:, 1].std(ddof=1):.3f} | {r[:, 2].mean():.3f}; {r[:, 4].std(ddof=1):.3f} | {r[:, 3].mean():.3f}, {np.quantile(r[:, 3], .1):.3f}', flush=True)
    json.dump({k: {str(d): np.array(r).tolist() for d, r in T[k].items()} for k in kinds}, open(f'{L}/out/holes_{s}_{"_".join(kinds)}.json', 'w')); print(f'peak {B.R.foot():.0f} MB')
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); g = torch.Generator().manual_seed(2); A = torch.eye(17) + .4 * torch.randn(17, 17, generator=g); e = F.avg_pool2d(torch.randn(2 * 17, 1, 130, 130, generator=g), 3, 1)[:, 0].view(2, 17, 128, 128) + .2 * torch.randn(2, 17, 128, 128, generator=g); x = torch.einsum('ij,bjhw->bihw', A, e); k1 = torch.ones(2, 128, 128, dtype=torch.bool); torch.manual_seed(5); m = KB.Reader(48, 2, 64, 1, 8).eval(); torch.nn.init.normal_(m.o.weight, 0, .1); [torch.nn.init.normal_(b.c, 0, .5) for b in list(m.t) + list(m.m) + [m.e]]; kh = k1.clone(); kh[:, 80:, :60] = False; xh = torch.where(kh[:, None], x, torch.full_like(x, -4.))
    with torch.no_grad():
        u = m(x); u1, u2 = addon(m, x, k1, False), addon(m, x, k1, True); say(f'without a hole the repaired step answers as the old one (largest difference {float((u - u1).abs().max()):.1e}, {float((u - u2).abs().max()):.1e})', (u - u1).abs().max() < 2e-3 and (u - u2).abs().max() < 2e-3); far = (slice(None), slice(0, 40), slice(80, 128)); d = lambda a: float((a - u)[far].abs().mean()); o, r1, r2 = d(m(xh)), d(addon(m, xh, kh, False)), d(addon(m, xh, kh, True)); say(f'a planted hole moves the old net far away from it by {o:.3f}, the repaired first step by {r1:.3f}, both repairs by {r2:.3f}', r1 < o and r2 < o)
        z0, W0, _ = DA.study(x, (.005, .1)); z1, W1, _ = study_p(x, k1, (.005, .1)); z2, W2, _ = study_p(xh, kh, (.005, .1)); z3, W3, _ = DA.study(xh, (.005, .1)); rel = lambda a: float((a - W0).norm() / W0.norm()); say(f'the layer table: papyrus only {rel(W1):.1e} without, {rel(W2):.2f} with a hole; old step with a hole {rel(W3):.2f}', rel(W1) < 1e-4 and rel(W2) < rel(W3))
        xx = x.clone(); xx[~kh[:, None].expand_as(xx)] = 7.; say('what lies in a hole can\'t matter to the first step', torch.equal(front_p(m.door, xh, kh), front_p(m.door, xx, kh)))
    R2, px, a2, _ = B.Q.frozen(); torch.manual_seed(3); n = px.build_net(a2.NETS['HS']).eval()
    with torch.no_grad(): c = lambda a, k, how: answer(n, a[:1], k[:1], how); a0 = c(x, k1, 'S'); say('the small net, nothing hidden: the repair changes nothing', np.array_equal(a0, c(x, k1, 'Sr'))); q = lambda a: float(np.abs(a - a0)[:40, 80:].mean() / a0.std()); say(f'a hole moves the small net far away by {q(c(xh, kh, "S")):.2f} of its spread, the repaired one by {q(c(xh, kh, "Sr")):.2f}', q(c(xh, kh, 'Sr')) < .3 * q(c(xh, kh, 'S')))
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(run=cmd_run, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
