"""forms.py (lab copy, 23 Dec 2026): what is lost AT ONCE when the winner's net is changed, before it learns anything. Public papyrus only (0139, 0841, 0009B: the fixed look crops of lab grow's list, which never teach); pools that hold 0211 are never opened.
  forms.py calib N OUT        each norm's own middle and spread over N public crops of the plan -> OUT (npz)
  forms.py read FORM OUT I K  one form on the look crops (part I of K): crop | fixed | mix.5 | big256 | fixedbig256   -> log odds of the inner 96 px
  forms.py show               loss and ink-over-bare of every form on the same crops
NORM: 'crop' = as the maker's: middle and spread over 16 layers and the whole window. 'fixed' = the numbers of calib, the same for every window: nothing is averaged over the crop, and a px's answer no longer depends on the window it lies in"""
import os, sys, json, time, math, glob; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, torch, trainw_69e7 as M; from torch.nn import functional as F
torch.set_num_threads(int(os.environ['OMP_NUM_THREADS'])); LIST = 'DISK/Prizes/OURREADER_W/CHILD2/LIST.json'; W = 'DISK/num_studio/gh/studio-softloss-20261023-ema.safetensors'; O = os.environ.get('OUT', 'DISK/Prizes/COPY/forms'); os.makedirs(O, exist_ok=True)
NORMS = [k[:-7] for k, s in M.shapes().items() if len(s) == 1 and k.endswith('.weight')]; J = json.load(open(LIST)); PUB = {i: d for i, d in enumerate(J['pools']) if d['holds_0211'] is False}
DEV = os.environ.get('DEV', 'cpu'); DT = M.BITS[os.environ.get('BITS', 'f32')]
MODE = dict(how='crop', stat=None, mix=0., rec=None); AT = {}
def gn(x, a, b):
    """the maker's norm, with the middle and spread taken from the crop, from a fixed list, or from both"""
    k = AT[id(a)]; B, D, C, H, Wd = x.shape; g = math.gcd(32, C); y = x.float().reshape(B, D, g, -1)
    if MODE['how'] != 'fixed' or MODE['rec'] is not None: m = y.mean((1, 3), keepdim=True); v = (y * y).mean((1, 3), keepdim=True) - m * m
    if MODE['rec'] is not None: MODE['rec'].setdefault(k, []).append(np.stack([m[:, 0, :, 0].cpu().numpy(), v[:, 0, :, 0].cpu().numpy()], 1))
    if MODE['stat'] is not None:
        s = torch.from_numpy(MODE['stat'][k]).to(x.device); fm, fv = s[0].view(1, 1, g, 1), s[1].view(1, 1, g, 1)
        if MODE['how'] == 'fixed': m, v = fm, fv
        elif MODE['mix']: w = MODE['mix']; m, v = m * (1 - w) + fm * w, torch.exp(torch.log(v + 1e-5) * (1 - w) + torch.log(fv + 1e-5) * w) - 1e-5
    return ((y - m) * torch.rsqrt(v + 1e-5)).reshape(x.shape) * a.view(1, 1, C, 1, 1) + b.view(1, 1, C, 1, 1)
M.gn = gn
def pool(i, P={}):
    assert i in PUB, 'only public pools'
    if i not in P: P[i] = M.Pool(PUB[i])
    return P[i]
def net(H=[]):
    if H: return H[0]
    S = M.Stored(W); K = {}; [K.update(M.kernels({k: S[k]}, DT, DEV, grad=False)) for k in M.shapes()]; AT.update({id(K[n + '.weight']): n for n in NORMS}); H.append(K); return K
def dress(v): return torch.from_numpy(np.ascontiguousarray(v))[None].to(DEV).float().clamp_(0, 200).div_(255).to(DT)
def looks(): return [(q['name'], r) for q in J['looks'] for r in np.load(q['rows'])[::int(os.environ.get('EVERY', '1'))]]          # the same crops for every form
def wide(p, i, y, x, T=256):
    """the 256 px window round a 128 px crop, moved in at the pack's rim -> px, where the crop's inner field lies in it"""
    P = pool(p); a, b = (int(np.clip(q - (T - 128) // 2, 0, n - T)) for q, n in ((y, P.h), (x, P.w))); L = [[P.cut(i, a + u, b + v)[0] for v in (0, 128)] for u in (0, 128)]; return np.concatenate([np.concatenate(r, 2) for r in L], 1), y + 16 - a, x + 16 - b
def main(c, *a):
    if c == 'calib':
        K = net(); MODE['rec'] = {}; q = [r for r in np.load(J['plan']) if int(r[0]) in PUB]; q = q[::len(q) // int(a[0])][:int(a[0])]; t = time.time()
        with torch.inference_mode():
            for n, (p, i, y, x, *_) in enumerate(q): M.net(dress(pool(int(p)).cut(int(i), int(y), int(x))[0]), K); print(n + 1, round(time.time() - t), 's', flush=True)
        np.savez(a[1], **{k: np.concatenate(v) for k, v in MODE['rec'].items()}); print('CALIB DONE', len(q))
    if c == 'read':
        form, out, i0, k0 = a[0], a[1], int(a[2]), int(a[3]); K = net(); big = form.endswith('big256'); lap = form.startswith('blend'); f = form.replace('big256', '').replace('blend', '') or 'crop'
        if f != 'crop': z = np.load(f'{O}/calib.npz'); MODE['stat'] = {k: z[k].mean(0).astype(np.float32) for k in z.files}; MODE.update(how='fixed') if f == 'fixed' else MODE.update(mix=float(f[3:]))
        R, t = {}, time.time()
        with torch.inference_mode():
            for n, (name, r) in enumerate(looks()):
                if n % k0 != i0: continue
                p, i, y, x = (int(v) for v in r[:4])
                if lap: v, u, w = wide(p, i, y, x); h = torch.hann_window(128, periodic=False)[:, None] * torch.hann_window(128, periodic=False)[None] + 1e-4; A, N_ = torch.zeros(256, 256), torch.zeros(256, 256)          # as a reading does: windows of 128 px every 64 px, chances averaged with Hann weights
                if lap: q = [(a_, b_) for a_ in (0, 64, 128) for b_ in (0, 64, 128)]; G_ = torch.cat([torch.sigmoid(M.net(torch.cat([dress(v[:, a_:a_ + 128, b_:b_ + 128]) for a_, b_ in q[j:j + 3]]), K)).float().cpu() for j in (0, 3, 6)]); [(A[a_:a_ + 128, b_:b_ + 128].add_(g_ * h), N_[a_:a_ + 128, b_:b_ + 128].add_(h)) for (a_, b_), g_ in zip(q, G_)]; z = torch.logit(A / N_, 1e-6)[u:u + 96, w:w + 96]
                elif big: v, u, w = wide(p, i, y, x); z = M.net(dress(v), K)[0, u:u + 96, w:w + 96]
                else: z = M.net(dress(pool(p).cut(i, y, x)[0]), K)[0, 16:112, 16:112]
                R[str(n)] = z.float().cpu().numpy(); print(form, n, round(time.time() - t), 's', flush=True)
        np.savez(out, **R); print('READ DONE', form)
    if c == 'all':          # one sitting: the norms' numbers, then every form, one program, one copy of the net
        t = time.time(); MODE.update(how='crop', stat=None, mix=0., rec=None); main('calib', a[0], f'{O}/calib.npz')
        for f in a[1:]: MODE.update(how='crop', stat=None, mix=0., rec=None); main('read', f.split('/')[0], f'{O}/{f.split("/")[0]}_0.npz', 0, int((f + '/1').split('/')[1])); print('FORM', f, round(time.time() - t), 's', flush=True)
    if c == 'pair':          # pair FORM FORM ...: every form on the crops ALL of them have read; ink over bare of all px together, and forms less the first, drawn 2,000 times over the crops' windows (pool, window)
        Q = looks(); Z = {f: {} for f in a}; [Z[f].update({int(k): v for k, v in np.load(g).items()}) for f in a for g in glob.glob(f'{O}/{f}_[0-9]*.npz')]; n = sorted(set.intersection(*[set(q) for q in Z.values()])); lab = {i: pool(int(Q[i][1][0])).cut(*(int(v) for v in Q[i][1][1:4]))[1] for i in n}; r = np.random.default_rng(1); print(len(n), 'crops')
        E = np.linspace(-12, 12, 2401); H = {f: np.stack([np.stack([np.histogram(Z[f][i][lab[i] == c_].clip(-11.9, 11.9), E)[0] for c_ in (0, 1)]) for i in n]) for f in a}; rank = lambda h: float(((h[0].cumsum() - h[0] / 2) * h[1]).sum() / (h[0].sum() * h[1].sum()))
        for home in ('0139', 'old_home'):
            k = np.array([j for j, i in enumerate(n) if Q[i][0] == home]); g = [tuple(Q[n[j]][1][:2]) for j in k]; U = sorted(set(g)); G_ = [k[[q == u for q in g]] for u in U]; d = {f: rank(H[f][k].sum(0)) for f in a}; W_ = [np.concatenate([G_[j] for j in r.integers(0, len(U), len(U))]) for _ in range(2000)]; B_ = {f: np.array([rank(H[f][w].sum(0)) for w in W_]) for f in a}
            for f in a: q = np.percentile(B_[f] - B_[a[0]], [2.5, 97.5]); print(f'{home:9s} {len(k)} crops of {len(U)} windows  {f:12s} {d[f]:.4f}   less {a[0]}: {d[f] - d[a[0]]:+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]')
    if c == 'show':
        Q = looks(); lab = [pool(int(r[0])).cut(*(int(v) for v in r[1:4])) for _, r in Q]; base = None
        for form in a or ('crop', 'fixed', 'mix.5', 'big256', 'fixedbig256'):
            Z = {}; [Z.update({int(k): v for k, v in np.load(f).items()}) for f in glob.glob(f'{O}/{form}_[0-9]*.npz')]
            if len(Z) < len(Q): print(form, 'not whole', len(Z)); continue
            if form == 'crop': base = Z
            for home in ('0139', 'old_home'):
                n = [i for i, (h, _) in enumerate(Q) if h == home]; l = np.mean([float(M.loss(torch.from_numpy(Z[i])[None], torch.from_numpy(lab[i][1])[None], torch.from_numpy(np.where(lab[i][2], 4., 1.).astype(np.float32))[None])) for i in n]); z = np.concatenate([Z[i].ravel() for i in n]); y = np.concatenate([lab[i][1].ravel() for i in n]); k = y < 2; o = np.argsort(np.argsort(z[k])); y = y[k]; n1 = (y == 1).sum(); auc = (o[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * (y == 0).sum()); b = np.concatenate([base[i].ravel() for i in n]); print(f'{form:12s} {home:9s} {len(n)} crops: loss {l:.4f}, ink over bare {auc:.4f}, goes with the net as it is {np.corrcoef(b, z)[0, 1]:.4f}, log odds {z.mean():+.2f} +- {z.std():.2f}')
if __name__ == '__main__': main(*sys.argv[1:])
