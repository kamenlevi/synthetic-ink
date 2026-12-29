"""Payoff proxy, core: guards, splits, crops, detector, scorer. See RECIPE.md. Reads data/cgen4/pack_v1 (public TRAIN only); never DEV / TEST / 0211 / 0841 / reserve.
cg4.Pack is not used: it recomputes every component of a fold per process (minutes); the same pack files are opened directly, md5-checked when the plan is built."""
import os
for _k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(_k, '4')
import sys, json, hashlib, ctypes, importlib.util
import numpy as np, cv2
from scipy import ndimage as ndi
cv2.setNumThreads(4)
S = 'LABS/first_painters/'; PK = f'{S}/data/cgen4/pack_v1'; OUT = f'{S}/data/proxy'; A8 = 'LABS/READERWORK/ds'
GENP, GENM = f'{S}/code/frozen/gen_9a29850a.py', '9a29850afaddb4a163de1b47b2fc0124'
CFG = dict(TWIN=f'{S}/code/proxy/cfg_tp_NULL.json', V06=f'{S}/code/proxy/cfg_tp_INK.json')          # = configs/v06_rep_fixop(_TWIN).json with the 240-window bank (c3all_pm) instead of the 146-window one
NL, HW, CR, TR = 17, 1024, 160, 128                       # layers (public 6..22), window, stored crop, training crop
BINS = ('faint', 'mid', 'strong'); MIX = np.array([.45, .35, .20]); CUTS = (208.0, 226.0)
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def imp(name, path, md5=None):
    assert md5 is None or md5f(path) == md5, f'{path}: md5'; sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
def footprint_gb():
    """macOS physical footprint (what the watchdog counts), not RSS"""
    b = ctypes.create_string_buffer(512); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 2, b); return int.from_bytes(b.raw[72:80], 'little') / 1e9
def guard(limit=float(os.environ.get('PROXY_GB', 10))):
    g = footprint_gb(); assert g < limit, f'footprint {g:.1f} GB over the limit'; return g
GROUPS = json.load(open(f'{PK}/FOLDS.json'))['groups']; GROUP = {s: g for g, ss in GROUPS.items() for s in ss}; SEGS = set(GROUP)      # overlap groups only; the folds in that file are not used here
def guards():
    raw = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(raw).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
    res = {s for v in json.loads(raw)['reserved'].values() for s in v}; spl = {s['seg']: s for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
    for s in SEGS: assert s not in res and spl[s]['split'] == 'TRAIN' and spl[s]['sample'] in ('PHerc0139', 'PHerc0814', 'PHerc0500P2'), s
    man = json.load(open(f'{PK}/MANIFEST.json')); assert man['reserve_md5'] == '1da6cdbcf57055debbbb2dcf4c488542' and len(man['windows']) == 240
    assert {w['seg'] for w in man['windows']} == SEGS; return spl, man
class Data:
    """the pack's 240 windows by name (two storage files; which file a window is in means nothing here)"""
    def __init__(s):
        s.names = []; s.seg = {}; s.at = {}; s.sv, s.t, s.papb = {}, {}, {}
        for f in (0, 1):
            J = json.load(open(f'{PK}/fold{f}.json')); s.sv[f] = np.load(f'{PK}/sv_{f}.npy', mmap_mode='r'); s.t[f] = np.load(f'{PK}/t_{f}.npy', mmap_mode='r'); s.papb[f] = np.load(f'{PK}/pap_{f}.npy', mmap_mode='r')
            for i, (n, g) in enumerate(zip(J['windows'], J['segs'])): s.names.append(n); s.seg[n] = g; s.at[n] = (f, i)
    def V(s, n): f, i = s.at[n]; return s.sv[f][i]
    def T(s, n): f, i = s.at[n]; return np.asarray(s.t[f][i])
    def P(s, n): f, i = s.at[n]; return np.unpackbits(s.papb[f][i], axis=-1).astype(bool)
    def A(s, n): return allow_of(s.T(n), s.P(n))
def allow_of(t, pap): return (t <= 64) & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & pap
def check_split(sp, spl=None):
    """split = {name, cells: {cell: {gen_segs, plant_segs, test_segs}}, forbidden_segs}. Three-way disjoint by overlap group (the judge P7a): generator training | planting grounds and
    real training ink | real test ink. Every test group belongs to ONE cell. Returns the measured overlaps below the project's 5 % threshold that cross a border (disclosed)."""
    spl = spl or guards()[0]; bad = set(sp.get('forbidden_segs') or []); small = []; seen = set(); gs = lambda L: {GROUP.get(x) or (f"{spl[x]['sample']}|{x[:8] if spl[x]['sample'] == 'PHerc0500P2' else spl[x]['group']}" if x in spl else 'unknown|' + x) for x in L}
    for c, q in sp['cells'].items():
        a, b, t = (q[k] for k in ('gen_segs', 'plant_segs', 'test_segs')); assert b and t and set(b) | set(t) <= SEGS, f'{c}: unknown segment'; assert not (set(b) | set(t)) & bad, f'{c}: forbidden segment'
        for x, y in ((a, b), (a, t), (b, t)):
            assert not gs(x) & gs(y), f'{c}: shared overlap group'
            for s in x:
                for o, v in (spl.get(s, {}).get('overlaps') or {}).items():
                    if o in y: assert v < .05, (c, s, o, v); small.append((c, s, o, v))
        assert not gs(t) & seen, f'{c}: a test group is already tested in another cell'; seen |= gs(t)
    return small
def load_plan(d):
    P = json.load(open(f'{d}/PLAN.json')); P['dir'] = d; P['md5'] = md5f(f'{d}/PLAN.json'); check_split(P['split'])
    for c, C in P['cells'].items():                                                # leakage asserts on every item, at every load
        q = P['split']['cells'][c]
        for k, L in (('items', q['plant_segs']), ('eval', q['test_segs'])):
            for x in C[k]: assert x['seg'] in L and x['host_seg'] in L and x['src_seg'] in L and x['win'].split('_W')[0].endswith(x['seg']) and x['host'].split('_W')[0].endswith(x['host_seg']), x['name']
    return P
# ---------------------------------------------------------------- crops. item = component + host spot + crop offset; the same items in every arm
def comp(P, q):
    with np.load(f"{P['npz_dir']}/{q['name']}.npz") as z: return {k: z[k] for k in ('mask', 'tv', 'other', 'dil', 'weight')}
def real_crop(D, P, q):
    """the component in its own place: ink = this component only (every arm has one component per crop); other ink = ignore"""
    y, x = q['y0'] + q['oy'], q['x0'] + q['ox']; sl = (slice(y, y + CR), slice(x, x + CR)); lab = np.full((HW, HW), 255, np.uint8); lab[D.A(q['win'])] = 0; m = comp(P, q)['mask']; h, w = m.shape
    assert (D.T(q['win'])[q['y0']:q['y0'] + h, q['x0']:q['x0'] + w][m] >= 128).all(); lab[q['y0']:q['y0'] + h, q['x0']:q['x0'] + w][m] = 1; return np.array(D.V(q['win'])[(slice(None),) + sl]), lab[sl].copy()
def host_crop(D, q):
    """the untouched host spot: the blank negatives shared by every arm"""
    y, x = q['hy0'] + q['oy'], q['hx0'] + q['ox']; sl = (slice(y, y + CR), slice(x, x + CR)); lab = np.full((HW, HW), 255, np.uint8); lab[D.A(q['host'])] = 0; return np.array(D.V(q['host'])[(slice(None),) + sl]), lab[sl].copy()
def plan_label(D, P, q):
    """labels of a planted crop, from the plan alone (the same for every family and its null): ink = component mask; blank = host blank >= 8 px from the component's teacher field >= 64; else ignore"""
    z = comp(P, q); h, w = z['mask'].shape; f = np.zeros((HW, HW), np.uint8); d = z['dil'] & (z['weight'] > 0); f[q['hy0']:q['hy0'] + h, q['hx0']:q['hx0'] + w] = np.where(d & ~ndi.binary_dilation(z['other'], iterations=3), z['tv'], 0)
    lab = np.full((HW, HW), 255, np.uint8); lab[D.A(q['host']) & (ndi.distance_transform_edt(f < 64) >= 8)] = 0; lab[q['hy0']:q['hy0'] + h, q['hx0']:q['hx0'] + w][z['mask']] = 1; y, x = q['hy0'] + q['oy'], q['hx0'] + q['ox']; return lab[y:y + CR, x:x + CR].copy()
def load_set(arm, cell, P, D):
    """-> dict: v (n,17,160,160) uint8, l (n,160,160) {0 blank, 1 ink, 255 ignore}, w windows, b bins, yx crop corner in the window (None: unknown, reader A only), st, tag. REAL / NEG come from the pack, others from a crop-set file (ingest.py, build.py)"""
    C = P['cells'][cell]['items']
    if arm in ('REAL', 'NEG'): r = [real_crop(D, P, a) if arm == 'REAL' else host_crop(D, a) for a in C]; return pack_set(D, arm, np.stack([a for a, _ in r]), np.stack([b for _, b in r]), [a['win' if arm == 'REAL' else 'host'] for a in C], [a['strength'] for a in C], [(a['y0'] + a['oy'], a['x0'] + a['ox']) if arm == 'REAL' else spot(a) for a in C])
    d = f"{P['dir']}/cs/{arm}_{cell}"; M = json.load(open(f'{d}.json')); assert M['arm'] == arm and M['cell'] == cell and M['plan_md5'] == P['md5'], 'crop set built for another plan'; assert md5f(f'{d}_vol.npy') == M['vol_md5']
    q = P['split']['cells'][cell]; assert {D.seg[w] for w in M['wins']} <= set(q['plant_segs']), 'planted outside the planting groups'; gs = M.get('gen_train_segs') or []; assert set(gs) <= set(q['gen_segs']), 'the generator was trained on segments the split does not list'
    return pack_set(D, arm, np.load(f'{d}_vol.npy', mmap_mode='r'), np.load(f'{d}_lab.npy'), M['wins'], M['bins'], M['yx'])
spot = lambda q: (q['hy0'] + q['oy'], q['hx0'] + q['ox'])
def pack_set(D, tag, v, l, w, b, yx): assert ((l == 1).any((1, 2)).all()) if tag != 'NEG' else not (l == 1).any(); return dict(tag=tag, v=v, l=l, w=w, b=b, yx=yx, st=norm_stats(D, w))
def take(Z, k): return {a: ([x[i] for i in k] if isinstance(x, list) else x if a == 'tag' else x[k]) for a, x in Z.items()}
def norm_stats(D, names, cache={}):
    """label-free: median / IQR of the untouched window's papyrus, all 17 layers"""
    for n in names:
        if n not in cache: v = np.asarray(D.V(n)[:, ::8, ::8])[:, D.P(n)[::8, ::8]]; a, m, b = np.percentile(v, [25, 50, 75]); cache[n] = (float(m), float(max(b - a, 1)))
    return np.array([cache[n] for n in names], np.float32)
def subset(bins, amount, quota4, seed):
    """nested: 1x < 2x < 4x are prefixes of one seeded order per bin. Plan items have the same order in every arm, so all arms use the same components."""
    if set(bins) == {'any'}: assert len(bins) >= amount; return sorted(int(i) for i in np.random.default_rng([seed, 9, 77]).permutation(len(bins))[:amount])      # set delivered without strength bins
    n4 = sum(quota4); k = [int(round(q * amount / n4)) for q in quota4]; k[0] += amount - sum(k); out = []
    for j, b in enumerate(BINS): ix = np.flatnonzero(np.array(bins) == b); assert len(ix) >= k[j], (b, len(ix), k[j]); out += list(ix[np.random.default_rng([seed, j, 77]).permutation(len(ix))[:k[j]]])
    return sorted(int(i) for i in out)
# ---------------------------------------------------------------- detector
def build_net(ch=(24, 48, 72, 96)):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    def blk(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.ModuleList([blk(a, b) for a, b in zip((NL,) + ch[:-1], ch)]); s.d = nn.ModuleList([blk(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(len(ch) - 1))]); s.o = nn.Conv2d(ch[0], 1, 1)
        def forward(s, x):
            h = []
            for i, b in enumerate(s.e): x = b(x if i == 0 else Fn.max_pool2d(x, 2)); h.append(x)
            h.pop()
            for b in s.d: x = b(torch.cat([Fn.interpolate(x, scale_factor=2.0, mode='nearest'), h.pop()], 1))
            return s.o(x)[:, 0]
    return Net()
def macs(net, n=TR):
    import torch
    t = [0]; hk = [m.register_forward_hook(lambda m, i, o: t.__setitem__(0, t[0] + m.weight[0].numel() * o[0].numel())) for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    net.eval()
    with torch.no_grad(): net(torch.zeros(1, NL, n, n))
    [h.remove() for h in hk]; return t[0] / 1e9
STEPS, BP, BN, LR, WD, WARM, SMOOTH = 1200, 8, 8, 1e-3, 1e-2, 100, .05
def batch(rng, pos, neg):
    """8 ink + 8 blank crops. Ink: the bin by the shipping mix, then a crop of that bin. Every draw uses a fixed number of random numbers, so the blanks, their order and all augmentation are the
    same at every amount and in every arm of a seed."""
    z = np.linspace(-1, 1, NL, dtype=np.float32)[:, None, None]; X = np.empty((BP + BN, NL, TR, TR), np.float32); Y = np.empty((BP + BN, TR, TR), np.uint8)
    for j in range(BP + BN):
        v, l, st, by = pos if j < BP else neg; u = rng.random(6); g, o, tl = rng.standard_normal(3) * .1; L = by[int(np.searchsorted(CMIX, u[0], 'right'))] if j < BP else by[0]; i = L[int(u[1] * len(L))]
        y, x = int(u[2] * (CR - TR + 1)), int(u[3] * (CR - TR + 1)); k = int(u[4] * 4); a = (v[i][:, y:y + TR, x:x + TR].astype(np.float32) - st[i][0]) / st[i][1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; b = l[i][y:y + TR, x:x + TR]
        a = np.rot90(a, k, axes=(1, 2)); b = np.rot90(b, k); X[j] = a[..., ::-1] if u[5] < .5 else a; Y[j] = b[..., ::-1] if u[5] < .5 else b
    return X, Y
CMIX = np.cumsum(MIX)[:2]
def by_bin(bins): return [np.arange(len(bins))] * 3 if set(bins) == {'any'} else [np.flatnonzero(np.array(bins) == b) for b in BINS]
def train(pos, neg, seed, steps=STEPS, device='cpu', log=None):
    """pos = (vol, lab, stats, indices per bin), neg = (.., [all]). Loss: BCE, ink and blank px weigh one half each per batch whatever their counts. No selection: the weights after the last step."""
    import torch, torch.nn.functional as Fn, math, time
    torch.manual_seed(seed); rng = np.random.default_rng([seed, 4242]); net = build_net().to(device).train(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD); t0 = time.time()
    for k in range(steps):
        for g in opt.param_groups: g['lr'] = LR * (min(1, (k + 1) / WARM) * .5 * (1 + math.cos(math.pi * k / steps)) + .01)
        X, Y = batch(rng, pos, neg); x = torch.from_numpy(X).to(device); y = torch.from_numpy(Y).to(device); z = net(x); ink = (y == 1).float(); bl = (y == 0).float()
        l = Fn.binary_cross_entropy_with_logits(z, ink * (1 - SMOOTH) + (1 - ink) * SMOOTH, reduction='none'); loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if k % 100 == 0 or k == steps - 1:
            assert math.isfinite(float(loss.detach())), 'loss not finite'; guard()
            if log: log(k, time.time() - t0)
    return net.eval()
def infer(net, x, st, device='cpu'):
    """(17,H,W) uint8 -> ink probability. 1024 windows: four 576 tiles, >= 64 px of context at every cut (receptive radius < 64), so identical to one pass but with 4x less memory"""
    import torch
    def go(a):
        with torch.no_grad(): return torch.sigmoid(net(torch.from_numpy(((np.asarray(a, np.float32) - st[0]) / st[1])[None]).to(device)))[0].float().cpu().numpy()
    if x.shape[1] != HW: return go(x)
    o = np.empty((HW, HW), np.float32); c = ((0, 0, 512), (448, 512, 1024))
    for y0, ya, yb in c:
        for x0, xa, xb in c: o[ya:yb, xa:xb] = go(x[:, y0:y0 + 576, x0:x0 + 576])[ya - y0:yb - y0, xa - x0:xb - x0]
    return o
# ---------------------------------------------------------------- scorer: unitscore.score's numbers from cached truth structures (equality asserted in the smoke)
def us(): return imp('unitscore', f'{A8}/unitscore.py')
def make_win(U, t, pap, C=72):
    """unitscore.Win without its file reads: the same statements on the pack's arrays (no window has a sup.npy)"""
    w = U.Win.__new__(U.Win); w.wd = None; w.t = t.astype(np.float32); inner = np.zeros(t.shape, bool); inner[C:HW - C, C:HW - C] = True; w.M0 = pap & inner; w.near = ndi.distance_transform_edt(~(w.t >= 64)) < 8; return w
def truth_units(U, w):
    ink, lab, ridge, unit, ids, nink = w.units(w.M0); blank = (w.t <= 64) & ~w.near & w.M0
    if ink.sum() < 500 or blank.sum() < 5000: return None
    pos = np.searchsorted(ids, unit[ridge]); nr = np.bincount(pos, minlength=len(ids)); keep = (ids > 0) & (nink >= 150) & (nr >= 20); new = np.full(len(ids), -1); new[keep] = np.arange(keep.sum()); n = int(keep.sum())
    ri = np.flatnonzero(ridge); ru = new[pos]; ii = np.flatnonzero(ink); iu = new[np.searchsorted(ids, unit[ink])]; ri, ru, ii, iu = ri[ru >= 0], ru[ru >= 0], ii[iu >= 0], iu[iu >= 0]; tv = w.t.ravel()[ii]
    return dict(n=n, ri=ri.astype(np.int32), ru=ru.astype(np.int32), ii=ii.astype(np.int32), iu=iu.astype(np.int32), blank=np.packbits(blank), tmed=np.array([np.median(tv[iu == u]) for u in range(n)]), uid=ids[keep])
smooth = lambda p: cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.5)
def rec_at(A, T, tau):
    d = cv2.dilate((A > tau).astype(np.uint8), np.ones((5, 5), np.uint8)).ravel(); return np.bincount(T['ru'], weights=d[T['ri']].astype(float), minlength=T['n']) / np.bincount(T['ru'], minlength=T['n'])
def rank_in(sb, v): return (np.searchsorted(sb, v, 'left') + np.searchsorted(sb, v, 'right')) / (2.0 * len(sb))
def unit_auc(A, T, sb): return np.bincount(T['iu'], weights=rank_in(sb, A.ravel()[T['ii']]), minlength=T['n']) / np.bincount(T['iu'], minlength=T['n'])   # per unit: P(ink px > blank px of the same window)
