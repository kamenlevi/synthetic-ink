"""lab keeplearn levers.py: the switches behind ftk.py. Nothing here runs unless a KL_ variable is set.
AUG   each crop is seen at a random depth and contrast. Views a / b of a painted pair get the SAME draw, so the pair still differs only in its ink. Real, blank and painted crops are treated alike.
        depth: shifted by up to +- 2 layers and stretched by up to +- 10 % about the middle layer (linear between layers, end layers repeated)
        contrast: x exp(N(0, .25)), and a smooth gain over depth, exp of a line through 3 random points (sd .15). No blur: the ink look sits in the finest pattern (lab learned DIAG 8cf1c55d).
        The reader's normalisation (median / IQR of the window) is not touched.
HARD  from a larger offer (stream DVA8: 13 blank crops, 16 painted pairs) the reader as it stands picks what it trains on: the 8 pairs and 8 blanks with the highest loss, after leaving out the 2 hardest pairs (likely invisible ink) and the hardest blank (likely ink the
        labels miss). Same number of crops of each kind as BASE, which takes the first 8 pairs and 8 blanks.
TAIL  mean of the weights over the last part of the run (KL.tail), BatchNorm statistics measured again on the last 12 batches."""
import os, json, numpy as np
VARS = [v for v in os.environ.get('KL_VARS', '').split(',') if v]; TAIL = float(os.environ.get('KL_TAIL', '0')); REPEAT = int(os.environ.get('KL_REPEAT', '0')); ON = bool(VARS or TAIL or REPEAT)
KNOWN = ('BASE', 'AUG', 'HARD'); NBN = 12; SHIFT, STRETCH, GAIN, CURVE = 2., .10, .25, .15; SKIP_P, SKIP_B = 2, 1
OFFER = {'DVA8': dict(real=range(0, 8), blank=[*range(8, 16), *range(16, 21)], pair0=21, pairs=16)}                                  # where the crops lie in a stream's batch
PAIR0 = {'DVA8': 21, **{s: 16 for s in ('DVA4', 'DVB4', 'U4R0', 'T4R0', 'FU5', 'BSL4', 'PUB_A', 'PUB_B')}, **{s: 10 ** 6 for s in ('AR', 'A40', 'PUBR', 'PUBQ')}}
class Rep:
    """from batch n on, the PAINTED pairs are those of batch k mod n, px for px (same outline, ink, place, turn); real and blank crops stay batch k's own"""
    def __init__(s, z, n, p0): s.z, s.n, s.p0 = z, n, p0
    def at(s, k):
        X, Y = s.z.at(k)
        if k >= s.n: x, y = s.z.at(k % s.n); X, Y = np.array(X), np.array(Y); X[s.p0:], Y[s.p0:] = x[s.p0:], y[s.p0:]
        return X, Y
def pair0(stream): return 16 if stream.startswith('NEW=') else PAIR0.get(stream, 10 ** 6)
def repeat(z, stream): return Rep(z, REPEAT, pair0(stream)) if REPEAT else z
def expand(stream, arms, stop):
    if REPEAT: pair0(stream) < 10 ** 6 or stop(f'{stream}: no painted pairs to repeat'); not VARS or stop('KL_REPEAT runs alone'); return {f'{a}.REP{REPEAT}': (s, None) for a, (s, _) in arms.items()}
    if not VARS: return arms
    len(arms) == 1 or stop('KL_VARS needs exactly one arm'); set(VARS) <= set(KNOWN) and len(set(VARS)) == len(VARS) or stop(f'unknown variant in {VARS}')
    (a, (s, log)), = arms.items(); key = 'NEW' if stream.startswith('NEW=') else stream; o = {}
    for v in VARS:
        if v == 'AUG': key == 'NEW' or key in PAIR0 or stop(f'{stream}: where its pairs start is not listed')
        if v == 'HARD':
            q = OFFER.get(key) or stop(f'{stream} makes no larger offer'); list(s) == list(range(16)) + list(range(q['pair0'], q['pair0'] + 16)) or stop('HARD is built for 8 real, 8 blank, 8 pairs')
        o[f'{a}.{v}'] = (list(range(53)) if v == 'HARD' else s, log if v == 'BASE' else None)
    return o
def draw(bseed, k, slots, pair0):
    """(n, 6) numbers a crop: shift, stretch, log gain, 3 curve points; keyed by the batch and the crop, or the pair for painted views"""
    return np.stack([(lambda r: np.r_[r.uniform(-SHIFT, SHIFT), r.uniform(-STRETCH, STRETCH), r.standard_normal() * GAIN, r.standard_normal(3) * CURVE])(np.random.default_rng([bseed, 870001, k, i if i < pair0 else 1000 + (i - pair0) // 2])) for i in slots]).astype(np.float32)
def augment(x, p, torch):
    """x (B, 17, H, W), p from draw -> the same crops at another depth and contrast"""
    p = torch.from_numpy(p).to(x.device); L = x.shape[1]; c = (L - 1) / 2; z = torch.arange(L, device=x.device, dtype=torch.float32)[None]; src = ((z - c) * (1 + p[:, 1:2]) + c + p[:, :1]).clamp(0, L - 1); i = src.floor().clamp(max=L - 2).long(); f = (src - i)[..., None, None]; ix = lambda q: q[..., None, None].expand(-1, -1, *x.shape[2:])
    y = x.gather(1, ix(i)) * (1 - f) + x.gather(1, ix(i + 1)) * f; u = z / (L - 1) * 2; j = u.floor().clamp(max=1).long().expand(len(x), -1); w = u - j; g = p[:, 3:6].gather(1, j) * (1 - w) + p[:, 3:6].gather(1, j + 1) * w; return y * torch.exp(g + p[:, 2:3])[..., None, None]
def crop_loss(u, y, smooth, torch):
    """per crop: the trainer's own loss, ink and blank px one half each; a crop without one kind is judged on the other alone"""
    import torch.nn.functional as F
    ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(u, ink * (1 - smooth) + (1 - ink) * smooth, reduction='none'); m = lambda w: (l * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1); hi, hb = ink.sum((1, 2)) > 0, bl.sum((1, 2)) > 0; return (m(ink) + m(bl)) / (hi.float() + hb.float()).clamp(min=1)
def choose(l, q, torch):
    """losses of all offered crops -> the slots HARD trains on (real as they are, blanks, pairs; pairs stay whole)"""
    l = np.asarray(l, np.float64); b = np.asarray(q['blank']); bo = b[np.argsort(-l[b], kind='stable')][SKIP_B:SKIP_B + 8]; pp = l[q['pair0']:q['pair0'] + 2 * q['pairs']].reshape(-1, 2).mean(1); po = np.argsort(-pp, kind='stable')[SKIP_P:SKIP_P + 8]
    return list(q['real']) + sorted(int(i) for i in bo) + [q['pair0'] + 2 * int(i) + d for i in sorted(po) for d in (0, 1)]
class Levers:
    def __init__(s, stream, arms, bseed, K, dev, pos, torch):
        s.arms, s.bseed, s.K, s.dev, s.pos, s.torch = arms, bseed, K, dev, pos, torch; key = 'NEW' if stream.startswith('NEW=') else stream; s.pair0 = pair0(stream); s.offer = OFFER.get(key); s.mean = {}; s.n = {a: 0 for a in arms}; s.last = {a: [] for a in arms}; s.curve = {a: [] for a in arms}; s.picked = {a: np.zeros(64, int) for a in arms}; s.used = sorted(pos, key=pos.get); s.HA = None
    def kind(s, a): return a.rsplit('.', 1)[1] if VARS else 'BASE'
    def start(s, k, x, stem):
        A = [a for a in s.arms if s.kind(a) == 'AUG']
        if not A: return
        sl = s.arms[A[0]][0]; q = s.torch.tensor([s.pos[i] for i in sl], device=x.device)
        with s.torch.no_grad(): X = augment(x[q], draw(s.bseed, k, sl, s.pair0), s.torch); s.HA = s.torch.cat([stem(X[j:j + 8, None]) for j in range(0, len(X), 8)])
    def crops(s, a, k, net, H, y, j):
        v = s.kind(a)
        if v == 'AUG': return s.HA, y[j]
        if v == 'HARD':
            net.body.eval()
            with s.torch.no_grad(): u = s.torch.cat([net.body(H[j][c:c + 8]) for c in range(0, len(j), 8)]); l = crop_loss(u, y[j], .05, s.torch).cpu().numpy()
            net.body.train(); c = choose(l, s.offer, s.torch); s.picked[a][c] += 1; j = s.torch.tensor([s.pos[i] for i in c], device=H.device)
        return H[j], y[j]
    def after(s, a, k, net, h, loss):
        s.curve[a].append(loss.detach())
        if not TAIL: return
        if k >= s.K - NBN: s.last[a].append(h.detach())
        if k >= int((1 - TAIL) * s.K):
            s.n[a] += 1
            with s.torch.no_grad():
                if a not in s.mean: s.mean[a] = {q: p.detach().clone() for q, p in net.body.named_parameters()}
                else: [m.add_(p.detach() - m, alpha=1 / s.n[a]) for m, p in zip(s.mean[a].values(), net.body.parameters())]
    def tail_net(s, a, net):
        import copy
        m = copy.deepcopy(net); B = [q for q in m.body.modules() if isinstance(q, s.torch.nn.BatchNorm2d)]
        with s.torch.no_grad():
            for q, p in m.body.named_parameters(): p.copy_(s.mean[a][q])
            mo = [q.momentum for q in B]
            for q in B: q.reset_running_stats(); q.momentum = None                                                                 # plain mean over the 12 batches
            m.body.train(); [m.body(h) for h in s.last[a]]
            for q, v in zip(B, mo): q.momentum = v
        return m
    def save(s, arms, N, tag, info, md5f):
        for a in arms:
            c = [round(float(v), 5) for v in s.torch.stack(s.curve[a]).cpu()]; rec = dict(info, arm=a, levers=dict(vars=VARS, tail=TAIL, repeat=REPEAT, code=md5f(os.path.abspath(__file__))), curve=c, picked=s.picked[a].tolist() if s.kind(a) == 'HARD' else None); json.dump(rec, open(tag(a) + '.levers.json', 'w'))
            if TAIL: m = s.tail_net(a, N[a]); f = tag(a + '.TAIL'); s.torch.save({q: v.cpu() for q, v in m.state_dict().items()}, f + '.pt'); json.dump(dict({q: v for q, v in rec.items() if q != 'curve'}, arm=a + '.TAIL', steps_averaged=s.n[a], weights=md5f(f + '.pt')), open(f + '.json', 'w'), indent=1)
