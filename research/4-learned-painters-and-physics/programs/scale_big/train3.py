"""train.py (lab scale-BIG): one endless stream in the fair made-up world (fw.py, lab scale-NET's F0). No crop is ever repeated. 1x = 320 crops (lab scale128's library count). Scored at each doubling with an averaged copy.

twin: half of the crops are the SAME papyrus and noise without ink (balanced twins), the loss is unchanged"""
import os; os.environ.update(OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1'); import sys, json, time, copy, math, resource; import torch, torch.nn.functional as F, fw, big2 as big, big3, wide
o = dict(arm='A_small', kw={}, seed=0, mx=64, G=4, n=4, K=2, lr=2e-3, test='LABS/scale_net/big/F0.pt', twin=False, train='', sched='sqrt', opt='adamw', thr=1, warm=20, t0=100, wd=.02, minutes=400, tests=0, own=False); name = sys.argv[1]; o.update(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}); torch.set_num_threads(o['thr']); ONE = 320
def norm(x, r): sd = r.std((1, 2, 3, 4), keepdim=True); m = r.mean((1, 2, 3, 4), keepdim=True); return (x - m) / sd, (r - m) / sd
TF = torch.load(o['test'], map_location='cpu'); cfg = TF['cfg']
def draw(G, n, K, g):
    if o['train']: x, m, r = wide.world(G, n, K, g, o['train']); return *norm(x, r), m
    if not o['twin']: x, m, r, _, _ = fw.world(G, n, K, g, cfg); return *norm(x, r), m
    s = g.get_state(); x, m, r, _, _ = fw.world(G, n, K, g, cfg); e = g.get_state(); g.set_state(s); y = fw.world(G, n, K, g, dict(cfg, amp=0., gam=0.))[0]; g.set_state(e); h = n // 2; i = torch.arange(h); x = torch.cat([x[:, i], y[:, i]], 1); m = torch.cat([m[:, i], m[:, i] * 0], 1); return *norm(x, r), m
class Today(torch.nn.Module):
    """SCALE128's switch-off copy of today's reader, half width as in its tables"""
    def __init__(s, gn):
        super().__init__(); sys.path.insert(0, 'LABS/scale128/code'); import reader128; s.m = reader128.Reader128(width=o['kw'].get('width', .5), norm='gn' if gn else 'bn')
    def forward(s, x, r): G, n = x.shape[:2]; return s.m(x.flatten(0, 1)).view(G, n, *x.shape[-2:])
def loss_of(z, m): l = F.binary_cross_entropy_with_logits(z, m, reduction='none'); return .5 * (l * m).sum() / m.sum() + .5 * (l * (1 - m)).sum() / (1 - m).sum()
torch.manual_seed(o['seed']); net = Today(o['arm'] == 'today_gn') if o['arm'].startswith('today') else (big3.Big3 if o['own'] else big.Big)(**{**big.SIZES[o['arm']], **o['kw']}); ema = copy.deepcopy(net).eval(); 
use = [dict(params=list(net.parameters()), base=o['lr'], weight_decay=o['wd'])] if o['arm'].startswith('today') else (big3 if o['own'] else big).groups(net, {**big.SIZES[o['arm']], **o['kw']}, o['lr'], o['wd'])
opt = torch.optim.AdamW(use, lr=o['lr'], weight_decay=o['wd'], betas=(.9, .98)); g = torch.Generator().manual_seed(1000 + o['seed'])
T = (*norm(TF['x'], TF['r'][:, :o['K']]), TF['m'].clone()); T = tuple(a.clone() for a in T); del TF; TX = {k: [(*norm(x, r), m) for x, m, r in [wide.world(150, 2, o['K'], torch.Generator().manual_seed(50 + i), k)]][0] for i, k in enumerate(('bright', 'fibre', 'rough', 'broad'))} if o['train'] else {}; T16 = [(*norm(x, r), m) for x, m, r in [fw.world(100, 16, o['K'], torch.Generator().manual_seed(6), cfg)[:3]]][0]
def score(q, D, roll=False, by=0):
    x, r, m = D; p = []
    if by: k = x.shape[1] // by; x, m, r = x.reshape(-1, by, *x.shape[2:]), m.reshape(-1, by, *m.shape[2:]), r.repeat_interleave(k, 0)
    with torch.no_grad():
        c = max(1, 16 // x.shape[1]); r = r.roll(1, 0) if roll else r; [p.append(q(x[i:i + c], r[i:i + c])) for i in range(0, len(x), c)]
    z = torch.cat(p); a = fw.auc(z.reshape(-1, 256), m.reshape(-1, 256)).view(m.shape[:2]).nanmean(1); return a.view(-1, k).mean(1) if by else a
bs = o['G'] * o['n']; at = {max(1, ONE * 2 ** i // bs): 2 ** i for i in range(20) if 2 ** i <= o['mx']}; end = max(at); t1 = time.time(); run, keep = 0., {}; f = open(f'../out/{name}.jsonl', 'a'); say = lambda **k: [w(json.dumps(k) + '\n') for w in (f.write, sys.stdout.write)] and (f.flush(), sys.stdout.flush()); say(name=name, M=round(big.size(net) / 1e6, 2), **o)
for s in range(1, end + 1):
    k = min(1, s / o['warm']) * (min(1, (o['t0'] / s) ** .5) if o['sched'] == 'sqrt' else 1)
    for q in opt.param_groups: q['lr'] = q['base'] * k
    x, r, m = draw(o['G'], o['n'], o['K'], g); l = loss_of(net(x, r), m); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); b = (1 - 1 / s) ** 8; run = .98 * run + .02 * float(l.detach())
    with torch.no_grad(): [p.lerp_(q, 1 - b) if p.is_floating_point() else p.copy_(q) for p, q in zip(ema.state_dict().values(), net.state_dict().values())]
    if s in at:
        a, c16, w = score(ema, T), score(ema, T16), score(ema, T, True); c = c16 - score(ema, T16, by=2); keep[f'at16_{at[s]}'] = c16; keep[at[s]] = a; torch.save(keep, f'../out/{name}.pt'); X = {k: score(ema, v) for k, v in TX.items()}; [keep.__setitem__(f'{k}_{at[s]}', v) for k, v in X.items()]; torch.save(keep, f'../out/{name}.pt'); say(dose=at[s], score=round(float(a.mean()), 4), se=round(float(a.std() / len(a) ** .5), 4), at16=round(float(c16.mean()), 4), memory_gain=round(float(c.mean()), 4), wrong_scroll=round(float(w.mean()), 4), **{k: round(float(v.mean()), 4) for k, v in X.items()}, loss=round(run / (1 - .98 ** s), 4), sec=round(time.time() - t1), cpu=round(time.process_time()), MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20, step=s)
    if time.time() - t1 > o['minutes'] * 60: say(stopped='time', step=s); break
