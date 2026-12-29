"""kill.py (lab scale128): the test page 15638cb8 + Amendment 1 09efabde. Do ever-new ink looks and a bigger reader help on REAL ink? Short fine-tunes of the finished PUB readers on this Mac's GPU.
Trained on bare papyrus of half P4A (kit_P4B, the painter lab's own host windows), scored on half P4B's clear letters. the painter lab's stream, pins, loss and learning rate come from ftr.py / probe.py, md5 pinned, unchanged.
  test                          self-checks on the feed, the bigger reader, the loop, the scores and the words (made-up scores; no letter of half P4B)
  train START K OUT [ARM ...]   -> OUT/<ARM>_p<START>.pt / .json; needs the GPU's turn (or DEV=cpu); no letter, no score
  speed LOG                     steps that fit the slot, by Amendment 1
  score OUT GO                  every reader on half P4B's clear letters and on fresh painted ones -> OUT/SCORES.npz; refuses without the judge's line in GO
  read OUT                      the words"""
import sys, os
LB = 'LABS/'; ME = f'{LB}/scale128'; sys.path[:0] = [f'{ME}/code', f'{LB}/redteam/gpu']
import wallreal as W, ftr as T; Q = T.Q                                                    # wallreal sets one CPU thread; ftr brings the painter lab's stream (probe.py)
import json, math, time, re, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
N, G2 = 128, 32; stop = W.stop; MY = os.path.abspath(__file__); P4 = Q.P4D; KIT = dict(A=f'{P4}/kits/kit_P4A', B=f'{P4}/kits/kit_P4B'); HOSTS = f'{P4}/g2/HOSTS_P4v3.npz'          # side A = letters of half P4B, side B = half P4A
PINS = {W.__file__: '8dd8ee53d0cd163c0413d6831227500a', T.__file__: 'fe7c4dc66c02c12fba63fbd082613093', W.BANK: 'be916f654a262a4170886c9ea559813e'}; STARTS = (511, 512, 513); R0 = list(range(16))
SLOT = dict(BASE=list(range(32)), ONELOOK=R0 + list(range(32, 40)) + list(range(48, 56)), LOOKS=R0 + list(range(40, 48)) + list(range(48, 56))); SLOT['BIGLOOKS'] = SLOT['LOOKS']; ARMS = tuple(SLOT); CAP = 2670.
# ---------------------------------------------------------------- THE ONE LOOK: lab fine's clear ink, SIDE B's column only (READ_CLEAR.txt, FINE_SPEC.md 2), layers 0-16. Brightness in grey, zero where its interval holds zero below layer 6
BRIGHT = (0, 0, 0, 0, 0, 0, .22, 1.69, 3.23, 3.81, 3.30, 1.96, .79, 0, 0, 0, 0)
FINE = (0, .008, .023, .028, .029, .043, .060, .088, .121, .161, .165, .168, .165, .138, .114, .095, .078)          # log of the amplitude of what a 2 px blur removes, letter over bare papyrus
MIDB = (0, 0, .013, .018, .018, .024, .023, .031, .055, .080, .082, .085, .111, .101, .090, .089, .078)              # the same for 2 to 4 px
ONE = dict(bright=1., gain=1., dz=0., spread=1., half=13.5, soft=4., edge=1., rim=.3, new=.25, fade=0.)
# ---------------------------------------------------------------- FAMILY: every letter draws its own
def family(r):
    """bright, gain: times the measured one | dz, spread: layers moved, depth stretched | half, soft: where inside the stroke the fine detail reaches half, how sharply | edge: border blur, px
    rim: brightness at the border against the middle | new: share of new grain instead of the papyrus' own | fade: unevenness along the stroke"""
    return dict(bright=float(np.clip(np.exp(r.normal(0, .7)), .25, 4)), gain=0. if r.random() < .15 else float(np.clip(np.exp(r.normal(0, .55)), .3, 3)), dz=float(r.uniform(-3, 3)), spread=float(np.clip(np.exp(r.normal(0, .3)), .5, 2)),
                half=float(r.uniform(0, 22)), soft=float(r.uniform(1, 6)), edge=float(r.uniform(.5, 3)), rim=float(r.uniform(.1, 1.3)), new=float(r.uniform(0, .6)), fade=float(r.uniform(0, .6)))
def parts(B):
    """(17,128,128) -> grey, fine and middle detail, layers last"""
    a = np.ascontiguousarray(np.moveaxis(B, 0, -1)).astype(np.float32); g = cv2.GaussianBlur(a, (0, 0), 2.); return a, a - g, g - cv2.GaussianBlur(a, (0, 0), 4.)
def paint(a, f, m, sd, L, r):
    """ink of look L under the signed distance sd (<= 0 inside), on the bare piece a -> (17,128,128) uint8"""
    d = -sd; lay = np.arange(17); z = 9.5 + (lay - 9.5 - L['dz']) / L['spread']; bz, fz, mz = (np.interp(z, lay, t).astype(np.float32) for t in (BRIGHT, FINE, MIDB)); sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    n = r.standard_normal((N, N, 17), dtype=np.float32); u = r.standard_normal((N, N), dtype=np.float32); shade = sg(d / L['edge']) * (L['rim'] + (1 - L['rim']) * sg((d - 6) / 1.5)); deep = 1.6 * sg((d - L['half']) / L['soft']) * (d > 0)          # 1.6 = its value deep inside over its mean on clear letters
    if L['fade']: u = cv2.GaussianBlur(u, (0, 0), 14.); u = np.exp(L['fade'] * u / u.std()); shade, deep = shade * u, deep * u
    gf = np.exp(deep[..., None].astype(np.float32) * fz * L['gain']) - 1; gm = np.exp(deep[..., None].astype(np.float32) * mz * L['gain']) - 1; own = gf * (1 - L['new']); out = a + shade[..., None].astype(np.float32) * bz * L['bright'] + own * f + gm * m
    if L['new'] and L['gain']: n = cv2.GaussianBlur(n, (0, 0), .6); n -= cv2.GaussianBlur(n, (0, 0), 2.); out += np.sqrt(np.maximum((1 + gf) ** 2 - (1 + own) ** 2, 0)) * n * (f.std((0, 1)) / n.std((0, 1)))
    return np.moveaxis(W.u8(out), -1, 0)
def outline(lab, r, S=208):
    """a bank letter at real size: 1.3 to 2.2 x, turned up to 12 degrees, widened by 8 to 20 px (fitted to side B's own depth curve, largest gap .033) -> signed distance (128,128)"""
    ys, xs = np.nonzero(lab)
    for _ in range(12):
        i = r.integers(len(ys)); A = cv2.getRotationMatrix2D((float(xs[i]), float(ys[i])), float(r.uniform(-12, 12)), float(r.uniform(1.3, 2.2))); A[:, 2] += (S / 2 - xs[i] + r.uniform(-30, 30), S / 2 - ys[i] + r.uniform(-30, 30))
        sd = W.sdist(W.sdist(cv2.warpAffine(lab.astype(np.float32), A, (S, S)) > .5) <= r.uniform(8, 20))[40:-40, 40:-40]
        if .08 < (sd[W.MID] <= 0).mean() < .92: break
    return sd
def bank(): o = []; W.pages(W.BANK, 'lab', 30000, lambda i, a: (o.append(np.packbits(a, axis=-1)), np.zeros(1))[1]); return np.concatenate(o)
def stats(side, wins):
    """median and IQR of every 8th papyrus px of the untouched window, as px.norm_stats"""
    f = f'{ME}/out/KILL_STATS_{side}.json'; J = json.load(open(f)) if os.path.exists(f) else {}; todo = sorted(set(wins) - set(J))
    if todo:
        st = json.load(open(f'{KIT[side]}/STORES.json'))['stores']; sv, pb = (np.load(f'{KIT[side]}/{x}_0.npy', mmap_mode='r') for x in ('sv', 'pap'))
        for w in todo: i = st[w][1]; q = np.asarray(sv[i][:, ::8, ::8])[:, np.unpackbits(np.asarray(pb[i][::8]), axis=-1).astype(bool)[:, ::8]]; a, m, b = np.percentile(q, [25, 50, 75]); J[w] = (float(m), float(max(b - a, 1)))
        json.dump(J, open(f, 'w'))
    return np.array([J[w] for w in wins], np.float32)
# ---------------------------------------------------------------- feed
class Feed:
    """at(k) -> 24 crops: 0-7 ONELOOK, 8-15 LOOKS (same letters, spots, augmentation), 16-23 their unpainted twins. Depends on the start and k only; no outline twice within 3,750 steps"""
    def __init__(s, start):
        s.start = start; H = sorted(set(np.load(HOSTS)['host'].astype(str))); st = json.load(open(f"{KIT['B']}/STORES.json"))['stores']; s.wins = H; s.row = [st[w][1] for w in H]; s.st = stats('B', H); s.sv = np.load(f"{KIT['B']}/sv_0.npy", mmap_mode='r'); t_, p_ = (np.load(f"{KIT['B']}/{x}_0.npy", mmap_mode='r') for x in ('t', 'pap')); s.ok, s.pos = [], []
        for i in s.row:
            t = np.asarray(t_[i]); ok = (t <= 64) & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & np.unpackbits(np.asarray(p_[i]), axis=-1).astype(bool); I = cv2.integral(ok.astype(np.uint8)); s.ok.append(np.packbits(ok, axis=-1)); s.pos.append(np.argwhere(((I[N:, N:] - I[:-N, N:] - I[N:, :-N] + I[:-N, :-N]) >= .97 * N * N)[::4, ::4]) * 4)          # px.allow_of's own rule
        s.use = [i for i in range(len(H)) if len(s.pos[i])]; s.bank = bank(); s.order = np.random.default_rng([893900, start]).permutation(len(s.bank))
    def spot(s, r): i = s.use[r.integers(len(s.use))]; y, x = s.pos[i][r.integers(len(s.pos[i]))]; return i, int(y), int(x)
    def at(s, k):
        X, Y = np.empty((24, 17, N, N), np.float32), np.empty((24, N, N), np.uint8); z = np.linspace(-1, 1, 17, dtype=np.float32)[:, None, None]
        for j in range(8):
            r = np.random.default_rng([893901, s.start, k, j]); sd = outline(np.unpackbits(s.bank[s.order[(8 * k + j) % len(s.order)]], axis=-1).astype(bool), r); i, y, x = s.spot(r); B = np.array(s.sv[s.row[i], :, y:y + N, x:x + N]); ok = np.unpackbits(s.ok[i][y:y + N], axis=-1).astype(bool)[:, x:x + N]; a = parts(B); g, o, tl = r.standard_normal(3) * .1; q, fl = int(r.integers(4)), r.random() < .5
            own = family(np.random.default_rng([893902, s.start, k, j])); lab = np.full((N, N), 255, np.uint8); lab[ok & (sd >= 8)] = 0; lab[ok & (sd <= 0)] = 1; twin = np.where(ok, 0, 255).astype(np.uint8)
            for c, v, l in ((j, paint(*a, sd, ONE, np.random.default_rng([893903, s.start, k, j])), lab), (8 + j, paint(*a, sd, own, np.random.default_rng([893903, s.start, k, j])), lab), (16 + j, B, twin)):
                v = np.rot90((v.astype(np.float32) - s.st[i][0]) / s.st[i][1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z, q, axes=(1, 2)); l = np.rot90(l, q); X[c] = v[..., ::-1] if fl else v; Y[c] = l[..., ::-1] if fl else l          # px.batch's own augmentation, one draw for all three
        return X, Y
class Plus:
    """the painter lab's stream (slots 0-31), then mine (32-55)"""
    def __init__(s, z, feed): s.z, s.f = z, feed
    def at(s, k): X, Y = s.z.at(k); x, y = s.f.at(k); return np.concatenate([X, x]), np.concatenate([Y, y])
# ---------------------------------------------------------------- the bigger reader: today's plus an add-on that starts at exactly zero
class Block(nn.Module):
    """7 x 7 depthwise, channel norm, 4 x wide, response set against the whole crop's, residual"""
    def __init__(s, w): super().__init__(); s.d = nn.Conv2d(w, w, 7, padding=3, groups=w); s.g = nn.Parameter(torch.ones(1, w, 1, 1)); s.a = nn.Conv2d(w, 4 * w, 1); s.c = nn.Parameter(torch.zeros(1, 4 * w, 1, 1)); s.b = nn.Conv2d(4 * w, w, 1)
    def forward(s, x):
        h = s.d(x); h = (h - h.mean(1, keepdim=True)) * s.g / torch.sqrt(h.var(1, keepdim=True) + 1e-5); h = F.gelu(s.a(h)); e = torch.sqrt((h * h).mean((2, 3), keepdim=True) + 1e-6); return x + s.b(h + s.c * h * e / (e.mean(1, keepdim=True) + 1e-6))
class Addon(nn.Module):
    """raw 17 layers -> 96 learned filters; each 4 px cell keeps their mean (brightness) and their log energy (fine detail), as such and against the crop's own quiet part -> 7 blocks at 32 x 32 -> one number a px"""
    def __init__(s, w=416, depth=7, c=96):
        super().__init__(); s.f = nn.Conv2d(17, c, 5, padding=2, bias=False); s.q = nn.Conv2d(2 * c, 1, 1); s.p = nn.Conv2d(4 * c, w, 1); s.t = nn.ModuleList([Block(w) for _ in range(depth)]); s.o = nn.Conv2d(w, 16, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, x):
        h = s.f(x); h = torch.cat([F.avg_pool2d(h, 4), .5 * torch.log(F.avg_pool2d(h * h, 4) + 1e-3)], 1); a = torch.softmax(s.q(h).flatten(2), 2).view(len(x), 1, G2, G2); h = s.p(torch.cat([h, h - (h * a).sum((2, 3), keepdim=True)], 1))
        for b in s.t: h = b(h)
        return F.pixel_shuffle(s.o(h), 4)[:, 0]
def grow(n, seed): torch.manual_seed(seed); n.addon = Addon(); return n
def out(n, x, h=None): u = n.body(n.stem(x[:, None]) if h is None else h); return u + n.addon(x) if hasattr(n, 'addon') else u
size = lambda n: sum(p.numel() for p in n.parameters())
# ---------------------------------------------------------------- training: ftr.py's loop, loss, optimiser and learning rate, with my slots, the cap and the add-on
def loss_of(u, y, mine, px):
    ink, bl = (y == 1).float(), (y == 0).float()
    if mine: ink = torch.cat([ink[:16], ink[16:24] * CAP / ink[16:24].sum((1, 2), keepdim=True).clamp(min=CAP), ink[24:]])          # Amendment 1, 2
    l = F.binary_cross_entropy_with_logits(u, (y == 1).float() * (1 - 2 * px.SMOOTH) + px.SMOOTH, reduction='none'); return .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
def fit(z, start, K, outd, arms, px, reader, DEV, logs=None):
    """z.batch(None) -> 56 crops; reader() -> a fresh copy of the start. Every arm on the same steps"""
    N_, O, tail, same, diff = {}, {}, {a: [] for a in arms}, [0, 0, 0], []; tag = lambda a: f'{outd}/{a}_p{start}'; t0 = time.time(); marks = []
    for a in arms:
        n = reader(); n = (grow(n, start) if a == 'BIGLOOKS' else n).to(DEV); [p.requires_grad_(False) for p in n.stem.parameters()]; N_[a] = n; O[a] = torch.optim.AdamW([p for p in n.parameters() if p.requires_grad], lr=px.LR, weight_decay=px.WD)
    ref = reader().to(DEV).eval(); used = sorted({i for a in arms for i in SLOT[a]}); pos = {i: j for j, i in enumerate(used)}; stem = N_[arms[0]].stem
    for k in range(K):
        X, Y = z.batch(None)
        if logs and k < min(T.LOGN, len(logs)): c, d = T.against(logs[k], X[SLOT['BASE']], Y[SLOT['BASE']]); same[c] += 1; c == 2 and diff.append(dict(k=k, **d)); same[2] <= T.ALLOW or stop(f"BASE is not today's recipe: {same[2]} batches differ from the pod's log")
        x, y = (torch.from_numpy(np.ascontiguousarray(q[used])).to(DEV) for q in (X, Y))
        if k == 0:                                                                                          # control 3: every arm is the untouched PUB reader before its first step
            with torch.no_grad(): r0 = out(ref, x[:8]); [torch.equal(r0, out(N_[a].eval(), x[:8])) or stop(f'{a} does not start as PUB') for a in arms]; print('every arm starts exactly as the untouched reader', flush=True)
            [N_[a].train() for a in arms]; del ref
        with torch.no_grad(): H = torch.cat([stem(x[j:j + 8, None]) for j in range(0, len(x), 8)])
        for a in arms:
            j = torch.tensor([pos[i] for i in SLOT[a]], device=DEV); lr = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
            for g in O[a].param_groups: g['lr'] = lr
            l = loss_of(out(N_[a], x[j], H[j]), y[j], a != 'BASE', px); O[a].zero_grad(set_to_none=True); l.backward(); O[a].step()
            if k >= int(.9 * K): tail[a].append(l.detach())
        if k % 50 == 49 or k == K - 1:
            v = {a: round(float(tail[a][-1] if tail[a] else l), 4) for a in arms}; all(math.isfinite(q) for q in v.values()) or stop('loss not finite'); marks.append((k + 1, time.time() - t0)); p = marks[-2] if len(marks) > 1 else (0, 0.); print(f'start {start} step {k + 1}: {(marks[-1][1] - p[1]) / (marks[-1][0] - p[0]):.3f} s a step, BASE against the pod log (equal, near, OTHER) {same}', f'{torch.mps.driver_allocated_memory() / 1e9:.1f} GB GPU' if DEV == 'mps' else '', W.clock(), flush=True)
    for a in arms:
        f = tag(a); torch.save({q: v.cpu() for q, v in N_[a].state_dict().items()}, f + '.pt'); json.dump(dict(arm=a, start=start, K=K, device=DEV, size=size(N_[a]), loss=float(torch.stack(tail[a]).mean()), match=same, differing=diff, letters=8 * K if a != 'BASE' else None, weights=W.md5f(f + '.pt'), code=W.md5f(MY), sec=time.time() - t0), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    print('TRAIN DONE', start, W.clock(), {a: round(float(torch.stack(tail[a]).mean()), 4) for a in arms}, flush=True); return N_
def pins(): [W.md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in PINS.items()]; Q.pins()
def cmd_train(start, K, outd, *only):
    start, K = int(start), int(K); DEV = os.environ.get('DEV', 'mps'); arms = [a for a in ARMS if not only or a in only]; os.makedirs(outd, exist_ok=True); start in STARTS or stop('start')
    if all(os.path.exists(f'{outd}/{a}_p{start}.json') for a in arms): print('done already'); return
    pins(); R2, px, a2, _ = Q.frozen(); z = Q.build('DVB4', start, px, a2, R2); feed = Feed(start); print(f'built: {len(feed.use)} windows with bare spots, {sum(map(len, feed.pos))} spots on a 4 px grid, {len(feed.bank)} outlines, {W.clock()}', flush=True); z = R2.C.Ahead(Plus(z, feed), int(os.environ.get('HELP', '4')), K); log = Q.LOG('r3-dvb4', 'DVB4').replace('SEED', str(start))
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.25)
    fit(z, start, K, outd, arms, px, lambda: Q.reader(start, px, a2, torch), DEV, json.load(open(log))['batches'] if os.path.exists(log) else None)
def cmd_speed(log, slot=8100):
    t = open(log).read(); s = float(re.findall(r'step 150: ([0-9.]+) s a step', t)[-1]) * .5 + float(re.findall(r'step 100: ([0-9.]+) s a step', t)[-1]) * .5; b = float(re.findall(r'outlines, ([0-9]+) s', t)[-1]); ok = [k for k in (2000, 1500, 1000, 750) if 3 * (b + 60 + k * s) <= slot]; print(f'{s:.3f} s a step (steps 51-150), {b:.0f} s to build; three starts fit with K = {ok[0] if ok else "NONE of 2000, 1500, 1000, 750: next line of Amendment 1"}')
# ---------------------------------------------------------------- scores on half P4B: clear letters, and fresh painted ones on its far bare spots
def clear(side): Z = np.load(f'{LB}/fine/big/FM_clear{side}.npz'); w = Z['win'].astype(str); return dict(sd=Z['sd'], bad=Z['bad'], win=w, place=Z['place'].astype(str), seg=np.array([x.split('_')[1] for x in w]), i=np.arange(len(w)))
def readers(outd, px, a2):
    F_ = Q.F; o = {(a, s): f'{outd}/{a}_p{s}.pt' for a in ARMS for s in STARTS if os.path.exists(f'{outd}/{a}_p{s}.pt')}; o |= {('PUB', s): f"{F_}/data/pod_out/{Q.PUB[s][0]}/out/T3__MB__0B__s{s}.pt" for s in STARTS} | {('DVB4 full', s): f'{F_}/data/pod_out/r3-dvb4-{s}/out/T3__DVB4__0B__s{s}.pt' for s in STARTS}
    for s in STARTS: q = [f'{F_}/data/pod_out/p4-pubr-{s}/out/{x}' for x in (os.listdir(f'{F_}/data/pod_out/p4-pubr-{s}/out') if os.path.isdir(f'{F_}/data/pod_out/p4-pubr-{s}/out') else []) if x.endswith('.pt')]; len(q) == 1 and o.update({('PUBR full', s): q[0]})
    return o
def load(f, big, px, a2, DEV): n = px.build_net(a2.NETS['HS']); n = grow(n, 0) if big else n; n.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); return n.to(DEV).eval()
def measure(n, X, st, masks, DEV, bs=16):
    """mean blurred chance of ink under each mask list, one pass a piece"""
    o = [np.full(len(X), np.nan) for _ in masks]
    for a in range(0, len(X), bs):
        with torch.no_grad(): u = out(n, torch.from_numpy((X[a:a + bs].astype(np.float32) - st[a:a + bs, 0, None, None, None]) / st[a:a + bs, 1, None, None, None]).to(DEV)).cpu().numpy()
        for j in range(len(u)):
            p = W.blur(W.sig(u[j]))
            for m, q in zip(masks, o): q[a + j] = p[m[a + j]].mean() if m[a + j].any() else np.nan
    return o
def planted(E, far):
    """fresh letters of my family on the far bare spots: outlines and looks no arm trained on (another seed), spots of the scored half"""
    b = bank(); r0 = np.random.default_rng(893950); k = r0.choice(len(b), len(E['i']), replace=False); SD = []; X = np.empty_like(far)
    for i in range(len(far)): r = np.random.default_rng([893951, i]); sd = outline(np.unpackbits(b[k[i]], axis=-1).astype(bool), r); SD.append(sd); X[i] = paint(*parts(far[i]), sd, family(r), r)
    return np.stack(SD), X
def cmd_score(outd, go):
    t = open(go).read(); all(x in t for x in ('[the judge]', 'KILL TEST MAY BE READ', W.md5f(f'{ME}/FILED_KILL.md'), W.md5f(MY))) or stop("the judge's line is not in the GO file"); pins(); DEV = os.environ.get('DEV', 'mps'); R2, px, a2, _ = Q.frozen(); E = clear('A'); n = len(E['i']); st = stats('A', E['win']); A = np.load(f'{LB}/fine/big/F_clearA.npy', mmap_mode='r'); host = set(np.load(HOSTS)['host'].astype(str)); set(E['win']) & host and stop('a scored window is one that an arm paints on')
    all(Q.even(p) for p in E['place']) or stop('an odd place'); let, near, far = (np.array(A[:, j]) for j in (0, 1, 2)); SD, fp = planted(E, far); M = [(q <= 0) & W.MID & ~E['bad'] for q in E['sd']]; MF = [(q <= 0) & W.MID for q in SD]; R = readers(outd, px, a2); S = {}
    for (a, s), f in R.items(): m = load(f, a == 'BIGLOOKS', px, a2, DEV); S[f'{a}|{s}|letter'], = measure(m, let, st, [M], DEV); S[f'{a}|{s}|near'], = measure(m, near, st, [M], DEV); S[f'{a}|{s}|paint'], = measure(m, fp, st, [MF], DEV); S[f'{a}|{s}|far'], = measure(m, far, st, [MF], DEV); print('scored', a, s, W.clock(), flush=True)
    np.savez(f'{outd}/SCORES.tmp.npz', **S, place=E['place'], seg=E['seg'], win=E['win'], px=np.array([m.sum() for m in M]), pxf=np.array([m.sum() for m in MF])); os.replace(f'{outd}/SCORES.tmp.npz', f'{outd}/SCORES.npz')
# ---------------------------------------------------------------- words
RUNGS = (('ONELOOK', 'BASE', 'better paint and real stroke width'), ('LOOKS', 'ONELOOK', 'variety'), ('BIGLOOKS', 'LOOKS', 'size'))
def table(Z, ink, bare, px_, title, arms, say=print, seed=893960):
    """AUC per arm and start, and the redraws of places and of segments"""
    f = Z[px_] >= 50; w = W.even(Z['place'], f); D = W.draws(Z['place'], Z['seg'], seed=seed, f=f); V, B = {}, {}; say(f'\n{title}: {int(f.sum())} pieces, {len(set(Z["place"][f]))} places, {len(set(Z["seg"][f]))} segments; how often ink beats bare papyrus (chance .500)')
    for a in arms: x = [(Z[f'{a}|{s}|{ink}'], Z[f'{a}|{s}|{bare}']) for s in STARTS if f'{a}|{s}|{ink}' in Z]; V[a] = np.array([W.auc(p, q, w, w, Z['win']) for p, q in x]); B[a] = [np.mean([W.boot_auc(p, q, d, Z['win']) for p, q in x], 0) for d in D]; say(f'   {a:10s} {V[a].mean():.4f}   starts {np.round(V[a], 4).tolist()}')
    return V, B
def gap(V, B, a, b, s2, t): return float((V[a] - V[b]).mean()), t * float(np.sqrt(max(np.var(x - y) for x, y in zip(B[a], B[b])) + s2 / len(STARTS)))
def words(Z, say=print):
    arms = [a for a in ARMS if f'{a}|{STARTS[0]}|letter' in Z]; len(set(Z['place'])) >= 8 or stop('TOO FEW places'); R = [(a, b, c) for a, b, c in RUNGS if a in arms and b in arms] or [('BIGLOOKS', 'BASE', 'the whole system')]; 'ONELOOK' in arms or 'LOOKS' not in arms or R.insert(0, ('LOOKS', 'BASE', 'paint and variety together')); T95, T98 = 2.45, 3.29          # t with 6 degrees of freedom: 95 %, and 95 % shared by three
    VP, BP = table(Z, 'paint', 'far', 'pxf', 'CONTROLS, fresh letters painted from my family on half P4B', arms, say); sp = lambda V: float(np.mean([(V[a] - V[b]).var(ddof=1) for a, b, _ in R])); c = {}
    for nm, a, b in (('1 LOOKS learned its looks', 'LOOKS' if 'LOOKS' in arms else 'BIGLOOKS', 'BASE'), ('2 the bigger reader learned more', 'BIGLOOKS', 'LOOKS')):
        if a in arms and b in arms: e = gap(VP, BP, a, b, sp(VP), T95); c[nm[0]] = e[0] - e[1] > 0; say('   control ' + W.ln(f'{nm}: {a} - {b}', e) + ('   PASS' if c[nm[0]] else '   FAIL'))
    V, B = table(Z, 'letter', 'near', 'px', 'REAL clear letters of half P4B', arms + [a for a in ('PUB', 'DVB4 full', 'PUBR full') if f'{a}|{STARTS[0]}|letter' in Z], say); s2 = sp(V); e = gap(V, B, 'BIGLOOKS', 'BASE', s2, T95); lo, hi = e[0] - e[1], e[0] + e[1]
    w = 'NOT TESTED (control 1 failed)' if not c.get('1', False) else "THE NEW SYSTEM BEATS TODAY'S ON REAL INK" if lo > 0 else ('KILLED AT THIS LENGTH' if c.get('2', True) else 'NOT TESTED (control 2 failed: too few steps for the bigger reader)') if hi < .01 else 'NOT SETTLED, leaning up' if e[0] >= .02 else 'NOT SETTLED'; say('\n   ' + W.ln('BIGLOOKS minus BASE, own 95 %', e)); say('WORD: ' + w); res = {'main': (e, w)}
    for a, b, nm in R: q = gap(V, B, a, b, s2, T98); v = 'NOT TESTED' if (nm == 'size' and not c.get('2', False)) or not c.get('1', False) else 'HELPS' if q[0] - q[1] > 0 else 'HURTS' if q[0] + q[1] < 0 else 'NOT SHOWN'; say('   rung ' + W.ln(f'{a} - {b}', q) + f'   {nm}: {v}'); res[a, b] = (q, v)
    if 'PUBR full' in V and 'DVB4 full' in V: say(f"   yardstick, full trainings: real letters minus today's paint {(V['PUBR full'].mean() - V['DVB4 full'].mean()):+.4f}")
    return res
def cmd_read(outd): Z = dict(np.load(f'{outd}/SCORES.npz')); words(Z); print('\nReport-only. Limits: the test page.', W.md5f(f'{outd}/SCORES.npz')[:8], W.md5f(MY)[:8])
# ---------------------------------------------------------------- self-checks
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); pins(); f = Feed(511); print(f'     feed: {len(f.wins)} windows, {sum(map(len, f.pos))} bare spots on a 4 px grid, {W.clock()}'); t = time.time(); X, Y = f.at(3); dt = time.time() - t; X2, Y2 = f.at(3); say('a batch depends on the start and the step only', (X == X2).all() and (Y == Y2).all()); say('shapes and labels', X.shape == (24, 17, N, N) and set(np.unique(Y)) <= {0, 1, 255} and (Y[:8] == Y[8:16]).all() and not (Y[16:] == 1).any()); print(f'     {dt:.2f} s of one core a batch of mine')
    e = np.abs(X[:8] - X[16:]).max(1); say('far from the ink the painted piece is its twin', all(e[j][Y[j] == 0].max() < .12 for j in range(8))); say('two looks differ, letters do not', (X[:8] != X[8:16]).any())
    # the one look, measured with lab fine's own quantity: log amplitude of what a 2 px blur removes, painted over bare, by layer and by depth inside the stroke
    num = np.zeros((17, 2)); dep = np.zeros((5, 2)); br = np.zeros(17); npx = 0; depth = []; r = np.random.default_rng(5); edges = (0, 2, 6, 13, 18, 99)
    for q in range(240):
        i, y, x = f.spot(r); B = np.array(f.sv[f.row[i], :, y:y + N, x:x + N]); a, fi, m = parts(B); sd = outline(np.unpackbits(f.bank[f.order[20000 + q]], axis=-1).astype(bool), r); P = parts(paint(a, fi, m, sd, ONE, r)); core = sd <= -2; br += (P[0] - a)[core].sum(0); npx += core.sum(); num[:, 0] += (P[1][core] ** 2).sum(0); num[:, 1] += (fi[core] ** 2).sum(0); depth.append([((-sd > d) & (sd <= 0)).sum() for d in (0, 9, 18, 30)])
        for b in range(5): z = (-sd >= edges[b]) & (-sd < edges[b + 1]); dep[b] += (P[1][z][:, 8:13] ** 2).sum(), (fi[z][:, 8:13] ** 2).sum()
    lr = .5 * np.log(num[:, 0] / num[:, 1]); dl = .5 * np.log(dep[:, 0] / dep[:, 1]); br /= npx; d = np.array(depth).sum(0); print('     fine detail by layer, painted', np.round(lr, 3).tolist(), '\n     real, side B              ', list(FINE), '\n     by depth 0-2, 2-6, 6-13, 13-18, 18+ px', np.round(dl, 3).tolist(), 'real .009 .024 .076 .141 .230\n     brightness', np.round(br, 2).tolist(), '\n     share of ink deeper than 9, 18, 30 px', np.round(d[1:] / d[0], 2).tolist(), 'real .72 .46 .18')
    say('the one look has real ink\'s fine detail, layers 8-12 within .03', abs(lr[8:13].mean() - np.mean(FINE[8:13])) < .03); say('it grows inwards like real ink (within .04 in every ring)', np.abs(dl - (.009, .024, .076, .141, .230)).max() < .04); say('its brightness is within .7 grey in every layer', np.abs(br - np.array(BRIGHT)).max() < .7); say('strokes are as wide as real ones (within .06)', np.abs(d[1:] / d[0] - (.72, .46, .18)).max() < .06)
    L = [family(np.random.default_rng([893902, 511, k, 0])) for k in range(4000)]; print('     FAMILY, 5 / 50 / 95 %:', {k: np.round(np.percentile([q[k] for q in L], [5, 50, 95]), 2).tolist() for k in L[0]}); say('no two letters share a look', len({tuple(q.values()) for q in L}) == 4000)
    R2, px, a2, _ = Q.frozen(); rd = lambda: Q.reader(511, px, a2, torch); n = rd(); b = grow(rd(), 511).eval(); x = torch.from_numpy(X[:2]); print(f'     today\'s reader {size(n):,} weights, the bigger one {size(b):,}')
    with torch.no_grad(): say('the bigger reader starts as today\'s, bit for bit', torch.equal(out(n, x), out(b, x)))
    say('it is 8 to 14 M weights', 8e6 < size(b) < 14e6); y = torch.from_numpy(Y[:8]); y = torch.cat([y[:1].repeat(16, 1, 1), y, torch.from_numpy(Y[16:])]); u = torch.zeros(len(y), N, N, requires_grad=True); loss_of(u, y, True, px).backward(); g = u.grad.abs(); ink = y == 1; share = [float(g[i][ink[i]].sum()) for i in range(16, 24)]; say('no painted crop pulls harder than 2,670 ink px', max(share) <= CAP * float(g[16:24][ink[16:24]].min() if False else max(float(g[0][ink[0]].max()), 1e-12)) * 1.001)
    class Fake:                                                                                              # public and the painter lab slots from my own crops, so the loop runs without the painter lab's 15 GB stream
        k = 0
        def batch(s, _): A, C = f.at(100 + s.k); s.k += 1; return np.concatenate([A[8:24], A[:8], A[16:24], A]), np.concatenate([C[8:24], C[:8], C[16:24], C])
    d = 'TMP'; os.makedirs(d, exist_ok=True); M = fit(Fake(), 511, 2, d, list(ARMS), px, rd, 'cpu'); say('the loop runs, saves and moves every arm', all(os.path.exists(f'{d}/{a}_p511.pt') for a in ARMS) and all(not torch.equal(M[a].body.o.weight.cpu(), rd().body.o.weight) for a in ARMS)); say('the 3D front part stays frozen', all(torch.equal(p.cpu(), q) for a in ARMS for p, q in zip(M[a].stem.state_dict().values(), rd().stem.state_dict().values()))); m2 = load(f'{d}/BIGLOOKS_p511.pt', True, px, a2, 'cpu'); M['BIGLOOKS'].eval()
    with torch.no_grad(): say('a saved bigger reader reads the same', torch.equal(out(m2, x), out(M['BIGLOOKS'], x)))
    # words on made-up scores: 300 worlds a case
    r = np.random.default_rng(9); pl = np.repeat(np.arange(80), 6).astype(str); sg = np.array([str(int(p) % 9) for p in pl]); wn = np.array([f'w{int(p) // 2}' for p in pl])
    def made(g_real, g_paint, sn=.02):
        Z = dict(place=pl, seg=sg, win=wn, px=np.full(480, 900), pxf=np.full(480, 900)); pe = r.normal(0, .5, 80)[pl.astype(int)]; e = {x: r.normal(size=480) + (pe if x in ('letter', 'near') else 0) for x in ('letter', 'near', 'paint', 'far')}
        for a in ARMS:
            for s in STARTS: q = r.normal(0, sn, 2); [Z.update({f'{a}|{s}|{x}': e[x] + .3 * r.normal(size=480) + ((.8 + g_real[a] + q[0]) if x == 'letter' else (.8 + g_paint[a] + q[1]) if x == 'paint' else 0)}) for x in e]
        return Z
    def tally(gr, gp, n=60): c = {}; [c.update({w: c.get(w, 0) + 1}) for w in (words(made(gr, gp), lambda *_: None)['main'][1] for _ in range(n))]; return c
    lad = dict(BASE=0, ONELOOK=.3, LOOKS=.6, BIGLOOKS=.9); none = dict.fromkeys(ARMS, 0.); a, b, c = tally(none, lad), tally(lad, lad), tally(none, none); print('     words when nothing helps real ink:', a, '\n     when every rung helps a lot:', b, '\n     when nothing was even learned:', c); say('no false BEATS beyond chance (at most 6 of 60)', a.get("THE NEW SYSTEM BEATS TODAY'S ON REAL INK", 0) <= 6); say('a large gain is seen', b.get("THE NEW SYSTEM BEATS TODAY'S ON REAL INK", 0) >= 54); say('a failed control is never a word about ink', sum(v for k, v in c.items() if 'NOT TESTED' not in k) <= 6)
    print(f'{sum(ok)} of {len(ok)} PASS, {W.clock()}'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(test=cmd_test, train=cmd_train, speed=cmd_speed, score=cmd_score, read=cmd_read)[c](*a)
