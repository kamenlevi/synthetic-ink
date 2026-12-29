"""lab ink0211 reh.py (the test page): the rehearsal for teaching on 0211's own writing, on scroll 0814 with its labels hidden. Do marks that argus3 draws at ONE small place teach a finished reader (RALLP_S) to read the same scroll elsewhere?
Teaching place, one a start (by geometry only): PLACE. Teaching ink = argus3's strongest 2 % there; 2 to 10 % = unsure, never used; the rest = bare. The true labels of these windows are opened by nothing here but the arm TRUE (needs its own line of the judge's) and 'read'.
A step = 16 crops an arm, 8 with ink and 8 bare; 1.4 of each 8 on average come from the place (lab firstink's MIX_PLAN: one always, a second in 4 of 10 steps), the others are public real letters and bare papyrus (0139, 0814's 3 training windows, 0500P2 bare, Paris 4's half P4A; straight labels), the same crops in every arm.
  MARKS    argus3's marks called ink | PAPYRUS  the same crops, the marks left out, the rest bare | MOVED  the same outlines moved 150 to 300 px along the line, called ink there | TRUE  the true letters of the place (the judge 08:17:04), with a word of its own. Every reader made here is a thrown-away test piece: never on the fresh letters, never on 0211, never a start for anything
reh.py test | look (counts of marks, no label) | smoke (3 steps, nothing scored) | train START K DEV OUT | raw READER START DEV PASS OUT [r] (answers as built, card, twice) | fix READER START I N OUT [r] (the hole repair, windows I::N, processor; r = layers reversed, every fifth window) | read OUT (once; LOCK_REH.txt)"""
import os, sys, json, math, time, hashlib
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
LB = 'LABS/'; H = f'{LB}/ink0211'; sys.path[:0] = [f'{H}/code', f'{LB}/scale128/code', f'{LB}/reader0211']
import numpy as np, cv2; F = 'LABS/first_painters/'; PK = f'{F}/data/cgen5/pack'; MAPS = f'{LB}/reader0211/out/maps/base__A0_000__f'; md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); ME = os.path.abspath(__file__)
PINS = {f'{H}/code/r0211f.py': '1cfb4e1b40b6cc750676fdf48b241be3', f'{LB}/scale128/code/real1s.py': 'a425b63e11812adc3da5fd8b13ad2a63', f'{LB}/scale128/code/real1.py': '2e47740436e6102031794438a4e55095', f'{LB}/reader0211/fixes.py': '5926e632edb95e44f69493ca4bed20c7', f'{LB}/scale128/code/read_big1.py': '4dd51096c235dbc26441c7cdf081a337', f'{LB}/scale128/code/seen1.py': '2d43f0f051d4795f8399e220b62b0cbc', f'{LB}/scale128/code/bigmap.py': 'c94ffe6c01896c7498ab19456aad4d5e', f'{LB}/firstink/code/seenorm.py': '3925f44ca5a3a016003d7f7d965cb045'}
S9, S4 = 'fx_0814_PLACE_', 'fx_0814_PLACE_'; A9 = 'a8_0814_PLACE_'
PLACE = {511: [S9 + q for q in ('3072_6144', '2048_7168', '2048_8192', '2048_9216', '1024_10240')], 512: [S4 + q for q in ('2048_0', '1024_1024', '1024_2048', '2048_5120', '1024_6144', '2048_6144')] + ['a8_0814_PLACE_W01'], 513: [S9 + q for q in ('2048_13312', '1024_14336', '1024_15360', '1024_17408', '2048_17408', '1024_19456')] + [A9 + 'W03', A9 + 'W01']}
ARMS = tuple(os.environ.get('ARMS', 'MARKS,PAPYRUS,MOVED,TRUE').split(',')); N, HW, EDGE, OFF = 128, 1024, 72, 8; PINK, UNSURE = 2., 10.; STARTS = (511, 512, 513)
# slots: 0 = own ink always, 1 = own ink in 4 of 10 steps, 2-7 public ink, 8 = own bare always, 9 = own bare in 4 of 10, 10-15 public bare. Images: 0-1 at the marks, 2-3 at the moved outlines, 4-5 at the true letters, 6-19 = slots 2 to 15
NX = 20; IMG = {a: [q, q + 1, *range(6, 20)] for a, q in (('MARKS', 0), ('PAPYRUS', 0), ('MOVED', 2), ('TRUE', 4))}
def marks(p, ok, q=None):
    """p: argus3's map ON THE INK (frame of the scan), ok: px that count -> 1 ink, 255 unsure or closed, 0 bare. q = (90 %, 98 %) levels of the whole place"""
    l = np.full(p.shape, 255, np.uint8); l[ok & (p < q[0])] = 0; l[ok & (p >= q[1])] = 1; return l
def unmove(q):
    """lab reader0211 stored argus3's maps moved 8 px down and right, into the crooked labels' frame (a0.py line 30). Back onto the scan; the strip that is lost gets nan"""
    o = np.full(q.shape, np.nan, np.float32); o[:-OFF, :-OFF] = q[OFF:, OFF:]; return o
def pieces(m, least=250):
    n, L, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); return [np.flatnonzero(L == j) for j in range(1, n) if st[j, 4] >= least]
def shifted(l, comps, r):
    """the marks' label map -> the same outlines moved 150 to 300 px along the line (level), called ink where they land on bare papyrus (95 % of the outline at least, if no such place turns up 80, then 60), 6 px round them left out; the true marks are left out"""
    o = np.where(l == 1, 255, l).astype(np.uint8); out = []
    for c in comps:
        y, x = np.divmod(c, HW)
        for t in range(600):
            d = int(r.integers(150, 301)) * (1 if r.random() < .5 else -1)
            if x.min() + d < 0 or x.max() + d >= HW or not (o[y, x + d] == 0).mean() >= (.95, .8, .6)[t // 200]: continue
            k = np.zeros(l.shape, np.uint8); k[y, x + d] = 1; ring = cv2.dilate(k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0; k = (k > 0) & (o == 0); o[ring & ~k] = 255; o[k] = 1; out.append(np.flatnonzero(k)); break
    return o, out
class Own:
    """one start's place: scan, label maps and pieces for every arm"""
    def __init__(s, seed, data=None):
        r = np.random.default_rng([931700, seed]); s.w = PLACE[seed]; D = data or live(); s.v, s.st, s.lab, s.ink = [], [], {a: [] for a in ('MARKS', 'MOVED', 'TRUE')}, {a: [] for a in ('MARKS', 'MOVED', 'TRUE')}; P_ = []
        for w in s.w: V, pap, q = D(w); ok = pap & (V > 0).all(0); ok[:EDGE] = ok[-EDGE:] = False; ok[:, :EDGE] = ok[:, -EDGE:] = False; p = unmove(q); ok &= np.isfinite(p); P_.append((p, ok)); a, m, b = np.percentile(V[:, ::8, ::8][:, pap[::8, ::8]], [25, 50, 75]); s.v.append(V); s.st.append((float(m), float(max(b - a, 1))))
        s.q = np.percentile(np.concatenate([p[o] for p, o in P_]), [100 - UNSURE, 100 - PINK]); s.open = [int(o.sum()) for _, o in P_]
        for i, (p, ok) in enumerate(P_):
            l = marks(p, ok, s.q); c = pieces(l == 1); m, mc = shifted(l, c, r); s.lab['MARKS'].append(l); s.lab['MOVED'].append(m); s.ink['MARKS'] += [(i, k) for k in c]; s.ink['MOVED'] += [(i, k) for k in mc if len(k) >= 250]
            if 'TRUE' in ARMS: t = D.true(s.w[i]); s.lab['TRUE'].append(np.where(ok, t, 255).astype(np.uint8)); s.ink['TRUE'] += [(i, k) for k in pieces(s.lab['TRUE'][-1] == 1)]
        g = np.arange(0, HW - N + 1, 8); s.bare = []
        for i in range(len(s.w)): C = lambda a: np.pad(a.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); box = lambda c: c[np.ix_(g + N, g + N)] - c[np.ix_(g, g + N)] - c[np.ix_(g + N, g)] + c[np.ix_(g, g)]; a, b = s.lab['MARKS'][i], s.lab['MOVED'][i]; y, x = np.nonzero((box(C((a == 1) | (b == 1))) == 0) & (box(C((a == 0) & (b == 0))) >= .7 * N * N)); s.bare += [(i, int(u), int(v)) for u, v in zip(g[y], g[x])]
        assert all(s.ink[a] for a in s.ink if s.lab[a]) and s.bare, 'nothing to teach'
    def cut(s, a, i, y, x): return s.v[i][:, y:y + N, x:x + N], s.lab[a][i][y:y + N, x:x + N]
    def letter(s, r, a):
        for _ in range(400):
            i, c = s.ink[a][int(r.integers(len(s.ink[a])))]; y, x = divmod(int(c[r.integers(len(c))]), HW); y, x = (int(np.clip(q - N // 2 + r.integers(-48, 49), 0, HW - N)) for q in (y, x)); v, l = s.cut(a, i, y, x)
            if (l == 1).sum() >= 250 and (l == 0).sum() >= 1000: return i, y, x
        raise AssertionError('no crop')
class Mix:
    """batch k depends on the start and k only -> X (20, 17, 128, 128) finished crops, Y (arms, 16, 128, 128)"""
    def __init__(s, seed, own, pub): s.seed, s.o, s.p = seed, own, pub
    def at(s, k):
        V, L, A = np.empty((16, 17, N, N), np.uint8), np.empty((16, N, N), np.uint8), np.empty((16, 7), np.float32); s.p.at(k, V, L, A); r = np.random.default_rng([931701, s.seed, k]); two = [r.random() < .4 for _ in range(2)]; X = np.empty((NX, 17, N, N), np.float32); Y = np.full((len(ARMS), 16, N, N), 255, np.uint8)
        def fin(v, l, a): z = np.linspace(-1, 1, 17, dtype=np.float32)[:, None, None]; x = (v.astype(np.float32) - a[0]) / a[1] * np.exp(a[2]) + a[3] + a[4] * z; x, l = np.rot90(x, int(a[5]), (1, 2)), np.rot90(l, int(a[5])); return (x[..., ::-1], l[..., ::-1]) if a[6] else (x, l)
        for j in range(16):
            own = j in (0, 8) or j in (1, 9) and two[j // 8]; a = A[j].copy()
            if not own:
                x, l = fin(V[j], L[j], a)
                for q in ({1: (1, 3, 5)}.get(j) or (j + 4,)): X[q] = x
                Y[:, j] = l; continue
            if j < 8:
                for t, nm in enumerate(('MARKS', 'MOVED', 'TRUE')):
                    if nm == 'TRUE' and 'TRUE' not in ARMS: X[2 * t + j] = 0; continue
                    g = np.random.default_rng([931702, s.seed, k, j]); i, y, x_ = s.o.letter(g, nm); a[:2] = s.o.st[i]; v, l = s.o.cut(nm, i, y, x_); x, l = fin(v, l, a); X[2 * t + j] = x
                    for e, arm in enumerate(ARMS): Y[e, j] = l if arm == nm else np.where(l == 1, 255, l) if arm == 'PAPYRUS' and nm == 'MARKS' else Y[e, j]
            else:
                i, y, x_ = s.o.bare[int(np.random.default_rng([931703, s.seed, k, j]).integers(len(s.o.bare)))]; a[:2] = s.o.st[i]
                for e, arm in enumerate(ARMS): v, l = s.o.cut('MARKS' if arm == 'PAPYRUS' else arm, i, y, x_); x, Y[e, j] = fin(v, l, a)
                X[j + 4] = x
        return X, Y
def used(R2):
    """the scan, papyrus and labels of the 57 used 0814 windows of OPEN_WINDOWS.json and of nothing else: a name outside the list isn't there to be opened"""
    n = {w for w, q in json.load(open(f'{LB}/reader0211/OPEN_WINDOWS.json'))['windows'].items() if q['scroll'] == '0814'}; assert len(n) == 57; o = R2.A.Data(PK, 1, names=n); assert set(o.names) == n, (len(o.names), 'windows'); return o
class live:
    """window -> scan, papyrus, argus3's stored map; .true = the label moved onto the ink (only the arm TRUE and 'read' ask for it)"""
    def __init__(s): import real1s as RS; s.RS = RS; R2 = RS.Q.frozen()[0]; s.D = used(R2)
    def __call__(s, w): return np.asarray(s.D.V(w)), np.asarray(s.D.P(w), bool), np.load(f'{MAPS}/{w}.npy').astype(np.float32)
    def true(s, w): t = np.asarray(s.D.T(w)); o = np.full(t.shape, 255, np.uint8); pap = np.asarray(s.D.P(w), bool); far = cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8; o[(t <= 64) & far & pap] = 0; o[(t >= 128) & pap] = 1; return o          # real1s.frozen has moved D.T 9 px already
def judge_windows():
    """the used 0814 windows on the pieces that no start learns from, without any place (= the same papyrus seen on two pieces) that a teaching window shows -> window -> (place, piece)"""
    O = json.load(open(f'{LB}/reader0211/OPEN_WINDOWS.json'))['windows']; M = {q['win']: q['seg'] for q in json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']}; t = {w for p in PLACE.values() for w in p}; assert t <= set(O); segs, pl = {M[w] for w in t}, {O[w]['place'] for w in t}; return {w: (O[w]['place'], M[w]) for w in sorted(O) if O[w]['scroll'] == '0814' and M[w] not in segs and O[w]['place'] not in pl}
def apart(tr):
    """the public training windows of 0814 that share a name, or a place (the same papyrus on another piece), with a teaching or a judge window. Must be empty"""
    L = json.load(open(f'{LB}/reader0211/OPEN_WINDOWS.json')); M = {q['win']: q for q in json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']}; pl = lambda w: M[w].get('place') or M[w].get('comp'); u = {w for p in PLACE.values() for w in p} | set(judge_windows()); q = {L['windows'][w]['place'] for w in u}; mine = [w for w in tr if '0814' in w]; assert all(pl(w) for w in mine), 'a window has no place'; return [w for w in mine if w in u or pl(w) in q]
def pins(): bad = [f for f, m in PINS.items() if md5f(f) != m]; assert not bad, ('changed', bad)
def lock(word):
    L = open(f'{H}/LOCK_REH.txt').read().splitlines(); me = md5f(ME); assert any('[the judge]' in l and 'REHEARSAL MAY RUN' in l for l in L) and any('[the checker' in l and 'PASS' in l and me in l for l in L), 'no word'; assert 'TRUE' not in ARMS or any('[the judge]' in l and 'ARM TRUE: YES' in l for l in L), 'arm TRUE has no yes'
def world(seed):
    import real1s as RS, r0211f as RF; R = RS.R; R2, px, a2, torch = RS.Q.frozen(); D, tr, src = R.pack0(a2, px, R2); U = px.us(); KP = f'{RS.Q.P4D}/kits/kit_P4B'; assert json.load(open(f'{KP}/KIT_P4.json'))['test_windows_in_kit'] == 0; DP = R2.A.Data(KP, 0); assert not apart(tr)
    return R2, px, a2, torch, RF.reader, R.Stream([R.Pool(D, px, U, tr, src), R.Pool(DP, px, U, DP.names)], seed, px, R2.C)
def train(seed, K, DEV, out, free=False):
    pins(); free or lock('train'); seed, K = int(seed), int(K); os.makedirs(out, exist_ok=True); tag = lambda a: f'{out}/{a}_p{seed}'; assert not any(os.path.exists(tag(a) + '.pt') for a in ARMS), 'there already'
    R2, px, a2, torch, reader, pub = world(seed); import torch.nn.functional as Fn; own = Own(seed); m = Mix(seed, own, pub); feed = R2.C.Ahead(m, int(os.environ.get('HELP', '3')), K); torch.manual_seed(seed); nets, opt, tail, look = {}, {}, {a: [] for a in ARMS}, {a: [] for a in ARMS}
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.25)
    for a in ARMS: n = reader(seed, px, a2, torch).to(DEV).train(); [p.requires_grad_(False) for p in n.stem.parameters()]; nets[a] = n; opt[a] = torch.optim.AdamW(n.body.parameters(), lr=px.LR, weight_decay=px.WD)
    import copy; stem = nets[ARMS[0]].stem; near = copy.deepcopy(stem).cpu(); far = []; sums = hashlib.md5(); t0 = time.time()
    def loss(u, y): i, b = (y == 1).float(), (y == 0).float(); l = Fn.binary_cross_entropy_with_logits(u, i * (1 - px.SMOOTH) + (1 - i) * px.SMOOTH, reduction='none'); return .5 * (l * i).sum() / i.sum().clamp(min=1) + .5 * (l * b).sum() / b.sum().clamp(min=1)
    for k in range(K):
        X, Y = feed.batch(None); sums.update(np.ascontiguousarray(X[::5]).tobytes() + Y.tobytes()); x, y = torch.from_numpy(np.ascontiguousarray(X)).to(DEV), torch.from_numpy(np.ascontiguousarray(Y)).to(DEV)
        with torch.no_grad(): h = torch.cat([stem(x[j:j + 10, None].clone()) for j in (0, 10)])          # a real copy: this Mac's card may convolve a slice of a larger batch wrongly (the judge 08:18:40)
        if DEV != 'cpu' and (k % 100 == 0 or k == K - 1):          # the card against the processor while it trains, as lab notink does
            with torch.no_grad(): c = torch.cat([near(torch.from_numpy(np.ascontiguousarray(X))[j:j + 10, None]) for j in (0, 10)])
            d = float((h.cpu() - c).abs().max() / c.std()); far.append([k, d]); assert d < 1e-3, f'STOP at step {k}: the card differs from the processor, {d:.1e}'
        for e, a in enumerate(ARMS):
            for g in opt[a].param_groups: g['lr'] = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
            u = nets[a].body(h[torch.tensor(IMG[a], device=DEV)]); z = loss(u, y[e]); opt[a].zero_grad(set_to_none=True); z.backward(); opt[a].step()
            if k >= int(.9 * K): tail[a].append(z.detach())
            if k + 1 in {int(K * q) for q in (.7, .8, .9)}: torch.save({q: p.cpu() for q, p in nets[a].state_dict().items()}, f'{tag(a)}_step{k + 1}.pt')          # for lab calm (the lead 08:01:49); no word uses them
            if k % 25 == 24: look[a].append([k + 1, float(z), float(loss(u[:1].detach(), y[e][:1]))])
        if k % 50 == 49 or k in (0, K - 1): print(seed, k + 1, f'{(time.time() - t0) / (k + 1):.2f} s a step', flush=True)
    for a in ARMS: v = float(torch.stack(tail[a]).mean()); assert math.isfinite(v); torch.save({q: p.cpu() for q, p in nets[a].state_dict().items()}, tag(a) + '.pt'); json.dump(dict(arm=a, start=seed, start_reader='RALLP_S', K=K, device=DEV, place=PLACE[seed], pieces={q: len(own.ink[q]) for q in own.ink}, levels=[float(q) for q in own.q], loss=v, look=look[a], look_is='step, loss of all crops, loss of the own ink crop', card=far, batches=sums.hexdigest(), weights=md5f(tag(a) + '.pt'), code=md5f(ME), sec=time.time() - t0), open(tag(a) + '.json', 'w'), indent=1)
    print('TRAIN DONE', seed, f'{time.time() - t0:.0f} s', flush=True)
def tools():
    """the crops of the test page: 128 px every 64, the middle 64 kept (bigmap.answers), and every crop that holds blanked px of the scan answered again with mean and spread from its papyrus only (seen1.again, lab firstink's seenorm). the judge 08:08:20 (3): every reader alike"""
    sys.path.append(f'{LB}/firstink/code'); import seenorm as SN, big1 as B, bigmap as M, seen1 as S1; R2, px, a2, torch = B.Q.frozen(); torch.set_num_threads(1); M.exact(torch); return SN, B, M, S1, R2, px, a2, torch
def onemap(net, v, pap, st, T): SN, B, M, S1, *_, torch = T; o = M.answers(net, v, st, pap, 'cpu', torch, B.KB, 15); return S1.again(net, torch, SN, v, st, pap, o)[0]
def _open(who, seed, out):
    pins(); lock('maps'); import r0211f as RF; T = tools(); R2, px, a2, torch = T[4:]; seed = int(seed); net = RF.reader(seed, px, a2, torch)
    if who != 'START': j = json.load(open(f'{out}/{who}_p{seed}.json')); assert md5f(f'{out}/{who}_p{seed}.pt') == j['weights'] and j['code'] == md5f(ME); net.load_state_dict(torch.load(f'{out}/{who}_p{seed}.pt', map_location='cpu', weights_only=True)); net.eval()
    return T, used(R2), net, torch
def _win(D, w, rev): V, P = np.array(D.V(w)), np.asarray(D.P(w), bool); a, m, b = np.percentile(V[:, ::8, ::8][:, P[::8, ::8]], [25, 50, 75]); return V[::-1].copy() if rev else V, P, (float(m), float(max(b - a, 1)))
def todo(rev): return list(judge_windows())[::5 if rev else 1]
def raw(who, seed, DEV, pas, out, rev=''):
    """a reader's answers as built, 128 px crops (bigmap.answers), on the card; opens no label. pas 1 keeps them (rawmaps/), pas 2 = a new process, windows in reverse order, writes only the md5 of every window (the test rules. The first window is held against the processor. rev = 'r': layers in reversed order (a print), every fifth window"""
    T, D, net, torch = _open(who, seed, out); SN, B, M = T[:3]; import copy; far = copy.deepcopy(net).to(DEV).float().eval(); os.makedirs(f'{out}/rawmaps', exist_ok=True); W = todo(rev); sums = {}; held = DEV == 'cpu'
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.2)
    for w in W[::-1] if pas == '2' else W:
        V, P, st = _win(D, w, rev); o = M.answers(far, V, st, P, DEV, torch, B.KB, 15); sums[w] = hashlib.md5(o.tobytes()).hexdigest()
        if not held: y, x = np.argwhere(np.isfinite(o))[0] // 64 * 64; q = np.zeros_like(P); q[y:y + 160, x:x + 160] = P[y:y + 160, x:x + 160]; c = M.answers(net, V, st, q, 'cpu', torch, B.KB, 15); k = np.isfinite(c) & np.isfinite(o); d = float(np.abs(c - o)[k].max()); held = True; assert d <= 1e-3, f'STOP: card and processor differ by {d:.1e}'; print('card against processor', w, int(k.sum()), 'px', f'{d:.1e}', flush=True)
        if pas == '1': np.save(f'{out}/rawmaps/{who}{rev}_{seed}__{w}.npy', o)
    json.dump(dict(device=DEV, windows=sums, code=md5f(ME)), open(f'{out}/rawmaps/{who}{rev}_{seed}__pass{pas}.json', 'w'), indent=1); print('RAW DONE', who + rev, seed, 'pass', pas, len(W), 'windows', flush=True)
def twice(out, who, seed, rev=''):
    """-> the md5 of every raw map, if both passes gave the same"""
    a, b = (json.load(open(f'{out}/rawmaps/{who}{rev}_{seed}__pass{p}.json')) for p in '12'); assert a['windows'] == b['windows'], ('a card map did not come out twice', who + rev, seed, [w for w in a['windows'] if a['windows'][w] != b['windows'].get(w)]); return a['windows']
def fix(who, seed, i, n, out, rev=''):
    """on the processor: every crop with blanked px of the scan answered again through the hole repair (seen1.again) -> maps/. Refuses a raw map that didn't come out twice"""
    m5 = twice(out, who, seed, rev); T, D, net, torch = _open(who, seed, out); SN, B, M, S1 = T[:4]; os.makedirs(f'{out}/maps', exist_ok=True); k = 0
    for w in todo(rev)[int(i)::int(n)]:
        f = f'{out}/maps/{who}{rev}_{seed}__{w}.npy'
        if os.path.exists(f): continue
        o = np.load(f'{out}/rawmaps/{who}{rev}_{seed}__{w}.npy'); assert hashlib.md5(o.tobytes()).hexdigest() == m5[w], 'another raw map'; V, P, st = _win(D, w, rev); o, c = S1.again(net, torch, SN, V, st, P, o); k += c; np.save(f + f'.{os.getpid()}.npy', o.astype(np.float16)); os.replace(f + f'.{os.getpid()}.npy', f)
    print('FIX DONE', who + rev, seed, i, n, k, 'crops with a hole', flush=True)
def rank(X, f, ink, bare):
    """as score_big1.table: px where a crop answered, no smoothing; too little ink or papyrus -> nan"""
    ok = np.isfinite(f); a, b = ink & ok, bare & ok; return X.auc(np.asarray(f, np.float32), a, b) if a.sum() >= 50 and b.sum() >= 1000 else np.nan
def verdict(T, seg, say=print):
    """T: {reader: (3 starts, places)} -> the word"""
    import read_big1 as RB; o = {}
    for b in ('PAPYRUS', 'MOVED', 'START'): d, w = RB.gap(T['MARKS'], T[b], seg, [T[a] for a in ('START', 'MARKS', 'PAPYRUS', 'MOVED')], 1); left = min(float((T['MARKS'] - T[b]).mean(0)[seg != g].mean()) for g in sorted(set(seg))); o[b] = (d, d - w, d + w, left); say(f'MARKS minus {b:8s} {d:+.4f} [{d - w:+.4f}, {d + w:+.4f}] | starts {np.round((T["MARKS"] - T[b]).mean(1), 4).tolist()} | least with a piece left out {left:+.4f}')
    word = ('TEACHES' if all(v[3] > 0 for v in o.values()) else 'NOT SETTLED (one piece carries it)') if all(v[1] > 0 for v in o.values()) else 'HURTS' if o['START'][2] < 0 and o['PAPYRUS'][2] < 0 else 'NOT SHOWN'; top = min(v[2] for v in o.values()); say(f'WORD: MARKS OF A MODEL AT ONE SMALL PLACE: {word}' + ('' if word == 'TEACHES' else f'; a gain above {top:+.3f} over the best comparison is excluded')); return word, o
def verdict2(T, seg, say=print):
    """the judge 08:17:04 (1): the word on TRUE, which decides more for 0211 than MARKS does"""
    import read_big1 as RB; o = {}
    for b in ('PAPYRUS', 'START'): d, w = RB.gap(T['TRUE'], T[b], seg, [T[a] for a in ('START', 'MARKS', 'PAPYRUS', 'MOVED', 'TRUE')], 1); left = min(float((T['TRUE'] - T[b]).mean(0)[seg != g].mean()) for g in sorted(set(seg))); o[b] = (d, d - w, d + w, left); say(f'TRUE minus {b:8s} {d:+.4f} [{d - w:+.4f}, {d + w:+.4f}] | starts {np.round((T["TRUE"] - T[b]).mean(1), 4).tolist()} | least with a piece left out {left:+.4f}')
    word = 'ONE SMALL PLACE OF TRUE LETTERS TEACHES' if all(v[1] > 0 and v[3] > 0 for v in o.values()) else 'ONE PLACE IS TOO LITTLE' if o['START'][2] < .02 else 'NOT SETTLED'; say(f'WORD: {word}; gain over the start reader not excluded: up to {o["START"][2]:+.3f}'); return word, o
def read(out):
    pins(); lock('read'); assert not os.path.exists(f'{out}/TABLE.npz'), 'read already'; import fixes as X, real1s as RS; Dp = live(); J = judge_windows(); W = list(J); who = ['START', *[a for a in ('MARKS', 'PAPYRUS', 'MOVED', 'TRUE') if os.path.exists(f'{out}/{a}_p511.json')]]; assert set(who) == {'START', *ARMS}, ('an arm is missing', who); need = [f'{out}/maps/{a}_{s}__{w}.npy' for a in who for s in STARTS for w in W]; assert all(os.path.exists(f) for f in need), 'a map is missing'; [twice(out, a, s) for a in who for s in STARTS]; D = Dp.D; A, keep = [], []
    tr = {w: X.truth(RS.moved(np.asarray(D.plain(w)), np.asarray(D.P(w), bool), 8, 8), np.asarray(D.P(w), bool)) for w in W}; L = lambda a, s, w: np.load(f'{out}/maps/{a}_{s}__{w}.npy')
    for w in W:
        q = np.array([[rank(X, L(a, s, w), *tr[w]) for s in STARTS] for a in who])
        if np.isfinite(q).all(): keep.append(w); A.append(q)
        else: print('left out, too little ink or papyrus:', w)
    A = np.array(A); pl = np.array([J[w][0] for w in keep]); u = sorted(set(pl)); seg = np.array([J[keep[int(np.flatnonzero(pl == p)[0])]][1] for p in u]); T = {a: np.stack([A[pl == p][:, i].mean(0) for p in u], 1) for i, a in enumerate(who)}; np.savez(f'{out}/TABLE.npz', place=np.array(u), seg=seg, **T)
    print(f'{len(keep)} windows, {len(u)} places, {len(set(seg))} pieces of 0814; how often ink beats bare papyrus (.5 = guessing). SECOND LOOK'); [print(f'  {a:8s} {T[a].mean():.4f} starts {np.round(T[a].mean(1), 4).tolist()}') for a in who]; verdict(T, seg)
    if 'TRUE' in who: verdict2(T, seg)
    g = [rank(X, unmove(np.load(f'{MAPS}/{w}.npy').astype(np.float32)), *tr[w]) for w in keep]; print(f'  the teacher argus3 on the same windows {np.mean([np.mean([g[i] for i in np.flatnonzero(pl == p)]) for p in u]):.4f} (it was taught on some of these pieces, so this is no fair comparison)')
    few = [w for w in W[::5] if w in keep]
    if all(os.path.exists(f'{out}/maps/{a}r_{s}__{w}.npy') for a in who for s in STARTS for w in few):
        print('  layers reversed, a print: share of the papyrus above the start reader\'s own strongest 2 % (right order), and how often ink beats bare;', len(few), 'windows'); top = {(s, w): np.nanpercentile(L('START', s, w).astype(np.float32), 98) for s in STARTS for w in few}
        for a in who: q = [(float((m[np.isfinite(m)] > top[s, w]).mean()), rank(X, m, *tr[w])) for s in STARTS for w in few for m in [L(a + 'r', s, w)]]; print(f'    {a:8s} {np.mean([v[0] for v in q]):.2%}  {np.mean([v[1] for v in q]):.4f}')
    for s in STARTS:
        n = np.zeros(3)
        o = Own(s, Dp)
        for i, w in enumerate(o.w): t = Dp.true(w); m = o.lab['MARKS'][i]; k = m == 1; n += [k.sum(), (k & (t == 1)).sum(), (k & (t == 0)).sum()]
        print(f'  start {s}: of argus3\'s teaching ink {n[1] / n[0]:.0%} lies on labelled ink, {n[2] / n[0]:.0%} on labelled bare papyrus')
def smoke():
    """three real steps of every arm on the processor into a scratch folder that goes away; prints no loss, scores nothing. Without the lock it leaves TRUE out, so that no label is opened"""
    import tempfile; global ARMS
    try: lock('smoke')
    except Exception as e: ARMS = tuple(a for a in ARMS if a != 'TRUE'); print('no lock yet: TRUE left out')
    with tempfile.TemporaryDirectory() as t: train(511, 3, 'cpu', t, free=True); print('SMOKE OK', sorted(os.listdir(t)))
def dry(t):
    """read's whole path on made-up maps written to folder t: MARKS planted better than the others; labels are the fake world's, nothing real is opened"""
    global live, lock, judge_windows; k = live, lock, judge_windows; import real1s as RS, fixes as X; W = {f'w{i}': (f'p{i}', f's{i % 5}') for i in range(10)}; r = np.random.default_rng(1); T = {}
    class D_:
        def P(s, w): return np.ones((HW, HW), bool)
        def plain(s, w): return T[w]
        def T(s, w): return T[w]
    class L_(fake):
        def __init__(s): super().__init__(); s.D = D_()
    try:
        live, lock, judge_windows = L_, lambda w: 0, lambda: W; os.makedirs(f'{t}/maps'); os.makedirs(f'{t}/rawmaps')
        for w in W:
            a = np.zeros((HW, HW), bool)
            for _ in range(20): y, x = r.integers(120, 860, 2); a[y:y + 50, x:x + 20] = True
            q = np.zeros((HW, HW), np.uint8); q[8:, 8:] = a[:-8, :-8] * 255; T[w] = q
            for e, g in (('START', .5), ('MARKS', .9), ('PAPYRUS', .5), ('MOVED', .5), ('TRUE', .9)):
                for s in STARTS:
                    m = (r.standard_normal((HW, HW)) + g * a).astype(np.float16); m[:32] = np.nan; f = f'{t}/maps/{e}_{s}__{w}.npy'; np.save(f, m)
        for e in ('START', *ARMS):
            for s in STARTS: [json.dump(dict(windows=dict(w='x')), open(f'{t}/rawmaps/{e}_{s}__pass{p}.json', 'w')) for p in '12']
        for e in ARMS: json.dump({}, open(f'{t}/{e}_p511.json', 'w'))
        global MAPS; k2 = MAPS; MAPS = t + '/argus'; os.makedirs(MAPS); [np.save(f'{MAPS}/{w}.npy', r.standard_normal((HW, HW)).astype(np.float16)) for w in W]; own = Own.__init__; Own.__init__ = lambda s, seed, D: (setattr(s, 'w', []), setattr(s, 'lab', {'MARKS': []}))[0]
        try: read(t)
        finally: Own.__init__ = own; MAPS = k2
        z = np.load(f'{t}/TABLE.npz'); from scipy.stats import norm; return float(z['MARKS'].mean()), float(norm.cdf(.9 / 2 ** .5)), len(z['place'])
    finally: live, lock, judge_windows = k
def chain(net, v, pap, want, T):
    import tempfile; global _open, _win, todo; k = _open, _win, todo
    try:
        _open, _win, todo = lambda *a: (T, None, net, T[-1]), lambda *a: (v, pap, (120., 40.)), lambda rev: ['w']
        with tempfile.TemporaryDirectory() as t:
            raw('START', 511, 'cpu', '1', t); raw('START', 511, 'cpu', '2', t); fix('START', 511, 0, 1, t); a = np.load(f'{t}/maps/START_511__w.npy'); good = np.array_equal(a, want.astype(np.float16), equal_nan=True); os.remove(f'{t}/maps/START_511__w.npy'); f = f'{t}/rawmaps/START_511__pass2.json'; j = json.load(open(f)); j['windows']['w'] = 'other'; json.dump(j, open(f, 'w'))
            try: fix('START', 511, 0, 1, t); return False
            except AssertionError: return good
    finally: _open, _win, todo = k
class fake:
    """made-up windows: papyrus noise, letters of a planted pattern, a map that sees them (stored 8 px down and right, as the real ones are)"""
    def __init__(s): s.c = {}
    def make(s, w):
        if w not in s.c:
            r = np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)); V = np.clip(r.normal(100, 20, (17, HW, HW)), 1, 255).astype(np.uint8); t = np.zeros((HW, HW), bool)
            for _ in range(24): y, x = r.integers(120, 860, 2); t[y:y + 60, x:x + 14] = True; t[y:y + 14, x:x + 40] = True
            p = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 3) + .05 * cv2.GaussianBlur(r.standard_normal((HW, HW)).astype(np.float32), (0, 0), 3); q = np.zeros_like(p); q[OFF:, OFF:] = p[:-OFF, :-OFF]; pap = np.ones((HW, HW), bool); pap[:, 1000:] = False; s.c[w] = V, pap, q, t
        return s.c[w]
    def __call__(s, w): return s.make(w)[:3]
    def true(s, w): t = s.make(w)[3]; o = np.where(t, 1, 0).astype(np.uint8); o[(cv2.dilate(t.astype(np.uint8), np.ones((17, 17))) > 0) & ~t] = 255; return o
def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); pins(); J = judge_windows(); print(f'     judge: {len(J)} windows, {len({p for p, _ in J.values()})} places, pieces', sorted({g for _, g in J.values()})); t = {w for p in PLACE.values() for w in p}; say(f'{sum(map(len, PLACE.values()))} teaching windows, no window twice, all with a stored map', len(t) == sum(map(len, PLACE.values())) and all(os.path.exists(f'{MAPS}/{w}.npy') for w in t)); say('no judge window is a teaching window or lies on their papyrus', not t & set(J))
    q = np.zeros((HW, HW), np.float32); q[500, 600] = 1; u = unmove(q); say("argus3's stored maps go back 8 px up and left", u[492, 592] == 1 and np.isnan(u[-1, 0]))
    D = fake(); o = Own(511, D); T = [D.true(w) for w in o.w]; m = [l == 1 for l in o.lab['MARKS']]; on = sum((a & (b == 1)).sum() for a, b in zip(m, T)) / sum(a.sum() for a in m); say(f'the marks lie on the planted letters ({on:.0%} of their px)', on > .95); f = sum(a.sum() for a in m) / sum(o.open); say(f'they are the strongest 2 % of the open papyrus ({f:.2%})', abs(f - .02) < .002)
    mv = [l == 1 for l in o.lab['MOVED']]; say(f"moved outlines: {len(o.ink['MOVED'])} of {len(o.ink['MARKS'])}, none on a mark, none on unsure px", len(o.ink['MOVED']) >= .7 * len(o.ink['MARKS']) and not any((a & b).any() for a, b in zip(m, mv)) and all((o.lab['MARKS'][i][mv[i]] == 0).all() for i in range(len(mv))))
    class Pub:
        def at(s, k, V, L, A): r = np.random.default_rng(k); V[:] = r.integers(1, 255, V.shape, np.uint8); L[:8] = r.integers(0, 2, L[:8].shape, np.uint8); L[8:] = 0; A[:, 0], A[:, 1], A[:, 2:5] = 100, 30, .1; A[:, 5], A[:, 6] = r.integers(0, 4, 16), r.integers(0, 2, 16)
    M = Mix(511, o, Pub()); B = [M.at(k) for k in range(60)]; X, Y = np.stack([b[0] for b in B]), np.stack([b[1] for b in B]); i = {a: n for n, a in enumerate(ARMS)}; say('batches are finite and the same when made twice', np.isfinite(X).all() and all(np.array_equal(a, b) for a, b in zip(M.at(7), B[7]))); own1 = np.array([not np.array_equal(b[0][1], b[0][3]) for b in B]); say(f'a second own crop in about 4 of 10 steps ({own1.mean():.2f})', .2 < own1.mean() < .6)
    a, p, v = (Y[:, i[q]] for q in ('MARKS', 'PAPYRUS', 'MOVED')); say('PAPYRUS = MARKS without the marks, nothing else', (p[:, 0] != 1).all() and ((a[:, 0] == 0) == (p[:, 0] == 0)).all() and np.array_equal(a[:, 2:8], p[:, 2:8])); say('every arm shows the same public crops with the same labels', np.array_equal(a[:, 2:8], v[:, 2:8]) and np.array_equal(a[:, 10:], v[:, 10:])); say('own ink crops hold ink and bare px in MARKS and MOVED', (a[:, 0] == 1).sum((1, 2)).min() >= 250 and (v[:, 0] == 1).sum((1, 2)).min() >= 250 and (a[:, 0] == 0).sum((1, 2)).min() >= 1000); say('own bare crops hold no ink label, TRUE aside (it may know letters that argus3 misses)', not (Y[:, [i[q] for q in ('MARKS', 'PAPYRUS', 'MOVED')], 8] == 1).any()); tq = Y[:, i['TRUE'], 0]; say('TRUE learns planted letters: ink and bare px in every own ink crop, public crops as the others', (tq == 1).sum((1, 2)).min() >= 250 and (tq == 0).sum((1, 2)).min() >= 1000 and np.array_equal(Y[:, i['TRUE'], 2:8], a[:, 2:8]))
    x = X[:, 0]; k = a[:, 0] == 1; say('image and label are turned alike', all((np.abs(X[n, 0][8][k[n]].mean() - X[n, 0][8].mean()) < .5) for n in range(60)))
    T = tools(); px, a2, torch = T[5:]; torch.manual_seed(4); net = px.build_net(a2.NETS['HS']).eval(); g = np.random.default_rng(7); v = g.integers(90, 160, (17, HW, HW)).astype(np.uint8); pap = np.zeros((HW, HW), bool); pap[300:480, 300:480] = True; v[:, 350:380, 350:380] = 0; t0 = time.time(); m1 = onemap(net, v, pap, (120., 40.), T); y, x = 256, 256; T[0].seen(~(v == 0).all(0)[y:y + 128, x:x + 128])
    with torch.no_grad(): c = net((torch.from_numpy(v[:, y:y + 128, x:x + 128].astype(np.float32)) - 120)[None] / 40)[0].numpy()[32:96, 32:96]
    T[0].seen(None); n = sum(pap[y + 32:y + 96, x + 32:x + 96].any() for y, x in T[2].AT); say(f'a map is made of 128 px crops through the hole repair ({n} crops, {(time.time() - t0) / n:.2f} s each)', np.abs(m1[288:352, 288:352] - c).max() < 1e-5 and np.isnan(m1[0, 0]))
    ok.append(chain(net, v, pap, m1, T)); print('PASS' if ok[-1] else 'FAIL', 'raw twice, then fix, gives that same map; a raw map that came out differently is refused', flush=True)
    r = np.random.default_rng(3); seg = np.array([f's{n % 5}' for n in range(28)]); mk = lambda g: {a: .70 + e + r.normal(0, .06, 28) * 0 + q + r.normal(0, .006, (3, 1)) + r.normal(0, .02, (3, 28)) for q in [r.normal(0, .08, 28)] for a, e in (('START', 0), ('MARKS', g), ('PAPYRUS', 0), ('MOVED', 0), ('TRUE', g))}; c = {g: np.mean([verdict(mk(g), seg, lambda *_: 0)[0] == 'TEACHES' for _ in range(300)]) for g in (0., .02, .03, .04, .06)}; print('     how often the word is TEACHES, made-up noise (.006 a training, .02 a place), by true gain:', {g: f'{v_:.0%}' for g, v_ in c.items()}); say('no gain: at most 5 %', c[0.] <= .05); c2 = {g: [verdict2(mk(g), seg, lambda *_: 0)[0] for _ in range(300)] for g in c}; print('     the word on TRUE by true gain, TEACHES / TOO LITTLE:', {g: f"{np.mean(['TEACHES' in q for q in v]):.0%} / {np.mean(['TOO' in q for q in v]):.0%}" for g, v in c2.items()}); say('TRUE, no gain: TEACHES at most 5 %; gain .04: TOO LITTLE at most 5 %', np.mean(['TEACHES' in q for q in c2[0.]]) <= .05 and np.mean(['TOO' in q for q in c2[.04]]) <= .05); import tempfile, io, contextlib; t = tempfile.TemporaryDirectory(); O = io.StringIO()
    with contextlib.redirect_stdout(O), np.errstate(all='ignore'): m, want, n = dry(t.name)
    say(f'the read from maps to word on made-up maps: {m:.3f}, planted {want:.3f}, {n} places', abs(m - want) < .01 and 'SMALL PLACE: TEACHES' in O.getvalue() and 'TRUE LETTERS TEACHES' in O.getvalue() and n == 10); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
def look():
    """marks per start; opens the scans and argus3's maps of the teaching windows, no label, no judge window"""
    global ARMS; ARMS = tuple(a for a in ARMS if a != 'TRUE'); D = live()
    for s in STARTS: o = Own(s, D); print(s, 'windows', len(o.w), f'open {sum(o.open) * 9.362e-4 ** 2:.2f} cm2 | levels', np.round(o.q, 3).tolist(), '| pieces of ink over 250 px', {a: len(v) for a, v in o.ink.items() if v}, '| ink px', [int((l == 1).sum()) for l in o.lab['MARKS']], '| bare spots', len(o.bare), flush=True)
if __name__ == '__main__': dict(test=test, look=look, smoke=smoke, train=train, raw=raw, fix=fix, read=read)[sys.argv[1]](*sys.argv[2:])
