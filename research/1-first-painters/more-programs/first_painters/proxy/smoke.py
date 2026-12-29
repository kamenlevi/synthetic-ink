""""""
import os, sys, json, copy, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px, build, ingest, readers, run
import numpy as np, torch
torch.set_num_threads(4); d, sc = sys.argv[1:3]; os.makedirs(sc, exist_ok=True); px.guards(); P = px.load_plan(d); D = px.Data(); c = list(P['cells'])[0]; I = P['cells'][c]['items']; ok = lambda s: print('OK  ', s, flush=True)
if sys.argv[3:] == ['B']:                                                                          # own process: one fine-tuning step needs the memory
    readers.B_BS, readers.CX = 1, 192; B = readers.ReaderB(D, 'cpu'); px.by_bin = lambda bins: [np.arange(len(bins))] * 3; Q = I[:2]; mk = lambda tag, r, w, yx: px.pack_set(D, tag, np.stack([a for a, _ in r]), np.stack([l for _, l in r]), w, [a['strength'] for a in Q], yx)
    S3 = mk('REAL', [px.real_crop(D, P, a) for a in Q], [a['win'] for a in Q], [(a['y0'] + a['oy'], a['x0'] + a['ox']) for a in Q]); N3 = mk('NEG', [px.host_crop(D, a) for a in Q], [a['host'] for a in Q], [px.spot(a) for a in Q])
    t0 = time.time(); B.fit(S3, N3, [0, 1], 1, steps=1); moved = any(not torch.equal(v, readers.Argus.w0[k]) for k, v in B.a.net.state_dict().items()); B.fit(None, None, None, 0, 0); assert moved and all(torch.equal(v, readers.Argus.w0[k]) for k, v in B.a.net.state_dict().items()); ok(f'reader B: one step changes the weights, every run restarts from argus3; {time.time() - t0:.0f} s, footprint {px.guard():.1f} GB'); print('ALL OK (reader B), no score shown'); raise SystemExit
def refused(f, what):
    try: f()
    except AssertionError as e: ok(f'refused: {what} ({str(e)[:70]})'); return
    raise SystemExit(f'NOT REFUSED: {what}')
# 1 split guards
sp = P['split']; q = sp['cells'][c]
for k, seg, what in (('gen_segs', q['test_segs'][0], 'a test segment in generator training'), ('gen_segs', q['plant_segs'][0], 'a planting segment in generator training'), ('plant_segs', q['test_segs'][0], 'a test segment among the planting grounds')):
    x = copy.deepcopy(sp); x['cells'][c][k].append(seg); refused(lambda: px.check_split(x), what)
x = copy.deepcopy(sp); x['forbidden_segs'] = [q['test_segs'][0]]; refused(lambda: px.check_split(x), 'a forbidden segment')
# 2 planting on 17 layers = the frozen 28-layer call, voxel by voxel (rounding 'rint' and no snap, because the dither draws depend on the number of layers)
gen, cfg, bk = build.tp_cfg('EVAL'); ix = {q['name']: i for i, q in enumerate(bk.items)}
for a in I[::80][:4]:
    cf = {k: v for k, v in cfg.items() if k != 'snap'} | dict(rounding='rint'); o17, tr, mk = build.plant_one(gen, D, P, {}, a, bk, ix[a['name']], cf); sv = np.load(f"{ingest.D1}/{a['host']}/sv.npy"); assert np.array_equal(sv[6:23], D.V(a['host']))
    o28, tr2, _ = build.plant_one(gen, D, P, dict(n=a['host'], bg=sv, al=D.A(a['host'])), a, bk, ix[a['name']], dict(cf, surf_dst=13.5)); assert np.array_equal(o28[6:23], o17) and np.array_equal(tr, tr2) and (o17 != D.V(a['host'])).any()
    y, x = a['hy0'] + a['oy'], a['hx0'] + a['ox']; s = (slice(y, y + px.CR), slice(x, x + px.CR)); l = px.plan_label(D, P, a); from scipy import ndimage as ndi; L = np.full(tr.shape, 255, np.uint8); L[D.A(a['host']) & (ndi.distance_transform_edt(tr < 64) >= 8)] = 0; L[mk] = 1; assert np.array_equal(l, L[s])
ok('17-layer planting equals the frozen 28-layer planting; plan labels equal the generator truth')
# 3 the three ways in: frozen generator, arrays (28 layers + masks + window ids), function
build.transplant('NULL', d, [c], 8, sc); M = json.load(open(f'{sc}/NULL_tp_{c}.json')); V = np.load(f'{sc}/NULL_tp_{c}_vol.npy'); L = np.load(f'{sc}/NULL_tp_{c}_lab.npy'); Q = [next(a for a in I if a['name'] == n) for n in M['names']]
V28 = np.zeros((len(Q), 28, px.CR, px.CR), np.uint8); V28[:, 6:23] = V; ingest.arrays(P, D, 'SYN_arr', V28, L == 1, M['wins'], names=M['names'], cell=c, out=sc); assert np.array_equal(np.load(f'{sc}/SYN_arr_{c}_vol.npy'), V) and np.array_equal(np.load(f'{sc}/SYN_arr_{c}_lab.npy'), L)
yx = np.array([(a['hy0'] + a['oy'], a['hx0'] + a['ox']) for a in Q]); ingest.arrays(P, D, 'SYN_free', V28, L == 1, M['wins'], yx=yx, cell=c, out=sc); F = np.load(f'{sc}/SYN_free_{c}_lab.npy'); assert (F == 1).any((1, 2)).all()
tw = [w for w in D.names if D.seg[w] in q['test_segs']]; refused(lambda: ingest.arrays(P, D, 'SYN_arr', V28, L == 1, [tw[0]] * len(Q), cell=c, out=sc), 'crops painted on a test window')
open(f'{sc}/toy.py', 'w').write("import numpy as np\ndef ink(b, m, s):\n    o = b.astype(int); o[:, m] += np.random.default_rng(s).integers(0, 9, (b.shape[0], int(m.sum()))); return o.clip(0, 255).astype(np.uint8)\ndef bad(b, m, s): return b[:, :80]\ndef none(b, m, s): return b\n")
for k in (17, 28): ingest.func(P, D, 'SYN_toy', f'{sc}/toy.py:ink', layers=k, cell=c, limit=4, out=sc)
refused(lambda: ingest.func(P, D, 'SYN_toy', f'{sc}/toy.py:bad', cell=c, limit=1, out=sc), 'a function that changes the shape'); refused(lambda: ingest.func(P, D, 'NULL_toy', f'{sc}/toy.py:none', cell=c, limit=3, out=sc), 'a null that leaves its background unchanged in the mask'); refused(lambda: ingest.arrays(P, D, 'NULL_free', V28, L == 1, M['wins'], cell=c, out=sc), 'a null without its backgrounds'); ok('arrays (plan items and free crops) and function forms')
# 4 amounts nested, the same components in every arm, the same blanks and augmentation at every amount
b = [a['strength'] for a in I]; A = [px.subset(b, n, P['quota4'], 1) for n in (80, 160, P['N4'])]; assert set(A[0]) < set(A[1]) < set(A[2]) and [len(a) for a in A] == [80, 160, P['N4']] and len(set(A[2])) == P['N4']
mk = lambda tag, r, w, yx: px.pack_set(D, tag, np.stack([a for a, _ in r]), np.stack([l for _, l in r]), w, [a['strength'] for a in Q], yx)
SR = mk('REAL', [px.real_crop(D, P, a) for a in Q], [a['win'] for a in Q], [(a['y0'] + a['oy'], a['x0'] + a['ox']) for a in Q]); SN = mk('NEG', [px.host_crop(D, a) for a in Q], [a['host'] for a in Q], [px.spot(a) for a in Q]); X = []
for n in (4, 8): g = np.random.default_rng(3); k = np.arange(8); X.append([px.batch(g, (SR['v'][:n], SR['l'][:n], SR['st'][:n], [np.arange(n)] * 3), (SN['v'], SN['l'], SN['st'], [k])) for _ in range(3)])
assert all(np.array_equal(a[0][px.BP:], z[0][px.BP:]) and np.array_equal(a[1][px.BP:], z[1][px.BP:]) for a, z in zip(*X)); ok('nested distinct sets; identical blanks and augmentation at every amount')
# 5 reader A: one tiny run through the real code path, tiled inference = one pass, cached scorer = unitscore.score
TU = pickle.load(open(f'{px.OUT}/units.pkl', 'rb')); build.transplant('EVAL', d, [c], 3, sc); m = json.load(open(f'{sc}/EVAL_tp_{c}.json')); run.evals_names['tp', c] = m['names']; ev = dict(tp=(np.load(f'{sc}/EVAL_tp_{c}_vol.npy'), np.load(f'{sc}/EVAL_tp_{c}_lab.npy'), m['wins'], m['bins']))
keep = px.by_bin; px.by_bin = lambda bins: [np.arange(len(bins))] * 3                                          # 8 crops do not fill the three bins
A = readers.ReaderA(D, 'cpu'); r_, Am, tm = run.cell_runs(A, P, D, TU, dict(REAL=SR), SN, ev, [('REAL', 8, 1)], c, None, {}, steps=6, limit=3, ids=list(range(8)))
w = list(Am)[0]; st = px.norm_stats(D, [w])[0]; p = A.window(w); z = px.infer(A.net, D.V(w)[:, 256:832, 0:576], st); assert np.abs(z[64:512, :512] - p[320:768, :512]).max() < 1e-4          # a tile across the cut at 512 gives the same map
U = px.us(); r = U.score(px.make_win(U, D.T(w), D.P(w)), p, 0, 0)[0.05]; t = TU[w]; A_ = px.smooth(p); tau = float(np.percentile(A_.ravel()[run.unpack(t)], 95))
assert np.array_equal(r['uid'], t['uid']) and np.array_equal(r['tmed'], t['tmed']) and abs(r['tau'] - tau) < 1e-6 and np.allclose(r['r'], px.rec_at(A_, t, r['tau'])); ok('reader A: no seam between tiles; cached scorer = unitscore.score; record fields ' + str(len(r_)))
print('A timing (CPU, busy machine):', {k: round(v, 2) for k, v in tm.items()}, '| parameters', sum(x.numel() for x in A.net.parameters()), '| GMAC per training crop', round(px.macs(A.net), 2), '| footprint', round(px.guard(), 1), 'GB', flush=True)
# 6 readers B and C on one 512 tile: the same maps as the project's argus3 code, frame, one fine-tuning step, one linear fit
B = readers.ReaderB(D, 'cpu').fit(None, None, None, 0, 0); w = Q[0]['host']; x = np.asarray(D.V(w)[:, 256:768, 256:768]); a0 = B.a.predict(x.astype(np.float32)); assert np.abs(B.maps(x)[0] - readers.back(a0)).max() < 1e-5; assert np.array_equal(readers.back(a0)[8:, 8:], a0[:-8, :-8])
v, l = readers.context(D, w, SN['v'][0], SN['l'][0], *SN['yx'][0]); assert (l != 255).sum() == (SN['l'][0] != 255).sum(); y, x_ = SN['yx'][0]; assert np.array_equal(v, D.V(w)[:, np.clip(y - 48, 0, 768):np.clip(y - 48, 0, 768) + 256, np.clip(x_ - 48, 0, 768):np.clip(x_ - 48, 0, 768) + 256]); ok(f'argus3 maps equal a3k0.predict; frame shift; untouched crop in context = the window itself; footprint {px.guard():.1f} GB')
C = readers.ReaderC(D, 'cpu'); S3, N3 = px.take(SR, [0, 1]), px.take(SN, [0, 1]); t0 = time.time(); C.fit(S3, N3, [0, 1], 1); C.fit(S3, N3, [1], 2); z = C.maps(x); assert z.shape == (2, 512, 512) and np.isfinite(z).all()
hd = C.head; C.heads = [(hd.weight.detach().numpy().ravel().copy(), float(hd.bias.detach()[0]))]; assert np.abs(C.maps(x)[0] - readers.back(a0)).max() < 1e-4; ok(f"reader C: linear fits; argus3's own last layer put back gives argus3's map; {time.time() - t0:.0f} s, footprint {px.guard():.1f} GB")
px.by_bin = keep; print('ALL OK (readers A, C and the data path), no score shown')
