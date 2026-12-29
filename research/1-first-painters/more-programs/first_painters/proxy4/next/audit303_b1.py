"""
QUESTION: do the readers' RAW scores (logit = net output before the sigmoid) differ between a painted letter and the SAME px left bare?
VIEWS = the trainers' own swap pairs, first N = 50 batches x 8 pairs x 2 views x seeds 511-513 (fixed here before any number; B2's sample), as fed in training (normalised, augmented; both views of a pair share the augmentation).
SIDES: '0211' = STEP 2's trainer and kit, read by STEP2 and by FU5; 'P4' = FU5's own trainer and kit, read by FU5 (the reference). Net of seed s reads seed s's own batches.

PER VIEW: d = mean over its letter px (label 1) of [logit in its own view - logit at the same px in the partner view (label 0)]. Views with no paint at all (the 3.8 % / 2.4 %) are kept apart (1u).
PRINTED per side and reader: mean d over views with a 95 % LETTER bootstrap (2 000 draws, rng 303; unit = the painted letter: scroll + ink.I[:, 2], the id by which the trainer itself tells letters apart; all views and seeds of a drawn letter come together); median d; share of views with d > 0; mean logit in the two views; mean d per seed; 1u apart.
LIMITS: (a) no place bootstrap (0211: 3 windows hold nearly all views), so the interval covers letters, not papyrus places or training runs (3 nets); (b) the partner view has its own letter painted elsewhere in the crop, so d is letter paint against a bare spot in a crop that holds other paint; (c) in-sample: these are training pairs (0211 crops are new to FU5).
"""
import sys, os, json, runpy, argparse, hashlib, time, resource, numpy as np
NEXT = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [NEXT, os.path.dirname(NEXT)]; os.environ['PREP0211_NEXT'] = NEXT; F0 = 'LABS/first_painters/'; P4 = f'{F0}/data/teach/paris4'; C = f'{F0}/code/proxy4/prep0211'; N = 50; NB = 2000
os.environ['LE_DIALS'] = f'{F0}/data/teach/dials'; os.environ.setdefault('PROXY_GB', '12')      # the Mac checks' own settings; the trainer checks the dials' md5 itself
md5 = lambda b: hashlib.md5(b).hexdigest(); md5f = lambda p: md5(open(p, 'rb').read()); SEEDS = (511, 512, 513)
SIDE = {'0211': (f'{C}/train3p0211fu5_W2M4.py', 'ef6b9beae0ea6a3cdad5bff56842c177', f'{P4}/prep0211/kit_0211_297W2F', '9720ffd9def71834a10468d801e086e2', 'q0211', 'HOSTS_0211.npz', ('STEP2', 'FU5')),
        'P4': (f'{NEXT}/train3p4fu5.py', '9dbebef4c599ca06dced312d985f8861', f'{P4}/podkit_g2b', '9ceff8c753d76887dca16686a11bce61', 'p4', 'HOSTS_P4.npz', ('FU5',))}
REF = {'0211': {s: (f'{P4}/prep0211/refs0211/REF_s{s}.steplog.json', h) for s, h in zip(SEEDS, ('1a8da7a024f9ae01ddc32132371712a7', 'e6e9932f0e1ae96bcd7b585f96a34af0', '0649821dc2f3de79b5ec92f3e9817f82'))},
       'P4': {s: (f'{F0}/data/pod_out/r3-fu5-{s}/out/T3__FU5__0B__s{s}.steplog.json', h) for s, h in zip(SEEDS, ('537490a19d7427bb113950577615e4bc', '90df7854106abedd40d85051f25787c2', 'fad9f3136476a8939e972eb136e84ab0'))}}
WT = {511: '6659a63899da3626af96f606c2728b01', 512: 'd0862c3a71447b2a1d437673a0fbfb8d', 513: 'c38bae39fd07d5e94506e383ce3ae3ff'}
def die(m): sys.exit(f'REFUSED: {m}')
def aug(v, l, r, z):
    """audit303_a23 e02edfeb's aug(), its own line: the trainer's augmentation -> view, labels, and the same turn for a mask"""
    g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5; v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; s = lambda a, ax: np.rot90(a, q, axes=ax)[..., ::-1] if f else np.rot90(a, q, axes=ax); return s(v, (1, 2)), s(l, (0, 1)), lambda m: s(m, (0, 1))
def gap(own, partner, L): return float(own[L].mean(dtype=np.float64)), float(partner[L].mean(dtype=np.float64))
def boot(d, key):
    """mean of d over views, 95 % interval by drawing whole letters"""
    _, u = np.unique(key, return_inverse=True); n = u.max() + 1; S, c = np.bincount(u, d, n), np.bincount(u, minlength=n); r = np.random.default_rng(303); q = np.array([S[i].sum() / c[i].sum() for i in (r.integers(0, n, n) for _ in range(NB))]); return float(d.mean()), *(float(x) for x in np.percentile(q, [2.5, 97.5])), int(n)
def same(X, Y, row):
    """-> 'md5' | 'sum' | None"""
    if md5(np.ascontiguousarray(Y).tobytes()) != row['y_md5']: return None
    return 'md5' if md5(np.ascontiguousarray(X).tobytes()) == row['x_md5'] else 'sum' if abs(float(np.asarray(X, np.float64).sum()) - row['x_sum']) <= 1e-6 * abs(row['x_sum']) else None
def selftest():
    r = np.random.default_rng(1); z = np.linspace(-1, 1, 17, dtype=np.float32)[:, None, None]; v = r.normal(0, 1, (17, 32, 32)).astype(np.float32); l = np.zeros((32, 32), np.uint8); l[3:9, 5:20] = 1; _, m, T = aug(v, l, np.random.default_rng(5), z); own = r.normal(0, 1, (32, 32)); par = own.copy(); own[T(l == 1)] += 2.
    a, b = gap(own, par, T(l == 1)); k = np.repeat(np.arange(200), 5); e = np.repeat(r.normal(0, 1, 200), 5) + .5; w = boot(e, k); w1 = boot(e, np.arange(1000)); X, Y = v.copy(), l; row = dict(y_md5=md5(np.ascontiguousarray(Y).tobytes()), x_md5=md5(X.tobytes()), x_sum=float(X.astype(np.float64).sum())); X2 = X.copy(); X2[0, 0, 0] += 1
    ok = [np.array_equal(m == 1, T(l == 1)), abs(a - b - 2) < 1e-9, w[1] < w[0] < w[2], w[3] == 200, (w[2] - w[1]) > 1.8 * (w1[2] - w1[1]), same(X, Y, row) == 'md5', same(X, Y, row | dict(x_md5='0')) == 'sum', same(X2, Y, row) is None, same(X, 1 - Y, row) is None]
    print('SELFTEST', 'PASS' if all(ok) else 'FAIL', [bool(q) for q in ok]); return all(ok)
def part(side, s, out, wf, K, dry):
    (dry or not os.path.exists(out)) or die('exists'); t0 = time.time(); tr, tm, kit, km, sub, h, rd = SIDE[side]; (md5f(tr), md5f(f'{kit}/MANIFEST.json')) == (tm, km) or die('trainer / kit'); rf, rh = REF[side][s]; md5f(rf) == rh or die('reference'); ref = json.load(open(rf))['batches']; [ref[k]['k'] == k or die('reference order') for k in range(K)]
    G = runpy.run_path(tr, run_name='b1'); R2, A = G['R2'], G['A']; X15 = R2.X15; cg5, px, a2, _ = A.frozen(); G['stem3'].add(px, a2); import torch, cv2; torch.set_num_threads(4); G['stem3'].full_precision(); cv2.setNumThreads(1); M = {}
    if not dry:
        import readers_firstlook0211 as RF; md5f(RF.__file__) == '4ddf372b693a6a8d405b6147f680deee' or die('readers'); W = {'FU5': RF.W['FU5'][s - 511]}; f'__s{s}.pt' in W['FU5'][0] or die('FU5 seed')
        if 'STEP2' in rd: W['STEP2'] = {int(p.split('__s')[-1][:3]): (p, q) for p, q in json.load(open(wf))}[s]; W['STEP2'][1] == WT[s] or die('STEP2 weights')
        for n in rd: md5f(W[n][0]) == W[n][1] or die(W[n][0]); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(W[n][0], map_location='cpu')); M[n] = m.eval()
    def f(m, X):
        with torch.no_grad(): return m(torch.from_numpy(np.ascontiguousarray(X))).float().numpy()      # LOGIT: no sigmoid
    a = argparse.Namespace(pack=f'{F0}/data/cgen5/pack', split=f'{F0}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='/dev/null', kit=f'{kit}/{sub}', items=f'{kit}/items', hosts=f'{kit}/g2/{h}', cfile=f'{kit}/g2/C_PUBF.json', steps=19200, dry=False, device='cpu', helpers=0)
    cap = []; o = X15.swapped
    def sw(p, ink, q, seed): r = o(p, ink, q, seed); cap.append(r); return r
    X15.swapped = sw; z, F, _ = R2.build(a, px, a2, '0B', s, json.load(open(a.split)), 'U4R0'); P = cap[-1]; ink = P.ink_; nl = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; X15.LOG = []; rows, keys, eq = [], [], {'md5': 0, 'sum': 0}; wins = {}
    for k in range(K):
        X, Y = z.at(k); q = same(X, Y, ref[k]) or die(f'{side} seed {s} batch {k} is not the reference batch'); side == 'P4' or q == 'md5' or die(f'seed {s} batch {k}: 0211 needs md5'); eq[q] += 1; S = {n: f(m, X[16:]) for n, m in M.items()}
        for i in range(8):
            X15.LOG.clear(); r = np.random.default_rng([z.seed, 8686, k, i]); va, vb, la, lb, bare, w = P.duo(r); js = r.bit_generator.state; e = X15.LOG[-1]; it = (int(e['i']), int(e['key'][0])); e['w'] == w[0] or die('log is not this pair'); wins[w[0]] = wins.get(w[0], 0) + 1; T = None
            for j, (v, l) in enumerate(((va, la), (vb, lb))): r.bit_generator.state = js; xv, yl, T = aug(v, l, r, nl); m = 16 + 2 * i + j; (np.array_equal(xv, X[m]) and np.array_equal(yl, Y[m])) or die(f'seed {s} batch {k} pair {i} view {j} not rebuilt')
            for j, (v, l) in enumerate(((va, la), (vb, lb))):
                L = T(l == 1); own, par = 2 * i + j, 2 * i + 1 - j; (Y[16 + own][L] == 1).all() and (Y[16 + par][L] == 0).all() and L.any() or die('labels'); keys.append(f'{ink.sc[it[j]]}|{int(ink.I[it[j], 2])}')
                rows.append([s, int((v != bare).any()), int(L.sum())] + [g for n in rd for g in (gap(S[n][own], S[n][par], L) if M else (0., 0.))])
        if k % 10 == 9: print(f'{side} seed {s} batch {k + 1} {time.time() - t0:.0f} s', flush=True)      # progress only, no score
    rows = np.array(rows, np.float64); print(f'{side} seed {s}: {K} batches, md5-equal {eq["md5"]}, by sums {eq["sum"]}; views {len(rows)}, unpainted {int((rows[:, 1] == 0).sum())}; letters {len(set(keys))}; windows {dict(sorted(wins.items(), key=lambda q: -q[1])[:4])}; peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB; {time.time() - t0:.0f} s', flush=True)
    if not dry: np.savez(out, rows=rows, keys=np.array(keys), meta=np.array(json.dumps(dict(side=side, seed=s, K=K, readers=rd, eq=eq, windows=wins, code=md5f(os.path.abspath(__file__)))))); print('PART', out, md5f(out))
def join(out, fs):
    os.path.exists(out) and die('exists'); Z = {}; me = md5f(os.path.abspath(__file__)); J = dict(what='(303) follow-up B1, report-only, no word', code=me, N=N, parts={q: md5f(q) for q in fs}, sides={}, identity={})
    for q in fs: z = np.load(q, allow_pickle=False); m = json.loads(str(z['meta'])); m['code'] == me and m['K'] == N or die(f'{q}: other code or sample'); Z[(m['side'], m['seed'])] = (z['rows'], z['keys']); J['identity'][f"{m['side']} {m['seed']}"] = dict(m['eq'], windows=m['windows'])
    len(fs) == 6 and set(Z) == {(a, s) for a in SIDE for s in SEEDS} or die('need the six parts'); print(f'{"":14s}{"views":>6s}{"letters":>8s}{"mean d [95 % letters]":>30s}{"median":>9s}{"d > 0":>7s}{"painted":>9s}{"bare":>9s}   per seed 511 512 513')
    for a in SIDE:
        R = np.concatenate([Z[(a, s)][0] for s in SEEDS]); K = np.concatenate([Z[(a, s)][1] for s in SEEDS])
        for i, n in enumerate(SIDE[a][6]):
            for nm, pick in (('painted', R[:, 1] == 1), ('1u', R[:, 1] == 0)):
                if not pick.any(): continue
                r = R[pick]; own, par = r[:, 3 + 2 * i], r[:, 4 + 2 * i]; d = own - par; b = boot(d, K[pick]); ps = [float(d[r[:, 0] == s].mean()) if (r[:, 0] == s).any() else None for s in SEEDS]
                J['sides'][f'{a} {n} {nm}'] = dict(views=len(d), letters=b[3], mean=b[0], lo=b[1], hi=b[2], median=float(np.median(d)), share_pos=float((d > 0).mean()), logit_own=float(own.mean()), logit_partner=float(par.mean()), per_seed=ps)
                print(f'{a + " " + n + (" 1u" if nm == "1u" else ""):14s}{len(d):6d}{b[3]:8d}{f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]":>30s}{np.median(d):+9.3f}{(d > 0).mean():7.3f}{own.mean():+9.3f}{par.mean():+9.3f}   ' + ' '.join('-' if q is None else f'{q:+.3f}' for q in ps))
    json.dump(J, open(out, 'w'), indent=1); print('identity', J['identity']); print('JSON', out, md5f(out))
if __name__ == '__main__':
    v = sys.argv[1:]
    if v == ['selftest']: sys.exit(0 if selftest() else 1)
    if v[:1] == ['part'] and len(v) == 5: part(v[1], int(v[2]), v[3], v[4], N, False)
    elif v[:1] == ['dry'] and len(v) == 4: part(v[1], int(v[2]), None, None, int(v[3]), True)
    elif v[:1] == ['join'] and len(v) == 8: join(v[1], v[2:])
    else: sys.exit(__doc__)
