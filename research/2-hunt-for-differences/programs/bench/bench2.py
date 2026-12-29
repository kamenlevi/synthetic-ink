"""lab bench (G4 of GROUNDWORK_0211.md): faint-paint learnability bench. Design: BENCH_DESIGN.md. Report-only.
the painter lab's code is used from fcode/ (an md5-identical copy, never edited): swap4.py on pair4 / dose4 / gate4 supplies world(), pool(), the paint, the reader (net S) and a2.train.
This file adds only: reading on chosen crops with chosen weights (as read_swap4.py does), a training call with the bench's own seeds (as gate4.train does), the report, and power.


  bench.py read  SET CELL --draw D [--n 320] [--threads 4]                         one cell a process; writes runs/READ_<SET>_<CELL>_d<D>.npz (per-crop AUCs only, no pixels)
  bench.py report SET [--draw D] [--arms XH,L]                                      combines both cells (--arms: pc2 only, may leave out the optional XL), prints POWER first, then the lines; PC1 compares with SWAP_READ.json
  bench.py train ARM:CELL:SEED[,..] --steps N --device mps --go GOFILE [--helpers 3]  gate4.train's own steps, bench seeds 7201-7299, writes runs/BENCH__<ARM>__<CELL>__s<SEED>__n<N>.{pt,json}
  SET = pc1 (the painter lab's own weights: pair4_set L-1B, swap4_set XL-1B, s231-234) | pc2 (the bench's XL-1B runs, seeds 7201+)"""
import os, sys, json, time, argparse, hashlib, resource, gc
LAB = 'LABS/'; NEXT = f'{LAB}/fcode/code/proxy4/next'; sys.path.insert(0, NEXT)
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
FS = 'LABS/first_painters/'; PACK = f'{FS}/data/cgen5/pack'; SPLIT = f'{FS}/data/a3speed/kit_real_v3/SPLIT3.json'; INKR = 'DISK/prizes_renders/the painter lab/a3main'
TEACH = f'{FS}/data/teach'; SWAP_READ = f'{TEACH}/SWAP_READ.json'; RUNS = f'{LAB}/runs'; ODDS = f'{LAB}/PC2_MISS_ODDS.txt'
PIN = {SPLIT: '9a50c243ad3e181ed336c78768dbcb63', f'{PACK}/MANIFEST_V5.json': 'd5f670278f7ac87e060b37027d1c19a0', f'{PACK}/STORES.json': 'c6613df7b9be73e4a0276c49d6ffdb81',
       f'{TEACH}/PAIR4_SET.md5': 'fddb3e4cc0ab8ec9ec09da06b62b3918', f'{TEACH}/SWAP4_SET.md5': '8ac0e004f07c2935a71a13afad386704', SWAP_READ: '912c1dc90616f9767c6c39b0002e7ae0'}
SCROLL = 'PHerc0814'; OWN, HELD = '1B', '1A'
SETS = {'pc1': {'L': (f'{TEACH}/pair4_set', (231, 232, 233, 234)), 'XL': (f'{TEACH}/swap4_set', (231, 232, 233, 234)), 'H': (f'{TEACH}/pair4_set', (231, 232, 233, 234)), 'XH': (f'{TEACH}/swap4_set', (231, 232, 233, 234))},
        'pc2': {'L': (RUNS, (7205, 7206)), 'XL': (RUNS, (7201, 7202)), 'XH': (RUNS, (7203, 7204, 7207, 7208))}}                # amendment 2: XH judged on 4 seeds (pairs A + A2), PC2_MISS_ODDS
VAL = {'L': 'L', 'XL': 'L', 'H': 'H', 'XH': 'H'}                                     # what each arm is read on, as read_swap4.py (XL on L's crops, XH on H's)
SCR = ('XL', 'XH')                                                                   # readers that also read the scrambled-paint control (held-out crops)
BENCH_SEEDS = range(7201, 7300)

def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def refuse(*a, **k): raise AssertionError('REFUSED: lab bench never reads LIST_ea1')
def foot():
    try:
        import subprocess; o = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True, timeout=30).stdout
        return [l for l in o.splitlines() if 'Footprint' in l][0].split('Footprint:')[1].strip()
    except Exception: return f'maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB'
def load():
    """the painter lab's chain exactly as read_swap4.py imports it: swap4 on pair4 / dose4 / gate4"""
    for p, m in PIN.items(): assert md5f(p) == m, f'REFUSED: {p} changed'
    import swap4; G, A, T = swap4.G, swap4.A, swap4.T
    import screen2d as S; S.real3.sel = refuse; S.Sel = refuse                          # the LIST_ea1 readers can't be called from here
    return swap4, G, A, T
def slim(ink, keep):
    """frees the paint of letters no pool here can draw (other scrolls of the fold); drawn letters untouched (lab sim's slim, the checker-checked)"""
    n = 0
    for i in range(len(ink.D)):
        if i not in keep and ink.D[i] is not None: ink.D[i] = None; n += 1
    return n

def weights(G, A, setname):
    """-> {(arm, seed): path stem}, each checked against its record, its set file and today's code"""
    full = G.code(); old = {k: v for k, v in full.items() if k != 'swap4.py'}; W = {}
    setmd5 = {}
    for f in ('PAIR4_SET.md5', 'SWAP4_SET.md5'):
        for l in open(f'{TEACH}/{f}'): m, n = l.split(); setmd5[n] = m
    for arm, (d, seeds) in SETS[setname].items():
        for s in seeds:
            nm = f'G4__{arm}__{OWN}__s{s}' if setname == 'pc1' else f'BENCH__{arm}__{OWN}__s{s}__n19200'; f = f'{d}/{nm}'; J = json.load(open(f + '.json')); w = A.md5f(f + '.pt')
            assert (J['arm'], J['cell'], J['seed']) == (arm, OWN, s) and w == J['weights'] and J['steps'] == 19200 and not J['dry'], f'REFUSED: {f}'
            if setname == 'pc1': assert setmd5[nm + '.pt'] == w and setmd5[nm + '.json'] == A.md5f(f + '.json') and J['device'] == 'mps' and J['code'] == (full if arm[0] == 'X' else old), f'REFUSED: {f} not as filed'
            else: assert J['code'] == full and J.get('bench') is True, f'REFUSED: {f} not a bench run of this code'
            W[arm, s] = f
    return W

def read(a):
    """one cell, one process. Per crop pool (L, then H): a fresh world (seed 1, scroll 0814) and read_swap4.py's crops, world freed, then every reader of that pool. Per-crop AUCs only.
    SCRAMBLED-PAINT CONTROL (held-out cell, readers XL / XH): bare crop + its own paint (painted - bare) with the pixels shuffled in the plane (one permutation for all 17 layers, rng [5607, cell, j]): same paint, no letter shape or place"""
    swap4, G, A, T = load(); import torch, cv2, numpy as np; torch.set_num_threads(a.threads); cv2.setNumThreads(1); cg5, px, a2, run = A.frozen(); sp = json.load(open(SPLIT))
    assert a.set != 'pc2' or os.path.exists(ODDS), 'REFUSED: PC-2 miss odds not filed before reading'
    assert a.cell in (OWN, HELD) and a.n == 320; out = f'{RUNS}/READ_{a.set}_{a.cell}_d{a.draw}.npz'; assert not os.path.exists(out), f'REFUSED: {out} exists'; os.makedirs(RUNS, exist_ok=True)
    W = weights(G, A, a.set); t0 = time.time(); R = {}; ci = A.CELLS.index(a.cell)
    for u in sorted({VAL[arm] for arm in SETS[a.set]}, key='LH'.index):
        tw = time.time(); D, TU, Wn, src, ink = T.world(PACK, px, a2, a.cell, SPLIT, INKR, sp, 1, scroll=SCROLL); assert not any(str(g).startswith('i') for g in D.t), 'REFUSED: an inner store is open'
        keep = {int(i) for b in ink.plain_by for i in b}; freed = slim(ink, keep); print(f'{a.cell} pool {u}: world {time.time() - tw:.0f} s, windows {len(Wn)}, letters {len(keep)}, freed {freed}, {foot()}', flush=True)
        q = G.pool(u, a2, px, D, TU, Wn, 1, ink, src); X = [q.one(np.random.default_rng([a.draw, ci, j])) for j in range(a.n)]
        R[f'place_{u}'] = np.array([D.seg[x[3][0]] for x in X]); R[f'win_{u}'] = np.array([str(x[3][0]) for x in X]); R[f'cls_{u}'] = np.array([int(x[3][1]) for x in X]); assert {str(x[3][2]) for x in X} == {SCROLL}
        Y = [x[1] for x in X]; P = [np.ascontiguousarray(x[0]) for x in X]; B = [np.ascontiguousarray(x[2]) for x in X]; del X, q, D, TU, Wn, src, ink; gc.collect()
        R[f'labink_{u}'] = np.array([(y == 1).sum() for y in Y]); t2 = time.time(); print(f'{a.cell} pool {u}: {a.n} crops in {t2 - tw:.0f} s, {len(set(R[f"place_{u}"]))} places, {foot()}', flush=True)
        def scr(j):
            d = (P[j] - B[j]).reshape(P[j].shape[0], -1); pm = np.random.default_rng([5607, ci, j]).permutation(d.shape[1]); return (B[j] + d[:, pm].reshape(P[j].shape)).astype(np.float32)
        for (arm, s), f in sorted(W.items()):
            if VAL[arm] != u: continue
            m = px.build_net(a2.NETS['S']); m.load_state_dict(torch.load(f + '.pt', map_location='cpu', weights_only=True)); m = m.eval()
            go = lambda L: np.concatenate([m(torch.from_numpy(np.stack(L[b:b + 16]).astype(np.float32))).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 16)])
            with torch.no_grad():
                op, ob = go(P), go(B); R[f'{arm}_{s}_in'] = np.array([G.auc(x, y) for x, y in zip(op, Y)]); R[f'{arm}_{s}_out'] = np.array([G.auc(x, y) for x, y in zip(ob, Y)])
                mp = ob.mean(0); R[f'{arm}_{s}_cpos'] = np.array([G.auc(mp, y) for y in Y])                   # (85) CROP POSITION, report-only here: the mean answer to bare crops against each crop's labels
                if a.cell == HELD and arm in SCR: osr = go([scr(j) for j in range(a.n)]); R[f'{arm}_{s}_scr'] = np.array([G.auc(x, y) for x, y in zip(osr, Y)])
            print(f'  {arm} s{s}: read in {time.time() - t2:.0f} s', flush=True); t2 = time.time()
        del P, B, Y; gc.collect()
    np.savez(out[:-4] + '.tmp.npz', **R); os.replace(out[:-4] + '.tmp.npz', out)
    json.dump(dict(set=a.set, cell=a.cell, draw=a.draw, n=a.n, scroll=SCROLL, readers={f'{k[0]}_{k[1]}': (W[k], md5f(W[k] + '.pt')) for k in W}, code=G.code(), bench=md5f(os.path.abspath(__file__)),
                   out_md5=md5f(out), footprint=foot(), sec=time.time() - t0, threads=a.threads, time=time.strftime('%Y-%m-%d %H:%M:%S')), open(out[:-4] + '.json', 'w'), indent=1)
    print(f'{a.cell}: done in {time.time() - t0:.0f} s, {out} {md5f(out)}, {foot()}', flush=True)

def add_t(G, V, Gp): return G.add(V, Gp)
def diff_range(G, own, held, plo, phe):
    """(85) MEMORY face: mean(own) - mean(held); variance = both sides' place variances (gate4.add's bootstrap, each its own t) + the per-seed differences' variance (own t) -> mean, half-width, se"""
    import numpy as np
    from scipy import stats
    def pv(x, g):
        u = x.mean(0); g = np.unique(g, return_inverse=True)[1]; k = g.max() + 1; w = np.random.default_rng(4).integers(0, k, (2000, k)); s, c = np.bincount(g, u), np.bincount(g); e = c.sum() ** 2 / (c ** 2).sum()
        return (s[w].sum(1) / c[w].sum(1)).var() * e / (e - 1), e - 1
    vo, do = pv(own, plo); vh, dh = pv(held, phe); dseed = own.mean(1) - held.mean(1); vs = dseed.var(ddof=1) / len(dseed)
    hw = (stats.t.ppf(.975, do) ** 2 * vo + stats.t.ppf(.975, dh) ** 2 * vh + stats.t.ppf(.975, len(dseed) - 1) ** 2 * vs) ** .5
    return float(own.mean() - held.mean()), float(hw), float((vo + vh + vs) ** .5)
def components(G, x, g):
    """variance components of gate4.add for one cell: (place variance of the mean, its dof, seed variance of the mean, seeds, places)"""
    import numpy as np
    u = x.mean(0); gi = np.unique(g, return_inverse=True)[1]; k = gi.max() + 1; w = np.random.default_rng(4).integers(0, k, (2000, k)); s, c = np.bincount(gi, u), np.bincount(gi); e = c.sum() ** 2 / (c ** 2).sum()
    vp = (s[w].sum(1) / c[w].sum(1)).var() * e / (e - 1); vs = x.mean(1).var(ddof=1) / len(x); return dict(vp=float(vp), dp=float(e - 1), vs=float(vs), seeds=len(x), places=int(k), eff_places=float(e))
def power_lines(C, places=None, seeds=None):
    """P(word) for a reading whose place and seed variances are C's, scaled to `places` / `seeds` (the place variance of the mean ~ 1 / places; crops a side fixed at 320)"""
    from scipy import stats
    P = places or C['places']; S = seeds or C['seeds']; pe = C['eff_places'] * P / C['places']; vp = C['vp'] * C['eff_places'] / pe; vs = C['vs'] * C['seeds'] / S
    hw = (stats.t.ppf(.975, max(pe - 1, 1)) ** 2 * vp + stats.t.ppf(.975, max(S - 1, 1)) ** 2 * vs) ** .5; se = (vp + vs) ** .5
    learned = lambda g: float(stats.norm.cdf((g - .05 - hw) / se)); g80 = .05 + hw + stats.norm.ppf(.8) * se
    return dict(places=P, seeds=S, hw=float(hw), se=float(se), learned={g: learned(g) for g in (.046, .065, .08, .13)}, g80=float(g80))

EXPECT = {  # FILED BEFORE ANY BENCH NUMBER (BENCH_DESIGN.md s.4): words and ranges, from SWAP_READ.json 912c1dc9 (the painter lab), replayed by the checker 13:47
    'pc1': dict(words={'L': 'TOO HARD TO LEARN', 'XL': 'TOO HARD TO LEARN', 'H': 'TOO HARD TO LEARN', 'XH': 'LEARNED'}, changes={'XL-L': 'HELPS', 'XH-H': 'HELPS'}, tol=.0015),
    'pc2': dict(words={'L': 'TOO HARD TO LEARN', 'XH': 'LEARNED', 'XL': 'not LEARNED'}, held={'L': (.0014, .0103), 'XH': (.0903, .1706), 'XL': (.0320, .0598)}, memory={'L': (.1368, .2459), 'XH': (-.0973, -.0012), 'XL': (-.0563, .0128)})}
SCR_MAX = .01                                                                        # scrambled-paint control: |mean gain| under the +.01 size rule, for every reader set that reads it
def report(a):
    swap4, G, A, T = load(); import numpy as np
    from scipy import stats
    Z = {c: np.load(f'{RUNS}/READ_{a.set}_{c}_d{a.draw}.npz') for c in (OWN, HELD)}; Jr = {c: json.load(open(f'{RUNS}/READ_{a.set}_{c}_d{a.draw}.json')) for c in (OWN, HELD)}
    for c in Z: assert md5f(f'{RUNS}/READ_{a.set}_{c}_d{a.draw}.npz') == Jr[c]['out_md5'], 'REFUSED: a reading file changed'
    arms = [x for x in ('L', 'XL', 'H', 'XH') if x in SETS[a.set]]; seeds = {arm: SETS[a.set][arm][1] for arm in arms}; pl = lambda c, arm: Z[c][f'place_{VAL[arm]}']
    for arm in arms: assert not set(pl(OWN, arm)) & set(pl(HELD, arm)), 'REFUSED: a place on both sides'
    def st(arm, c, k):
        f = {'gain': lambda s: Z[c][f'{arm}_{s}_in'] - Z[c][f'{arm}_{s}_out'], 'memory': lambda s: Z[c][f'{arm}_{s}_out'] - .5, 'cpos': lambda s: Z[c][f'{arm}_{s}_cpos'] - .5, 'scr': lambda s: Z[c][f'{arm}_{s}_scr'] - Z[c][f'{arm}_{s}_out']}[k]
        return np.stack([f(s) for s in seeds[arm]])
    show = lambda v: f'{v[0]:+.4f} [{v[0] - v[1]:+.4f}, {v[0] + v[1]:+.4f}]'; word = lambda v: 'LEARNED' if v[0] - v[1] > .05 else 'TOO HARD TO LEARN' if v[0] < .05 or v[0] - v[1] <= 0 else 'OPEN'
    within = lambda v: v[0] - v[1] > -.05 and v[0] + v[1] < .05
    O = {}; L = []; P = {}
    for arm in arms:
        h = G.add([st(arm, HELD, 'gain')], [pl(HELD, arm)]); o = G.add([st(arm, OWN, 'gain')], [pl(OWN, arm)]); me = G.add([st(arm, OWN, 'memory')], [pl(OWN, arm)]); mh = G.add([st(arm, HELD, 'memory')], [pl(HELD, arm)])
        fa = diff_range(G, st(arm, OWN, 'memory'), st(arm, HELD, 'memory'), pl(OWN, arm), pl(HELD, arm)); cp = G.add([st(arm, OWN, 'cpos')], [pl(OWN, arm)]); sc = G.add([st(arm, HELD, 'scr')], [pl(HELD, arm)]) if arm in SCR and f'{arm}_{seeds[arm][0]}_scr' in Z[HELD] else None
        O[arm] = dict(held=h, own=o, memory=me, memory_held=mh, face85=fa[:2], crop_position=cp, scrambled=sc, word=word(h), seeds=st(arm, HELD, 'gain').mean(1).round(4).tolist())
        C = components(G, st(arm, HELD, 'gain'), pl(HELD, arm)); P[arm] = power_lines(C); _, fhw, fse = fa; P[arm]['mem_pass_if_0'] = float(stats.norm.cdf((.05 - fhw) / fse) - stats.norm.cdf((-.05 + fhw) / fse)); P[arm]['components'] = C
    L.append('POWER (printed first; each reader set\'s own variance components, held-out side; 320 crops a side):')
    for arm in arms: pw = P[arm]; L.append(f'  {arm}: {pw["places"]} places, {pw["seeds"]} seeds, half-width {pw["hw"]:.4f}, se {pw["se"]:.4f} | P(LEARNED | true g): ' + ', '.join(f'{g:+.3f}: {q:.2f}' for g, q in pw['learned'].items()) + f' | P(LEARNED) >= .80 from g = {pw["g80"]:+.3f} | (85) face two-sided: P(within +-.05 | no memory) {pw["mem_pass_if_0"]:.2f}')
    for arm in arms:
        x = O[arm]; L.append(f'{arm}: held-out gain {show(x["held"])} {x["word"]} | own gain {show(x["own"])} | MEMORY own spots .50 {show(x["memory"])} {"WITHIN .05 OF .50" if within(x["memory"]) else "NOT WITHIN .05 OF .50"} | held-out spots .50 {show(x["memory_held"])}'
                 + f' | (85) own minus held {show(x["face85"])} {"PASSES MEMORY (two-sided, provisional)" if within(x["face85"]) else "NOT PASSED (two-sided)"} | CROP POSITION (report-only) {show(x["crop_position"])} | each seed {x["seeds"]}')
        if x['scrambled'] is not None: L.append(f'   SCRAMBLED-PAINT CONTROL, {arm} readers, held-out crops (same paint, pixels shuffled in the plane): gain {show(x["scrambled"])} {"NO GAIN (|mean| < .01)" if abs(x["scrambled"][0]) < SCR_MAX else "GAIN SEEN: THE BENCH MAKES GAIN WITHOUT LETTERS"}')
    for w, u in (('XL', 'L'), ('XH', 'H')):
        if w in arms and u in arms: d = G.add([st(w, HELD, 'gain') - st(u, HELD, 'gain')], [pl(HELD, w)]); O[f'{w}-{u}'] = dict(change=d, word='HELPS' if d[0] - d[1] > 0 else 'HARMS' if d[0] + d[1] < 0 else 'NOT SHOWN'); L.append(f'{w} minus {u}, held-out: {show(d)} {O[f"{w}-{u}"]["word"]}')
    L.append('CUE-ONLY LINE (83): 0 by construction here (the painter lab\'s paint S changes nothing beyond the stroke). On 0211 crops it is checked byte for byte.')
    E = EXPECT[a.set]; ok = True; chk = []
    for arm, w in E['words'].items():
        if arm not in O: continue
        g = (O[arm]['word'] != 'LEARNED') if w == 'not LEARNED' else (O[arm]['word'] == w); ok &= g; chk.append(f'{arm} word {O[arm]["word"]} (filed {w}) {"OK" if g else "OFF"}')
    for arm in SCR:
        if arm in O and O[arm]['scrambled'] is not None: g = abs(O[arm]['scrambled'][0]) < SCR_MAX; ok &= g; chk.append(f'{arm} scrambled {O[arm]["scrambled"][0]:+.4f} (filed |.| < .01) {"OK" if g else "OFF"}')
    if a.set == 'pc1':
        for k, w in E['changes'].items(): g = O[k]['word'] == w; ok &= g; chk.append(f'{k} {O[k]["word"]} (filed {w}) {"OK" if g else "OFF"}')
        F = json.load(open(SWAP_READ))
        for arm, fk in (('L', '1B L'), ('XL', '1B XL'), ('H', '1B H'), ('XH', '1B XH')):
            for k in ('held', 'own', 'memory'):
                b, f = O[arm][k], F[fk][k]; dm, dh = b[0] - f[0], b[1] - f[1]; g = abs(dm) <= E['tol'] and abs(dh) <= E['tol']; ok &= g; chk.append(f'REPLAY {arm} {k}: bench {b[0]:+.5f} +- {b[1]:.5f} | the painter lab {f[0]:+.5f} +- {f[1]:.5f} | diff {dm:+.5f} / {dh:+.5f} {"OK" if g else "OFF"}')
        for k, fk in (('XL-L', '1B L change'), ('XH-H', '1B H change')):
            b, f = O[k]['change'], F[fk]; dm, dh = b[0] - f[0], b[1] - f[1]; g = abs(dm) <= E['tol'] and abs(dh) <= E['tol']; ok &= g; chk.append(f'REPLAY {k}: bench {b[0]:+.5f} +- {b[1]:.5f} | the painter lab {f[0]:+.5f} +- {f[1]:.5f} | diff {dm:+.5f} / {dh:+.5f} {"OK" if g else "OFF"}')
    if a.set == 'pc2':
        for arm in E['held']:
            if arm not in O: continue
            lo, hi = E['held'][arm]; g = lo <= O[arm]['held'][0] <= hi; ok &= g; chk.append(f'{arm} held-out {O[arm]["held"][0]:+.4f} in the painter lab\'s [{lo:+.4f}, {hi:+.4f}] {"OK" if g else "OFF"}')
            lo, hi = E['memory'][arm]; g = lo <= O[arm]['memory'][0] <= hi; ok &= g; chk.append(f'{arm} memory own {O[arm]["memory"][0]:+.4f} in the painter lab\'s [{lo:+.4f}, {hi:+.4f}] {"OK" if g else "OFF"}')
    if a.set == 'pc2': L.insert(0, f'MISS ODDS FILED BEFORE THIS READING: {ODDS} {md5f(ODDS)} (a faithful bench can miss the painter lab\'s four-seed ranges; such a miss is NOT REPRODUCED, not a broken bench)')
    L += ['CHECKS AGAINST THE FILED EXPECTATIONS:'] + ['  ' + c for c in chk] + [f'{a.set.upper()}: ' + ('PASS' if ok else 'FAIL') if a.set == 'pc1' else f'PC2: ' + ('REPRODUCED' if ok else 'NOT REPRODUCED')]
    head = f'lab bench {a.set.upper()} ({"READ REPLAY of the painter lab\'s own L / XL / H / XH weights" if a.set == "pc1" else "the bench\'s own training, new seeds"}), PHerc0814 at .068 (L, XL) and .170 (H, XH), training halves only (own 1B, held-out 1A), crop draw {a.draw}. Painted crops: tuning ground, not a result; 95 %, places and seeds.'
    txt = '\n'.join([head] + L); print(txt); out = f'{LAB}/{a.set.upper()}_READ_d{a.draw}'; open(out + '.txt', 'w').write(txt + '\n')
    json.dump(dict(O, power=P, passed=ok, checks=chk, inputs={c: Jr[c]['out_md5'] for c in Jr}, bench=md5f(os.path.abspath(__file__)), code=G.code()), open(out + '.json', 'w'), indent=1, default=float)
    print(out + '.txt', md5f(out + '.txt'), out + '.json', md5f(out + '.json'))

def train(a):
    """gate4.train's own steps (world with the run's seed, pool with M.ts, helpers, a2.train, records), with the bench's seeds"""
    swap4, G, A, T = load(); M, C = G.M, G.C; import torch, cv2, numpy as np, stem3
    cg5, px, a2, run = A.frozen(); torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); assert a.steps in (19200, 1200) or (a.dry and a.steps <= 8), 'REFUSED: not a filed length'
    assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; out = f'{LAB}/runs_dry' if a.dry else RUNS; os.makedirs(out, exist_ok=True); sp = json.load(open(SPLIT)); last = None
    for q in a.x.split(','):
        arm, c, s = q.split(':'); s = int(s); assert arm in ('XL', 'L', 'XH', 'H') and c == OWN and s in BENCH_SEEDS, f'REFUSED: {q}'; nm = f'BENCH__{arm}__{c}__s{s}__n{a.steps}' + ('__DRY' if a.dry else ''); f = f'{out}/{nm}'
        if os.path.exists(f + '.json'): print('done already', nm); continue
        D, TU, W, src, ink = last[1] if last and last[0] == (c, s) else T.world(PACK, px, a2, c, SPLIT, INKR, sp, s); last = ((c, s), (D, TU, W, src, ink))
        p = G.pool(arm, a2, px, D, TU, W, M.ts(c, s), ink, src); p = C.Ahead(p, a.helpers, a.steps) if a.helpers else p; t = time.time(); m, loss = a2.train(p, 'S', M.ts(c, s), a.steps, a.device)
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
        json.dump(dict(arm=arm, cell=c, seed=s, steps=a.steps, dry=a.dry, bench=True, train_loss=loss, sec=time.time() - t, code=G.code(), weights=A.md5f(f + '.pt'), split=A.md5f(SPLIT), device=a.device, torch=torch.__version__,
                       precision=stem3.precision() | dict(params=stem3.dtypes(m)), helpers=a.helpers, bench_py=md5f(os.path.abspath(__file__)), time=time.strftime('%Y-%m-%d %H:%M:%S')), open(f + '.tmp', 'w')); os.replace(f + '.tmp', f + '.json'); print(f'TRAINED {nm}: {time.time() - t:.0f} s, loss {loss:.4f}', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['read', 'report', 'train']); p.add_argument('x', nargs='?'); p.add_argument('cell', nargs='?'); p.add_argument('--draw', type=int, default=7777); p.add_argument('--n', type=int, default=320)
    p.add_argument('--threads', type=int, default=4); p.add_argument('--steps', type=int); p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--arms'); a = p.parse_args()
    if a.cmd in ('read', 'report'): a.set = a.x; assert a.set in SETS and (a.set != 'pc2' or a.draw != 7777), 'REFUSED: pc2 is read on a new draw'
    if a.cmd in ('read', 'report') and a.arms:                                         # only pc2's optional pair C (XL) may be left out; A + A2 (XH) and B (L) are required
        keep = a.arms.split(','); assert a.set == 'pc2' and {'XH', 'L'} <= set(keep) <= set(SETS['pc2']), 'REFUSED: --arms'; SETS['pc2'] = {k: v for k, v in SETS['pc2'].items() if k in keep}
    {'read': read, 'report': report, 'train': train}[a.cmd](a)
