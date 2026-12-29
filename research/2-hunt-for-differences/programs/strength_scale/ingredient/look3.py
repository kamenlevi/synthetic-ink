"""lab ingredient LOOK 3 scorer (PF0_LOOK3.md; the judge the test rules: the in-place battery. No edit splices in other papyrus (ops3.py).
Cells: 0 = 1B's RP readers (RP_SEAL 45164a08) on 1A's half H1A (404 letters); 1 = RP 1A's readers (RP1A_SEAL 7be78976) on 1B's half H1B (521).
MODES
  --prep   once, no reader, label-free, both cells. Per letter: b exactly as bright_proof.py (1e96f5f5): mean on K of the own patch minus the
           same of its donor patch, all layers averaged, in the window's spread; the TWINS: up to 2 spots in the letter's own window where its
           mask Km lies wholly on blank papyrus (px.allow_of: 8 px or more from any ink label), corner 32 px or more (Chebyshev) from the
           letter's and from a twin already taken: the filed target first, then seeded draws (rng [9921, cell, row], up to 400).
           -> OUT/L3_LETTERS.json. Deciding letters: b <= 0 with a twin; all letters with a twin beside.
  --calib  bare twins only, before any letter is scored: readers s131, s132 / s121, s122; the first twin of each BRIGHT letter (b > 0, with a
           twin): 't1' and each deciding edit at the ladder 1, .5, .25 on it -> OUT/L3C__<reader>.npz
  main     needs OUT/STRENGTHS.json (read_look3.py --calib). All letters with a twin: own, t1, t2; each deciding edit at its fixed strength on
           the letter (L_) and on each twin (T1_, T2_); report-only z_up2 / z_dn2 (full) on the letter and twin 1 -> OUT/L3__<reader>.npz
  Versions are named <side>_<edit>@<strength>; qmatch is scored only where the bare ring has 64 pixels or more.
GUARD ((105)): every mode refuses unless the test rules (the judge the test rules, which names these letters) has md5 78ef4cc2.
EMPTY PIXELS (the checker 22:59): --prep counts 0-valued voxels inside Km; a letter or a twin with 1 % or more is left out (the same rule for both).
POWER LEFT (the checker 22:59): --prep measures, on the letters' first twins, what each edit leaves of each band's power where w = 1 (fine = x - G1.2 x,
  middle = G1.2 x - G4.7 x, coarse = G4.7 x minus its layer mean), at each ladder step: pooled over twins -> L3_LETTERS.json 'power_left'.
CHECKS: C0 REPLAY: own, and t1 where it is the filed target, equal this reader's saved look-1 / look-2 scores (max |d| < 1e-5), else STOP,
  nothing saved; the edit path equals YC.score_W itself on the first two letters of every window (|d| < 1e-6), else STOP.
SCORE: mode W exactly as YC.score_W (its map_W code, the pre-sigmoid map kept); beside it the mean smoothed LOGIT over K (report-only).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor'); sys.path.insert(0, HERE)
import numpy as np, cv2, torch
import ingredient as I, ingredient_1a as IA, ops as O, ops3 as E
YC = I.YC
FILED = {'ingredient.py': '53966049ac63bb96fe60f75d3f01705f', 'ingredient_1a.py': 'cf2bf0PLACE_G3d72e607b1c5f820f026007', 'ops.py': '4d6faea94cb4c2b44ea461edc7695d5d'}
SEAL1A_MD5, N_CELL, EDITS, LADDER, NTW = '7be789765eaa50cbd43da83043eee2ae', (404, 521), ('fine_xy', 'mid_xy', 'z_blur', 'qmatch'), (1., .5, .25), 2
CAL_READERS = {0: ('s131', 's132'), 1: ('s121', 's122')}
FILED, FILED_MD5, ZMAX = 'LABS/checks/work/deliver_v8/preregs/the test rules', '78ef4cPLACE_B0bb92b68f7634d323e161d1', .01
def zfrac(V, at, Km): return float((np.asarray(V[:, at[0]:at[0] + 160, at[1]:at[1] + 160])[:, Km] == 0).mean())
def bands(x): g1, g4 = O.blur(x, 1.2), O.blur(x, 4.7); return x - g1, g1 - g4, g4 - g4.mean((1, 2), keepdims=True)
def power_acc(acc, x, Km, ring):
    """adds, for one bare twin tile x, each band's power where w = 1, before and after each edit at each ladder step"""
    w = E.feather(Km); core = w >= 1; b0 = bands(x)
    for e in EDITS:
        if e == 'qmatch' and ring.sum() < E.RINGMIN: continue
        bd = bands(w * (E.T(e, x, Km, ring) - x))
        for s in LADDER:
            for i, nb in enumerate(('fine', 'mid', 'coarse')): k = (e, s, nb); a = acc.setdefault(k, [0., 0.]); a[0] += float((b0[i][:, core] ** 2).sum()); a[1] += float(((b0[i] + s * bd[i])[:, core] ** 2).sum())
def setup(a):
    I.md5(FILED) == FILED_MD5 or I.stop('the test rules naming these letters (111, the test rules 78ef4cc2) is missing or differs: refused ((105))')
    for f, h in FILED.items(): I.md5(f'{HERE}/{f}') == h or I.stop(f'{f} is not the filed one')
    for k, f in (('seal', I.SEAL), ('dev', I.DEV), ('pairs', I.PAIRS), ('near', I.NEAR), ('fixin', f'{HERE}/vendor/fixin.py'), ('yard_cause', f'{HERE}/vendor/yard_cause.py')): I.md5(f) == I.FILED[k] or I.stop(f'{k} is not the filed one')
    sp = json.load(open(I.SPLIT)); I.md5(I.SPLIT) == json.load(open(I.SEAL))['split'] or I.stop('other split')
    cg, px, a2, run = I.A.frozen(); P = I.cg5.Pack(I.PACK, 1, 'train'); Dsh = type('D', (), dict(V=staticmethod(lambda n: P.sv[P.names.index(n)]), P=staticmethod(lambda n: P.pap[P.names.index(n)])))
    return sp, px, a2, P, Dsh
def cell_items(P, sp, cell):
    tr = set(sp['cells']['1B' if cell == 0 else '1A']['train']); H = I.load_items(P, tr, 1)[0] if cell == 0 else IA.load_h1b(P, tr)
    len(H) == N_CELL[cell] or I.stop(f'{len(H)} letters in cell {cell}, not {N_CELL[cell]}')
    for it in H: P.names[it.w] in tr and I.stop('a scored window is in this reader\'s training half')
    return H
def bvalue(V, it, sc):
    m = lambda a: np.array(V[:, a[0]:a[0] + 160, a[1]:a[1] + 160], np.float32).mean(0) / sc; own, don = m(it.at), m(it.don); return float(own[it.K].mean() - don[it.K].mean())
def twins(bl, it, cell, V, rej):
    Km = O.Ctx(it.K).Km; Y, X = bl.shape[0] - 160, bl.shape[1] - 160; out = []
    def ok(y, x):
        good = (0 <= y <= Y and 0 <= x <= X and bool(bl[y:y + 160, x:x + 160][Km].all()) and max(abs(y - it.at[0]), abs(x - it.at[1])) >= 32
                and all(max(abs(y - p), abs(x - q)) >= 32 for p, q, _ in out))
        if good and zfrac(V, (y, x), Km) >= ZMAX: rej[0] += 1; return False
        return good
    if it.same and ok(int(it.tgt[0]), int(it.tgt[1])): out.append((int(it.tgt[0]), int(it.tgt[1]), 'filed'))
    g = np.random.default_rng([9921, cell, int(it.i)])
    for _ in range(400):
        if len(out) == NTW: break
        y, x = int(g.integers(0, Y + 1)), int(g.integers(0, X + 1))
        if ok(y, x): out.append((y, x, 'seeded'))
    return out
def prep(a):
    sp, px, a2, P, Dsh = setup(a); R = {}; PW = {}
    for cell in (0, 1):
        H = cell_items(P, sp, cell); L = []; rej = [0]
        for w in sorted({it.w for it in H}):
            V = np.asarray(P.sv[w]); V.shape[1:] == (1024, 1024) or I.stop('window not 1024 px'); sc = px.norm_stats(Dsh, [P.names[w]], {})[0][1]; bl = px.allow_of(P.t[w], P.pap[w])
            for it in H:
                if it.w != w: continue
                Km = O.Ctx(it.K).Km; zl = zfrac(V, it.at, Km); tw = twins(bl, it, cell, V, rej) if zl < ZMAX else []
                L.append(dict(row=int(it.i), comp=str(it.comp), win=P.names[w], b=bvalue(V, it, sc), zero=zl, zero_out=bool(zl >= ZMAX), twins=tw, tzero=[zfrac(V, (y, x), Km) for y, x, _ in tw]))
                if tw: power_acc(PW, I.tile(V, tuple(tw[0][:2])), Km, E.ring_of(O.Ctx(it.K).sd, bl[tw[0][0]:tw[0][0] + 160, tw[0][1]:tw[0][1] + 160]))
        R[str(cell)] = sorted(L, key=lambda d: d['row']); n = len(L); tw = [len(d['twins']) for d in L]; dec = sum(d['b'] <= 0 and len(d['twins']) > 0 for d in L)
        zt = [z for d in L for z in d['tzero']]
        print(f'{I.now()} prep cell {cell}: {n} letters; EMPTY PIXELS inside Km: letters mean {np.mean([d["zero"] for d in L]):.4f}, {sum(d["zero_out"] for d in L)} letters with 1 % or more LEFT OUT; '
              f'twins taken mean {np.mean(zt) if zt else 0:.4f}, twin candidates refused for 1 % or more: {rej[0]}', flush=True)
        print(f'{I.now()} prep cell {cell}: twins 0 / 1 / 2: {tw.count(0)} / {tw.count(1)} / {tw.count(2)}; filed target taken {sum(d["twins"][0][2] == "filed" for d in L if d["twins"])}; '
              f'deciding (b <= 0, a twin) {dec}; bright with a twin {sum(d["b"] > 0 and len(d["twins"]) > 0 for d in L)}', flush=True)
    f = f'{a.out}/L3_LETTERS.json'; os.makedirs(a.out, exist_ok=True)
    PL = {f'{e}@{s}': {nb: round(PW[(e, s, nb)][1] / PW[(e, s, nb)][0], 4) for nb in ('fine', 'mid', 'coarse')} for e in EDITS for s in LADDER if (e, s, 'fine') in PW}
    for k, v in PL.items(): print(f'  POWER LEFT where w = 1 (bare first twins, pooled): {k}: fine {v["fine"]:.2f}, middle {v["mid"]:.2f}, coarse {v["coarse"]:.2f}', flush=True)
    json.dump(dict(cells=R, power_left=PL, zero_max=ZMAX, filed=FILED_MD5, code={g: I.md5(f'{HERE}/{g}') for g in ('look3.py', 'ops3.py', 'ops.py', 'ingredient.py', 'ingredient_1a.py')}, tag=I.TAGLINE, at=I.now()), open(f + '.tmp', 'w'), indent=0); os.replace(f + '.tmp', f)
    print(f'{I.now()} saved {f} md5 {I.md5(f)}', flush=True)
def parse(v):
    side, r = v.split('_', 1); e, s = r.split('@'); return side, e, float(s)
def build(V, it, tw, bl, vers):
    own, don = I.tile(V, it.at), I.tile(V, it.don); c = O.Ctx(it.K, own, don, key=(it.j,)); Km, w = c.Km, E.feather(c.Km); pos = {'L': it.at, 'T1': tw[0][:2], 'T2': tw[1][:2] if len(tw) > 1 else None}
    tiles, rings, out = {}, {}, []
    for side, at in pos.items():
        if at is not None: tiles[side] = own if side == 'L' else I.tile(V, at); rings[side] = E.ring_of(c.sd, bl[at[0]:at[0] + 160, at[1]:at[1] + 160])
    for v in vers:
        if v in ('own', 't1', 't2'):
            at = {'own': pos['L'], 't1': pos['T1'], 't2': pos['T2']}[v]
            if at is not None: out.append((v, tuple(at), None))
            continue
        side, e, s = parse(v)
        if pos[side] is None or (e == 'qmatch' and rings[side].sum() < E.RINGMIN): continue
        k = int(e[-1]) if e[:4] in ('z_up', 'z_dn') else 2; name = e[:4] if e[:4] in ('z_up', 'z_dn') else e
        out.append((v, tuple(pos[side]), I.ed(c, tuple(pos[side]), E.edit(name, tiles[side], Km, w, s, rings[side], k))))
    return out
def scoreL(px, m, V, st, S, G, sb, K, at, e):
    """"""
    y0, y1, x0, x1, s = YC.box(at); g = G[..., y0:y1, x0:x1].clone(); H = V.shape[1]
    if e is not None:
        wy, wx, val = e; ya, yb, xa, xb = max(0, wy.min() - 4), min(H, wy.max() + 5), max(0, wx.min() - 4), min(H, wx.max() + 5); sl = np.array(V[:, ya:yb, xa:xb]); sl[:, wy - ya, wx - xa] = val
        o = YC.FI.stem_map(m, YC.FI.prep(sl, st), S); ia, ib = (0 if ya == 0 else 2), (yb - ya if yb == H else yb - ya - 2); ja, jb = (0 if xa == 0 else 2), (xb - xa if xb == H else xb - xa - 2)
        ra, rb, ca, cb = max(ya + ia, y0), min(ya + ib, y1), max(xa + ja, x0), min(xa + jb, x1); g[..., ra - y0:rb - y0, ca - x0:cb - x0] = o[..., ra - ya:rb - ya, ca - xa:cb - xa]
    with torch.no_grad(): z = m.body(g)
    p = torch.sigmoid(z)[0].float().numpy(); zl = z[0].float().numpy()
    return float(px.rank_in(sb, px.smooth(p)[s][K]).mean()), float(px.smooth(zl)[s][K].mean())
def score(a):
    t0 = time.time(); torch.set_num_threads(a.threads); cv2.setNumThreads(1); sp, px, a2, P, Dsh = setup(a); I.T3.stem3.add(px, a2); I.T3.stem3.full_precision()
    H = cell_items(P, sp, a.cell); LJ = f'{a.out}/L3_LETTERS.json'; LET = {d['row']: d for d in json.load(open(LJ))['cells'][str(a.cell)]}
    H = [it for it in H if LET[int(it.i)]['twins']]
    if a.calib:
        a.reader in CAL_READERS[a.cell] or I.stop('not a calibration reader'); H = [it for it in H if LET[int(it.i)]['b'] > 0]; s2 = None
        vers = ['t1'] + [f'T1_{e}@{s}' for e in EDITS for s in LADDER]; tag = 'L3C'
    else:
        s2 = f'{a.out}/STRENGTHS.json'; SG = json.load(open(s2))['strength']
        vers = ['own', 't1', 't2'] + [f'{sd}_{e}@{SG[e]}' for e in EDITS for sd in ('L', 'T1', 'T2')] + [f'{sd}_{z}@1.0' for sd in ('L', 'T1') for z in ('z_up2', 'z_dn2')]; tag = 'L3'
    if a.cell == 0: Z = json.load(open(I.SEAL)); nm, wts, kk, saved, cache = f'T3__RP__1B__{a.reader}', I.WTS, 'h1a', f'{HERE}/run_p1/P1__T3__RP__1B__{a.reader}.npz', f'{HERE}/run_p1/cache'
    else:
        I.md5(IA.SEAL1A) == SEAL1A_MD5 or I.stop('RP1A_SEAL.json is not the sealed one'); Z = json.load(open(IA.SEAL1A)); Z['split'] == I.md5(I.SPLIT) or I.stop('RP 1A sealed on another split')
        nm, wts, kk, saved, cache = f'T3__RP__1A__{a.reader}', IA.W1A, 'h1b', f'{HERE}/run_1a/P1A__T3__RP__1A__{a.reader}.npz', f'{HERE}/run_1a/cache'
    DV = json.load(open(I.DEV)); (nm in Z['weights'] and nm.split('__')[1] == 'RP' and nm not in DV['weights']) or I.stop(f'{nm}: not a sealed real-ink reader')
    h = Z['weights'][nm]; I.md5(f'{wts}/{nm}.pt') == h or I.stop(f'{nm} is not the sealed weight')
    fp = f'{a.out}/{tag}__{nm}' + (f'__dry{a.limit}' if a.limit else '') + '.npz'
    if os.path.exists(fp): print('done already', fp, flush=True); return
    print(f'{I.now()} look 3 {"CALIBRATION (bare twins of bright letters only)" if a.calib else "main"} cell {a.cell} {nm}: {len(H)} letters x {len(vers)} versions | {I.TAGLINE}', flush=True)
    m = px.build_net(a2.NETS[I.T3.NET]); m.load_state_dict(torch.load(f'{wts}/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
    R0 = np.load(saved); X0, v0 = R0[f'X_{kk}'], [str(v) for v in R0[f'ver_{kk}']]; pos0 = {int(r): q for q, r in enumerate(R0[f'row_{kk}'])}
    if a.limit: H = H[:a.limit]
    X, XL = np.full((len(vers), len(H)), np.nan), np.full((len(vers), len(H)), np.nan); nv, nchk, maxchk, nrep = 0, 0, 0., 0
    for w in sorted({it.w for it in H}):
        YC.yield_pc2(); st = px.norm_stats(Dsh, [P.names[w]], {})[0]; bl = px.allow_of(P.t[w], P.pap[w]); V, S, G, sb = I.prepare(px, m, P, w, nm, cache, bl, st); kc = 0
        for q, it in enumerate(H):
            if it.w != w: continue
            tw = LET[int(it.i)]['twins']; vl = build(V, it, tw, bl, vers)
            for v, at, e in vl: X[vers.index(v), q], XL[vers.index(v), q] = scoreL(px, m, V, st, S, G, sb, it.K, at, e); nv += 1
            for v, sv in (('own', 'own'), ('t1', 'target')):
                if v in vers and (v == 'own' or tw[0][2] == 'filed'):
                    d = abs(X[vers.index(v), q] - X0[v0.index(sv), pos0[int(it.i)]]); nrep += 1; d < 1e-5 or I.stop(f'C0 REPLAY: {v} of row {it.i} differs from the saved {sv} by {d:.2e}: nothing saved')
            if kc < 2:
                v, at, e = next(t for t in vl if t[2] is not None); d = abs(YC.score_W(px, m, V, st, S, G, sb, it.K, at, e) - X[vers.index(v), q]); maxchk = max(maxchk, d)
                d < 1e-6 or I.stop(f'edit path differs from YC.score_W by {d:.2e} ({v}, row {it.i}): nothing saved'); kc += 1; nchk += 1
        print(f'{I.now()} {nm} {tag} window {P.names[w]}: {nv} versions so far, {time.time() - t0:.0f} s', flush=True); del G
    code = {g: I.md5(f'{HERE}/{g}') for g in ('look3.py', 'ops3.py', 'ingredient.py', 'ingredient_1a.py', 'ops.py', 'vendor/fixin.py', 'vendor/yard_cause.py')}
    meta = dict(run=nm, cell=a.cell, mode='calib' if a.calib else 'main', weights=h, seal=I.md5(I.SEAL if a.cell == 0 else IA.SEAL1A), code=code, letters=I.md5(LJ), strengths=(None if s2 is None else I.md5(s2)),
                versions=vers, replay=f'C0 passed: {nrep} scores equal the saved ones (max |d| < 1e-5)', replays=nrep, edit_path_checks=nchk, edit_path_max_d=maxchk, dry=bool(a.limit), threads=a.threads, tag=I.TAGLINE, seconds=round(time.time() - t0))
    np.savez(fp[:-4] + '.tmp.npz', X=X, XL=XL, ver=np.array(vers), row=np.array([int(it.i) for it in H]), comp=np.array([it.comp for it in H]), b=np.array([LET[int(it.i)]['b'] for it in H]),
             ntw=np.array([len(LET[int(it.i)]['twins']) for it in H]), win=np.array([P.names[it.w] for it in H]), meta=json.dumps(meta)); os.replace(fp[:-4] + '.tmp.npz', fp)
    print(f'{I.now()} {nm} saved {fp} md5 {I.md5(fp)}: {len(H)} letters x {len(vers)} versions, {time.time() - t0:.0f} s | C0 replay {nrep} passed; edit path = YC.score_W on {nchk} letters (max |d| {maxchk:.1e})', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--prep', action='store_true'); p.add_argument('--calib', action='store_true'); p.add_argument('--cell', type=int, choices=(0, 1))
    p.add_argument('--reader'); p.add_argument('--threads', type=int, default=4); p.add_argument('--limit', type=int, default=0); a = p.parse_args()
    prep(a) if a.prep else score(a)
