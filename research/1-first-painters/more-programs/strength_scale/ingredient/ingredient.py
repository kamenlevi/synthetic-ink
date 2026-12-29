"""lab ingredient scorer (PF0_INGREDIENT.md with amendments 1-3; the test rulescdc3424). 'What frozen real-ink readers rely on in faint 0814 letters'.
Every number carries the tag: A's test letters (A scored them; A's faint hint came from them).
Frozen real-ink readers (1B RP s131-s134, RP_SEAL 45164a08) read versions of real letters that differ from the letter only inside
Km = K + 8 px: one part removed (necessary) or put into the fill (sufficient), with twins. Versions: ops.py (bands = Fourier projections,
amendment 2). Reading mode W = lab bench's vendor yard_cause.py / fixin.py (md5-checked copies): ONE shared normalization (the
untouched window's own statistics); the window's stem output once per reader and window (cached as float32), a version recomputes it
around its edit (+- 4 px), then the body on glass33.box's crop; score = mean over K of the rank of the smoothed map among the window's
blank pixels. Mode C (each crop normalized by itself, the painter lab's) beside, on the replay window only.
PASS 1  C0 replay: s131, mode C, the letters of the first H1A window in rng(8302)'s order: own target ownfill tgtfill tgtink against
          step2r PROOF__T3__RP__1B__s131 (c4119af9): median |d| <= .002 and max <= .01, else STOP (written to OUT/C0.json first;
          the other process waits for it). Mode C of the same letters' bands beside, every reader.
        H1A (404; target lines on the same-window 392): own ownfill rm_fine rm_mid rm_coarse | target tgtfill bt_* | gt_* | ownnear
        0139 (findings, the test rules; inputs/PAIRS_0139.npz): own ownfill rm_bright target tgtfill bt_bright rm_* bt_* (D1-D3)
        plants (C4, 60): plant plantfill pspot prm_{fine,mid,coarse,bright} pbt_{...}  (pspot = the bare spot itself)
PASS 2  a third of the H1A letters within each place (rng 9801): rm_ + bt_ of R1-R8; eq_ of R1-R8 and D1-D3; gr_ of D1-D3, bright,
        shuffle; gt_bright gt_shuffle; own again (must equal pass 1: a determinism check)
RULES (asserted): readers = RP_SEAL's 1B RP weights (md5 each), none in DEVLIST (996ed568); PAIRS_P2 (43088090) rows of set H1A, fold 1
  only (SEL rows are never read); NEAR_P2 (a5707d19) only through H1A rows; every letter's crop equals the list's; every scored window
  is outside 1B's training list (SPLIT3); the C5 toy test passed on these ops / ingstats; yields while bench2.py runs.

  one process, 4 threads (peak footprint 2.7 GB, measured in the dry run: two processes would pass the lab's 4 GB)
  --dry N: label-free check on synthetic disks in a 1B TRAINING window (no letter, no PAIRS row): one reader, N disks; prints the W path
           against fixin.forward on the edited crop, the timing and the peak; saves nothing"""
import argparse, json, os, sys, time, hashlib, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor'); sys.path.insert(0, HERE)
import numpy as np, cv2, torch
import yard_cause as YC, ops as O
FI, T3, A, cg5, AS, W = YC.FI, YC.T3, YC.A, YC.cg5, YC.AS, YC.W
D_ = 'LABS/first_painters/data'; TE = f'{D_}/teach'
PACK, PAIRS, NEAR, SPLIT = f'{D_}/cgen5/pack', f'{TE}/away/PAIRS_P2.npz', f'{TE}/away/NEAR_P2.npz', f'{D_}/a3speed/kit_real_v3/SPLIT3.json'
WTS, SEAL, DEV, STEP2R, C139 = f'{TE}/rp_set', f'{TE}/RP_SEAL.json', f'{TE}/away/DEVLIST.json', f'{TE}/away/step2r', f'{HERE}/inputs/PAIRS_0139.npz'
FILED = dict(seal='45164a0887a10515c2ed91a689d6707f', dev='996ed568ca8b5f0dd0bbf4bf7a1e4365', pairs='430880904b5ddf7fbf5dec4229f95ae8', near='a5707d19e517058b858c67817989131a',
             c139='97d20f0b38261007400346122af92f3d', step2r_s131='c4119af9c171981e5e7aaa80c9ed26de', fixin='72b3efeb156c2e4d2625e540e5568f55', yard_cause='7cf7de0986bf7f873d6863bbbad3904e')
TAGLINE = "A's test letters (A scored them; A's faint hint came from them)"
BANDS, RS = O.BANDS, ('bright', 'contrast', 'core', 'edge', 'halo', 'top7', 'fibre', 'shuffle')
V_H1A1 = ['own', 'ownfill'] + [f'rm_{p}' for p in BANDS] + ['target', 'tgtfill'] + [f'bt_{p}' for p in BANDS] + [f'gt_{p}' for p in BANDS] + ['ownnear']
V_H1A2 = ['own'] + [f'rm_{p}' for p in RS] + [f'bt_{p}' for p in RS] + [f'eq_{p}' for p in BANDS + RS] + [f'gr_{p}' for p in BANDS + ('bright', 'shuffle')] + ['gt_bright', 'gt_shuffle']
V_139 = ['own', 'ownfill', 'rm_bright', 'target', 'tgtfill', 'bt_bright'] + [f'rm_{p}' for p in BANDS] + [f'bt_{p}' for p in BANDS]
V_PL = ['plant', 'plantfill', 'pspot'] + [f'prm_{p}' for p in BANDS + ('bright',)] + [f'pbt_{p}' for p in BANDS + ('bright',)]
V_C = ['own', 'target', 'ownfill', 'tgtfill', 'tgtink'] + [f'rm_{p}' for p in BANDS] + [f'bt_{p}' for p in BANDS]
TOL = (.002, .01)
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x): sys.exit('REFUSED / STOP: ' + x)
def now(): return time.strftime('%H:%M:%S')
def tile(V, at): return np.asarray(V[:, at[0]:at[0] + 160, at[1]:at[1] + 160], np.float32)
def ed(c, at, v):
    """edit of a version tile v (float) at the tile corner 'at': the Km pixels, rounded and clipped as the data (uint8)"""
    if v is None: return None
    ii, jj = np.nonzero(c.Km); return at[0] + ii, at[1] + jj, O.q8(v)[:, ii, jj]
class L_:  # one item
    def __init__(s, **k): s.__dict__.update(k)
def load_items(P, tr, pass_):
    Q = np.load(PAIRS); NQ = np.load(NEAR); near = {int(b): (int(r[7]), int(r[8])) for s, b, r in zip(NQ['set'], NQ['base'], NQ['rows']) if str(s) == 'H1A'}; H = []
    for i in range(len(Q['set'])):
        if str(Q['set'][i]) != 'H1A': continue
        f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, Q['rows'][i]); f == 1 or stop('an H1A row not of fold 1')
        d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or stop('letter differs from the list')
        P.names[w] == str(Q['win'][i]) or stop('window differs from the list'); P.names[w] in tr and stop('a scored window is in 1B training')
        H.append(L_(kind='h1a', i=i, j=j, b=b, w=w, at=(y, x), don=(dy, dx), tw=tw, tgt=(ty, tx), K=K, comp=str(Q['comp'][i]), near=near.get(i), same=tw == w))
    len(H) == 404 or stop(f'{len(H)} H1A letters, not 404')
    if pass_ == 2:
        g = np.random.default_rng(9801); keep = []
        for cp in sorted({h.comp for h in H}):
            k = sorted((h for h in H if h.comp == cp), key=lambda h: h.i); keep += [k[q] for q in g.permutation(len(k))[:max(1, round(len(k) / 3))].tolist()]
        return sorted(keep, key=lambda h: h.i), [], []
    Z = np.load(C139); C, PL = [], []
    for q, r in enumerate(Z['rows']):
        f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, r); tw == w or stop('0139 target not in the own window')
        d = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own'); K = d['K'].astype(bool); (int(d['y0']), int(d['x0']), int(K.sum())) == (y, x, n) or stop('0139 letter differs')
        P.names[w] == str(Z['win'][q]) or stop('0139 window differs'); P.names[w] in tr and stop('a 0139 window is in 1B training'); P.w[w]['sample'] == 'PHerc0139' or stop('not 0139')
        C.append(L_(kind='c139', i=q, j=j, b=b, w=w, at=(y, x), don=(dy, dx), tw=tw, tgt=(ty, tx), K=K, comp=str(Z['comp'][q]), near=None, same=True))
    byj = {c.j: c for c in C}
    for q, r in enumerate(Z['plants']):
        j, v, dy, dx, sy, sx = map(int, r); c = byj[j]; P.names[v] == str(Z['plant_win'][q]) or stop('plant window differs'); P.names[v] in tr and stop('a plant window is in 1B training')
        PL.append(L_(kind='plant', i=q, j=j, b=c.b, w=v, at=(sy, sx), don=(dy, dx), src=c, K=c.K, comp=str(P.w[v]['comp']) if 'comp' in P.w[v] else str(v), same=True))
    return H, C, PL
def versions(P, V, it, pass_):
    """[(name, tile corner, edit)] for one item in its window V (uint8, 17 x H x W)"""
    at = it.at; own = tile(V, at); don = tile(V, it.don); out = []; own.shape == don.shape == (17, 160, 160) or stop('ops get 17-layer tiles only (ops.blur is wrong for 1 layer)')
    if it.kind == 'plant':
        s = it.src; Vs = np.asarray(P.sv[s.w]); O1, D1 = tile(Vs, s.at), tile(Vs, s.don); c = O.Ctx(it.K, O1, D1, key=(s.j,)); pl = O.plant(own, O1, D1, c); PF = np.where(c.Km, don, pl); SF = np.where(c.Km, don, own)
        out += [('plant', at, ed(c, at, pl)), ('plantfill', at, ed(c, at, PF)), ('pspot', at, None)]
        out += [(f'prm_{p}', at, ed(c, at, O.op(p, pl, PF, c, 'rm'))) for p in BANDS + ('bright',)] + [(f'pbt_{p}', at, ed(c, at, O.op(p, own, SF, c, 'rm'))) for p in BANDS + ('bright',)]
        return out, c
    c = O.Ctx(it.K, own, don, key=(it.j,)); OF = np.where(c.Km, don, own); tg = tile(V, it.tgt) if it.same else None; TF = np.where(c.Km, don, tg) if it.same else None
    if it.kind == 'c139':
        out += [('own', at, None), ('ownfill', at, ed(c, at, OF)), ('rm_bright', at, ed(c, at, O.op('bright', own, OF, c, 'rm'))),
                ('target', it.tgt, None), ('tgtfill', it.tgt, ed(c, it.tgt, TF)), ('bt_bright', it.tgt, ed(c, it.tgt, O.op('bright', tg, TF, c, 'rm')))]
        out += [(f'rm_{p}', at, ed(c, at, O.op(p, own, OF, c, 'rm'))) for p in BANDS] + [(f'bt_{p}', it.tgt, ed(c, it.tgt, O.op(p, tg, TF, c, 'rm'))) for p in BANDS]
        return out, c
    if pass_ == 1:
        out += [('own', at, None), ('ownfill', at, ed(c, at, OF))] + [(f'rm_{p}', at, ed(c, at, O.op(p, own, OF, c, 'rm'))) for p in BANDS]
        if it.same:
            out += [('target', it.tgt, None), ('tgtfill', it.tgt, ed(c, it.tgt, TF))] + [(f'bt_{p}', it.tgt, ed(c, it.tgt, O.op(p, tg, TF, c, 'rm'))) for p in BANDS]
            out += [(f'gt_{p}', at, ed(c, at, O.op(p, OF, tg, c, 'gr'))) for p in BANDS]
        if it.near: out.append(('ownnear', at, ed(c, at, np.where(c.Km, tile(V, it.near), own))))
        return out, c
    out.append(('own', at, None))
    for p in RS:
        v = O.op(p, own, don if p == 'contrast' else OF, c, 'rm'); out.append((f'rm_{p}', at, ed(c, at, v))); out.append((f'eq_{p}', at, ed(c, at, O.eq(v, own, c, O.TAG[p]))))   # contrast: the donor's texture on its own tile, not on OF (no step at Km's edge; amendment 4)
        if it.same: out.append((f'bt_{p}', it.tgt, ed(c, it.tgt, O.op(p, tg, don if p == 'contrast' else TF, c, 'rm'))))
    for p in BANDS: v = O.op(p, own, OF, c, 'rm'); out.append((f'eq_{p}', at, ed(c, at, O.eq(v, own, c, O.TAG[p]))))
    for p in BANDS + ('bright', 'shuffle'): out.append((f'gr_{p}', at, ed(c, at, O.op(p, OF, own, c, 'gr'))))
    if it.same: out += [(f'gt_{p}', at, ed(c, at, O.op(p, OF, tg, c, 'gr'))) for p in ('bright', 'shuffle')]
    return out, c
def prepare(px, m, P, w, nm, cache, blank, st):
    """S (shared statistics), G (stem output of the untouched window) and sb (sorted smoothed blank reference), cached per reader and window"""
    cf = f'{cache}/W__{nm}__{P.names[w]}'; V = np.asarray(P.sv[w]); X5 = FI.prep(V, st)
    if os.path.exists(cf + '.npz') and os.path.exists(cf + '.G.npy'):
        z = np.load(cf + '.npz'); S = [(torch.from_numpy(z['mu'][k]), torch.from_numpy(z['var'][k])) for k in (0, 1)]; G = torch.from_numpy(np.load(cf + '.G.npy')); sb = z['sb']
    else:
        S = FI.stats(m, X5); G = FI.stem_map(m, X5, S); sb = np.sort(px.smooth(FI.body_tiled(m, G))[blank])
        np.save(cf + '.G.tmp.npy', G.numpy()); os.replace(cf + '.G.tmp.npy', cf + '.G.npy'); np.savez(cf + '.tmp.npz', mu=np.stack([s[0].numpy() for s in S]), var=np.stack([s[1].numpy() for s in S]), sb=sb); os.replace(cf + '.tmp.npz', cf + '.npz')
    return V, S, G, sb
def main(a):
    t00 = time.time(); torch.set_num_threads(a.threads); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision()
    for k, f in (('seal', SEAL), ('dev', DEV), ('pairs', PAIRS), ('near', NEAR), ('fixin', f'{HERE}/vendor/fixin.py'), ('yard_cause', f'{HERE}/vendor/yard_cause.py')): md5(f) == FILED[k] or stop(f'{k} is not the filed one')
    if not a.dry:
        md5(C139) == FILED['c139'] or stop('PAIRS_0139 is not the filed one')
        tj = json.load(open(a.toy)); (tj['all_pass'] and tj['code']['ops.py'] == md5(f'{HERE}/ops.py') and tj['code']['ingstats.py'] == md5(f'{HERE}/ingstats.py')) or stop('C5: the toy test did not pass on these ops / ingstats')
    Z = json.load(open(SEAL)); DV = json.load(open(DEV)); sp = json.load(open(SPLIT)); md5(SPLIT) == Z['split'] or stop('other split'); tr = set(sp['cells']['1B']['train'])
    names = {n: h for n, h in Z['weights'].items() if n.split('__')[2] == '1B' and n.split('__')[3] in a.readers.split(',')}; len(names) == len(a.readers.split(',')) or stop('a reader is not sealed')
    for n in names: (n.split('__')[1] == 'RP' and n not in DV['weights']) or stop(f'{n}: not a real-ink reader, or a declared paint reader')
    P = cg5.Pack(PACK, 1, 'train'); Dsh = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    if a.dry: return dry(a, px, a2, P, Dsh, names, tr)
    H, C, PL = load_items(P, tr, a.pass_); items = H + C + PL; VER = dict(h1a=V_H1A1 if a.pass_ == 1 else V_H1A2, c139=V_139, plant=V_PL)
    wins = sorted({it.w for it in items}); h1aw = sorted({h.w for h in H}); rep = next(int(x) for x in np.random.default_rng(8302).permutation(h1aw) if sum(h.w == x and h.same for h in H) >= 10) if a.pass_ == 1 else None   # C0 window (amendment 4): the first in rng 8302 order with >= 10 same-window letters
    if rep is not None: wins = [rep] + [w for w in wins if w != rep]
    print(f'{now()} pass {a.pass_} | readers {sorted(names)} | H1A {len(H)} (same-window {sum(h.same for h in H)}, near {sum(h.near is not None for h in H)}) | 0139 {len(C)} | plants {len(PL)} | windows {len(wins)} | {TAGLINE}', flush=True)
    for w in wins: P.names[w] in tr and stop('a scored window is in 1B training')
    os.makedirs(f'{a.out}/cache', exist_ok=True); st = {}; blank = {}
    code = {f: md5(f'{HERE}/{f}') for f in ('ingredient.py', 'ops.py', 'ingstats.py', 'pairs0139.py', 'vendor/fixin.py', 'vendor/yard_cause.py')}
    for nm, h in sorted(names.items()):
        fp = f'{a.out}/P{a.pass_}__{nm}.npz'
        if os.path.exists(fp): print('done already', nm, flush=True); continue
        if a.pass_ == 1 and not nm.endswith('s131'):
            while not os.path.exists(f'{a.out}/C0.json'): time.sleep(30)
            json.load(open(f'{a.out}/C0.json'))['pass'] or stop('C0 failed: nothing is scored')
        md5(f'{WTS}/{nm}.pt') == h or stop(f'{nm} is not the sealed weight'); t = time.time(); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{WTS}/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
        X = {k: np.full((len(VER[k]), sum(it.kind == k for it in items)), np.nan) for k in VER}; idx = {k: {id(it): q for q, it in enumerate(i for i in items if i.kind == k)} for k in VER}
        XC = np.full((len(V_C), len(H)), np.nan); nv = 0; chk = []
        for w in wins:
            YC.yield_pc2()
            if w not in st: nmw = P.names[w]; st[w] = px.norm_stats(Dsh, [nmw], {})[0]; blank[w] = px.allow_of(P.t[w], P.pap[w])
            tw0 = time.time(); V, S, G, sb = prepare(px, m, P, w, nm, f'{a.out}/cache', blank[w], st[w]); tp = time.time() - tw0
            for it in items:
                if it.w != w: continue                     # every version of an item sits in its own window (targets: same-window letters only)
                vl, c = versions(P, V, it, a.pass_); (c.Km == (AS.sdist(it.K) <= AS.MPX)).all() or stop('Km differs from away_spots')
                for name, at, e in vl: X[it.kind][VER[it.kind].index(name), idx[it.kind][id(it)]] = YC.score_W(px, m, V, st[w], S, G, sb, it.K, at, e); nv += 1
                if it.kind == 'h1a' and a.pass_ == 1 and len(chk) < 2:
                    e8 = YC.edit(V, it.K, it.at, 8, it.don); e = dict((n, e) for n, _, e in vl)['ownfill']; chk.append(bool(all(np.array_equal(u, v) for u, v in zip(e8, e)))); chk[-1] or stop('ownfill differs from yard_cause.edit')
            if a.pass_ == 1 and w == rep:
                tc = time.time(); sbc = np.sort(px.smooth(FI.window_px(m, V, st[w]))[blank[w]]); mine = [q for q, h_ in enumerate(H) if h_.w == w and h_.same]; len(mine) >= 10 or stop(f'C0: {len(mine)} same-window letters in the replay window, under 10')
                for q in mine:
                    it = H[q]; vl, c = versions(P, V, it, 1); ev = {n: (at, e) for n, at, e in vl}; ev['tgtink'] = (it.tgt, YC.edit(V, it.K, it.tgt, 8, it.at))
                    for k, name in enumerate(V_C): at, e = ev[name]; XC[k, q] = YC.score_C(px, m, V, st[w], sbc, it.K, at, e)
                msg = f'{now()} {nm} mode C on replay window {P.names[w]}: {len(mine)} letters, {time.time() - tc:.0f} s'
                if nm.endswith('s131'):
                    R = np.load(f'{STEP2R}/PROOF__{nm}.npz'); md5(f'{STEP2R}/PROOF__{nm}.npz') == FILED['step2r_s131'] or stop('step2r file is not the filed one')
                    rl = {int(r): q for q, r in enumerate(R['letter'])}; ix = np.array([rl[H[q].i] for q in mine]); dif = XC[:5][:, mine] - R['X'][[W.VER.index(v) for v in V_C[:5]]][:, ix]
                    ok = bool(all(np.median(np.abs(d)) <= TOL[0] and np.abs(d).max() <= TOL[1] for d in dif)); res = dict(pass_=ok, window=P.names[w], letters=len(mine), tol=TOL, at=now(),
                        per_version={v: dict(median=float(np.median(np.abs(d))), max=float(np.abs(d).max())) for v, d in zip(V_C[:5], dif)}); res['pass'] = res.pop('pass_')
                    json.dump(res, open(f'{a.out}/C0.tmp.json', 'w'), indent=1); os.replace(f'{a.out}/C0.tmp.json', f'{a.out}/C0.json'); msg += f" | C0 REPLAY {'PASS' if ok else 'FAIL'}: " + ', '.join(f'{v} med {r["median"]:.5f} max {r["max"]:.5f}' for v, r in res['per_version'].items())
                    print(msg, flush=True)
                    if not ok: stop('C0 replay misses its tolerance: STOP, nothing saved')
                else: print(msg, flush=True)
            print(f'{now()} {nm} window {P.names[w]}: prep {tp:.0f} s, {nv} versions so far, {time.time() - t:.0f} s', flush=True)
            del G
        if a.pass_ == 1: all(chk) or stop(f'ownfill differs from yard_cause.edit: {chk}')
        meta = dict(run=nm, weights=h, pass_=a.pass_, code=code, filed=FILED, toy=md5(a.toy), split=md5(SPLIT), threads=a.threads, versions=VER, tag=TAGLINE, rep=P.names[rep] if rep is not None else None, ownfill_equals_yard_cause=chk, seconds=round(time.time() - t))
        sv = dict(meta=json.dumps(meta), XC=XC, ver_C=np.array(V_C))
        for k in VER:
            its = [it for it in items if it.kind == k]
            sv.update({f'X_{k}': X[k], f'ver_{k}': np.array(VER[k]), f'row_{k}': np.array([it.i for it in its]), f'comp_{k}': np.array([it.comp for it in its]), f'bin_{k}': np.array([it.b for it in its]), f'win_{k}': np.array([P.names[it.w] for it in its])})
        np.savez(fp[:-4] + '.tmp.npz', **sv); os.replace(fp[:-4] + '.tmp.npz', fp)
        print(f'{now()} {nm} pass {a.pass_} saved: {nv} versions, {time.time() - t:.0f} s | peak footprint {YC.foot()} | {fp} md5 {md5(fp)}', flush=True)
    print(f'{now()} all done, {time.time() - t00:.0f} s', flush=True)
def dry(a, px, a2, P, Dsh, names, tr):
    """label-free: synthetic disks (no letter) on bare spots of one 1B TRAINING window: versions of a disk 'letter' built from the window
    itself (disk = the window's own CT values, no ink claim), the W path against fixin.forward on the edited crop, timings, peak"""
    w = next(i for i in range(P.N) if P.names[i] in tr and P.w[i]['sample'] == 'PHerc0814'); nmw = P.names[w]; nm, h = sorted(names.items())[0]
    md5(f'{WTS}/{nm}.pt') == h or stop('not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{WTS}/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
    st = px.norm_stats(Dsh, [nmw], {})[0]; blank = px.allow_of(P.t[w], P.pap[w]); t = time.time(); os.makedirs(f'{a.out}/cache', exist_ok=True)
    V, S, G, sb = prepare(px, m, P, w, nm + '__DRY', f'{a.out}/cache', blank, st); tp = time.time() - t; g = np.random.default_rng(4242); yy, xx = np.mgrid[:160, :160]; res = []
    for k in range(a.dry):
        r = g.uniform(14, 26); K = np.abs(np.hypot(yy - 80, xx - 80) - r) < 4
        at = tuple(int(v) for v in g.integers(200, 1024 - 360, 2)); don = (at[0] + 170, at[1]); tg = (at[0], at[1] + 170)
        it = L_(kind='h1a', i=-1, j=10 ** 6 + k, b=0, w=w, at=at, don=don, tw=w, tgt=tg, K=K, comp='dry', near=(at[0] + 170, at[1] + 170), same=True)
        t1 = time.time(); vl, c = versions(P, V, it, 1); tv = time.time() - t1; sc = {}; tt = {}
        for name, at_, e in vl: t2 = time.time(); sc[name] = YC.score_W(px, m, V, st, S, G, sb, K, at_, e); tt[name] = time.time() - t2
        _, _, e = next(v for v in vl if v[0] == 'rm_mid'); p, s = YC.map_W(m, V, st, S, G, at, e); y0, y1, x0, x1, s2 = YC.box(at); cr = np.array(V[:, y0:y1, x0:x1]); wy, wx, val = e; cr[:, wy - y0, wx - x0] = val
        dW = float(np.abs(p[s] - FI.forward(m, cr, st, S)[s2]).max()); res.append(dict(dW=dW, t_versions=tv, t_score=sum(tt.values()), n=len(vl)))
        print(f'  disk {k}: {len(vl)} versions, build {tv:.1f} s, score {sum(tt.values()):.1f} s ({np.mean(list(tt.values())):.2f} s each) | W path vs fixin.forward on the edited crop: max |d| {dW:.2e}', flush=True)
    print(f'DRY ({nm}, training window {nmw}, label-free): prep {tp:.0f} s | W path max |d| {max(r["dW"] for r in res):.2e} | peak footprint {YC.foot()} | no score printed, nothing saved', flush=True)
    for f in os.listdir(f'{a.out}/cache'):
        if '__DRY__' in f: os.remove(f'{a.out}/cache/{f}')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('pass_', type=int, choices=[1, 2]); p.add_argument('out'); p.add_argument('--readers', required=True); p.add_argument('--threads', type=int, default=2)
    p.add_argument('--dry', type=int, default=0); p.add_argument('--toy', default=f'{HERE}/logs/toy_test_v3.json'); main(p.parse_args())
