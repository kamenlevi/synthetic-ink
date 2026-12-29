"""lab bench PAINT JUDGE, part 1 (0814): PF0_JUDGE.md. Do frozen real-ink readers see today's paint, and beyond its brightness bump? (P2: not in this run)
Readers: 1B RP s131-s134 (RP_SEAL 45164a08), mode W (yard/yard_cause.py map_W / score_W + yard/fixin.py; one set of numbers per window).
Items: today's paint, arm S (gate4.py: ink.by = plain_by, kind = ARMS['S']), cell 1A's stock, 0814 items, each on its OWN host tile in 1A's
fold-1 training windows (which RP 1B never trained on), drawn by ink.use(rng [7979, j]) until 400 distinct items.
Versions, edits only inside the item's halo M, 8 bit like main4so (round, clip):
  BARE  untouched | PAINT ink.crop | BUMP B + g(D)M | REST B + (D - g(D))M | STRONG B + 2.5 D |
  TWIN  B + c (Dt - g(Dt))M, Dt = (donor - B)M, c per layer = REST's rms inside M / the donor rest's rms inside M (amendment A2, the checker 22:51)
  D = PAINT - BARE per layer; g = Gaussian, half power at 25 px (sigma 3.31 px), per layer. P2 is left out of this run (amendment A2).
Score: mean over the stroke (ink.lab == 1) of the rank of the smoothed map among the window's blank px (allow_of of its real labels).
Commands
  items OUT   its own process (amendment A3: the world build alone peaks near 4 GB): builds 1A's world, draws the 400 items, checks the saved
              crop against ink.crop on 8 items, saves judge/items/ITEMS.npz (no reader, no score)
  dry OUT     made-up input only: a disk pattern stands in for the paint (no paint item is scored): W path vs a full forward, the
              decomposition, timing, peak; plus the item draw's counts (no scores)
  run OUT     needs CHECKED_EXT2_JUDGE.txt; one process, one reader after another; saves scores per reader, prints none
  lines OUT   once, after all four readers: the lines and the words
Beside the words (amendment A1): the UNTOUCHED-CT arm from YARD stage 1's saved mode-W scores of the same four readers on the 392 H1A
same-window letters (already read and reported; no new reading of a real letter): UNTOUCHED = own - target, MOVED = tgtink - target.
CPU only: nice 17 (no launch-time taskpolicy -b: the lead's rule of 23:0x; the governor backgrounds by -p), 4 threads, <= 4 GB."""
import argparse, json, os, sys, time, hashlib
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'
sys.path[:0] = [f'{LB}/yard', NX, f'{FA}/code/proxy4', 'LABS/LAB_P2_0211']
import numpy as np, cv2
import yard_cause as YC
FI, T3, A, cg5 = YC.FI, YC.T3, YC.A, YC.cg5
TE = f'{FA}/data/teach'; PACK, SPLIT = f'{FA}/data/cgen5/pack', f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json'; INKROOT = 'DISK/prizes_renders/the painter lab/a3main'
WTS, SEAL, DEV, P2ROOT = f'{TE}/rp_set', f'{TE}/RP_SEAL.json', f'{TE}/away/DEVLIST.json', 'LABS/LAB_P2_0211'
CHECKED, ITEMS = f'{HERE}/CHECKED_EXT2_JUDGE.txt', f'{HERE}/items/ITEMS.npz'
PINS = {SEAL: '45164a0887a10515c2ed91a689d6707f', DEV: '996ed568ca8b5f0dd0bbf4bf7a1e4365', SPLIT: '9a50c243ad3e181ed336c78768dbcb63',
        f'{NX}/gate4.py': 'f65f8a9f7351662741c9b5b0db5af9b8', f'{FA}/code/proxy4/main4so.py': 'b6b71b14d1dc5dd9dcffcff5b8d74fc3', f'{NX}/proof3d.py': 'fddc56d974d5c896005980e5b3b3e774',
        f'{TE}/dials/V2.json': '389b632c04c7b681a8009713cf0ca376', f'{P2ROOT}/p2grain.py': '067512639bd926616db508fccfc8ccae',
        f'{LB}/yard/yard_cause.py': '7cf7de0986bf7f873d6863bbbad3904e', f'{LB}/yard/fixin.py': '72b3efeb156c2e4d2625e540e5568f55'}
N_ITEMS, SC, T0814, SIG, STRONG_X, T0 = 400, 'PHerc0814', .0678, 25 * np.sqrt(np.log(2)) / (2 * np.pi), 2.5, 160
VER = ('BARE', 'PAINT', 'BUMP', 'REST', 'STRONG', 'TWIN')
def stop(x): sys.exit('REFUSED / STOP: ' + x)
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def pins():
    for f, m in PINS.items(): md5f(f) == m or stop(f'{os.path.basename(f)} is not at its pinned md5')
def g(D):
    """per layer Gaussian, half power at 25 px (sigma 3.31 px)"""
    return np.stack([cv2.GaussianBlur(np.ascontiguousarray(x, np.float32), (0, 0), SIG) for x in D])
def q8(x): return np.clip(np.rint(x), 0, 255).astype(np.uint8)
def tiles(B, P, M, Bd):
    """the versions of one tile from the bare tile B, the painted tile P, the halo M and the donor tile Bd (or None); P2's from P2's tile"""
    B32 = B.astype(np.float32); D = P.astype(np.float32) - B32; gD = g(D) * M; R = (D - gD) * M; o = dict(PAINT=P, BUMP=q8(B32 + gD), REST=q8(B32 + R), STRONG=q8(B32 + STRONG_X * D))
    if Bd is not None:
        Dt = (Bd.astype(np.float32) - B32) * M; Rt = (Dt - g(Dt) * M) * M; rms = lambda X: np.sqrt((X[:, M] ** 2).mean(1)); c = rms(R) / np.maximum(rms(Rt), 1e-6)
        o['TWIN'] = q8(B32 + c[:, None, None] * Rt)
    return o, D, gD
def decomp(B, P, M, o, D, gD):
    """amendment A3: PAINT = BUMP + REST - BARE holds exactly before 8 bit; in 8 bit it can fail only where BUMP or REST clips at 0 or 255
    -> (8-bit max error at the unclipped halo px, max error before 8 bit, the number of clipped halo px)"""
    B32 = B.astype(np.float32); R = (D - gD) * M; fb, fr = B32 + gD, B32 + R; cl = ((fb < -.5) | (fb > 255.5) | (fr < -.5) | (fr > 255.5)) & M[None]
    e8 = np.abs(o['BUMP'].astype(np.float32) + o['REST'] - B32 - P)[:, M][~cl[:, M]]
    return float(e8.max()) if e8.size else 0., float(np.abs(fb + fr - B32 - P.astype(np.float32))[:, M].max()), int(cl.sum())
def edit_of(X, M, at):
    ii, jj = np.nonzero(M); return at[0] + ii, at[1] + jj, np.asarray(X)[:, ii, jj]
def readers(px, a2, torch):
    Z = json.load(open(SEAL)); DV = json.load(open(DEV)); nm = {n: h for n, h in Z['weights'].items() if n.split('__')[2] == '1B'}
    for n in nm: (n.split('__')[1] == 'RP' and n not in DV['weights']) or stop(f'{n}: not a real-ink reader, or a declared paint reader')
    sorted(nm) == [f'T3__RP__1B__s{s}' for s in (131, 132, 133, 134)] or stop('not the four sealed 1B RP readers')
    def load(n):
        md5f(f'{WTS}/{n}.pt') == nm[n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{WTS}/{n}.pt', map_location='cpu', weights_only=True)); return m.eval()
    return sorted(nm), load
def draw(px, a2, sp, n_items, p2=False, edir=None):
    """today's paint items (and P2's for the same draws): [(i, window name, (ty, tx), stroke K, halo M, e, e2)], with the draw's counts"""
    import gate4 as G4, p2grain as P2
    D, TU, W, src, ink = G4.world(PACK, px, a2, '1A', SPLIT, INKROOT, sp, 1)
    ink.plain_by = [b[[ink.sc[i] == SC for i in b]] for b in ink.plain_by]; all(len(b) for b in ink.plain_by) or stop('a class is empty'); ink.by = ink.plain_by; ink.kind = G4.ARMS['S']
    abs(ink.V['S'][SC]['t'] - T0814) < .001 or stop('other strength'); G4.STRONG == 1 or stop('STRONG is not 1')
    tr = set(sp['cells']['1A']['train']); tb = set(sp['cells']['1B']['train']); un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool); cls = {int(i): b for b, Lb in enumerate(ink.plain_by) for i in Lb}
    L, seen, rep, j = [], set(), 0, 0
    while len(L) < n_items and j < 20 * n_items:
        i, e, k, f = ink.use(np.random.default_rng([7979, j]), False, px.CMIX); j += 1
        if i in seen: rep += 1; continue
        seen.add(i); w = ink.w[i]; (w in tr and w not in tb) or stop(f'host {w} is not in 1A training only'); L.append(dict(i=int(i), j=j - 1, w=w, at=(int(ink.I[i][7]), int(ink.I[i][8])), K=ink.lab[i] == 1, M=un(ink.M, i), e=np.asarray(e) if edir is None else esave(edir, len(L), e), k=cls[int(i)]))
    if p2:
        P2.dress(ink, D, '1A', 'read', root=P2ROOT, split='SPLIT_P2.json')
        for it in L: i, e2, _, _ = ink.use(np.random.default_rng([7979, it['j']]), False, px.CMIX); i == it['i'] or stop('P2 drew another item'); it['e2'] = np.asarray(e2)
    return D, ink, L, dict(draws=j, repeats=rep, items=len(L), stock_0814=int(sum(len(b) for b in ink.plain_by)))
def esave(d, q, e):
    """amendment A3: each item's e goes to disk at once (float64, as drawn), so the draw holds no e in memory"""
    os.makedirs(d, exist_ok=True); f = f'{d}/e_{q:03d}.npy'; np.save(f, np.asarray(e)); return f
def items_md5():
    return hashlib.md5((md5f(ITEMS) + ''.join(md5f(f'{os.path.dirname(ITEMS)}/e/e_{q:03d}.npy') for q in range(N_ITEMS))).encode()).hexdigest()
class _Crop:
    """the packed halos of the saved items, so that gate4.Ink.crop (main4so's deliver) runs unchanged without the world"""
    def __init__(s, M): s.M = M
def items(a):
    """its own process: the world build and the draw; saves the items (no reader, no score)"""
    import gate4 as G4; cg, px, a2, run = A.frozen(); pins(); sp = json.load(open(SPLIT)); t0 = time.time(); D, ink, L, c = draw(px, a2, sp, N_ITEMS, edir=f'{os.path.dirname(ITEMS)}/e')
    sh = _Crop({it['i']: ink.M[it['i']] for it in L}); bad = 0
    for it in L[:8]:
        B = np.asarray(D.V(it['w'])[:, it['at'][0]:it['at'][0] + T0, it['at'][1]:it['at'][1] + T0]); e = np.load(it['e']); bad += int(not np.array_equal(ink.crop(B, it['i'], e), G4.Ink.crop(sh, B, it['i'], e)))
    bad == 0 or stop('the saved crop differs from ink.crop'); os.makedirs(os.path.dirname(ITEMS), exist_ok=True)
    np.savez(ITEMS + '.tmp.npz', i=[it['i'] for it in L], j=[it['j'] for it in L], w=np.array([it['w'] for it in L]), at=[it['at'] for it in L], k=[it['k'] for it in L],
             K=np.stack([np.packbits(it['K']) for it in L]), M=np.stack([ink.M[it['i']] for it in L]), ne=[np.load(it['e'], mmap_mode='r').shape[1] for it in L],
             meta=json.dumps(dict(code=md5f(os.path.abspath(__file__)), draw=c, sec=time.time() - t0, foot=YC.foot())))
    os.replace(ITEMS + '.tmp.npz', ITEMS); print(f'ITEMS: {c}; crop check on 8 items: identical; e {np.load(L[0]["e"]).dtype}; {time.time() - t0:.0f} s; footprint {YC.foot()} (peak); items md5 {items_md5()}', flush=True)
def load_items():
    """the saved items -> (the items as draw() gives them, the draw's counts, a crop function that is gate4.Ink.crop)"""
    import gate4 as G4; z = np.load(ITEMS); m = json.loads(str(z['meta'])); m['code'] == md5f(os.path.abspath(__file__)) or stop('ITEMS.npz was saved by other code'); n = len(z['i']); ed = f'{os.path.dirname(ITEMS)}/e'
    un = lambda x: np.unpackbits(x).reshape(160, 160).astype(bool)
    L = [dict(i=int(z['i'][q]), j=int(z['j'][q]), w=str(z['w'][q]), at=tuple(int(v) for v in z['at'][q]), K=un(z['K'][q]), M=un(z['M'][q]), e=f'{ed}/e_{q:03d}.npy', k=int(z['k'][q])) for q in range(n)]
    all(np.load(L[q]['e'], mmap_mode='r').shape == (17, z['ne'][q]) == (17, L[q]['M'].sum()) for q in range(n)) or stop('an e file does not fit its halo')
    sh = _Crop({int(z['i'][q]): z['M'][q] for q in range(n)}); return L, m['draw'], (lambda B, i, e: G4.Ink.crop(sh, B, i, np.load(e))), items_md5()
def counts(L, P):
    import collections
    wc = collections.Counter(it['w'] for it in L); pc = collections.Counter(P.w[P.names.index(it['w'])]['comp'] for it in L); kc = collections.Counter(it['k'] for it in L)
    return f'{len(L)} items on {len(wc)} windows and {len(pc)} places; per place min {min(pc.values())}, median {int(np.median(list(pc.values())))}, max {max(pc.values())}; classes {dict(sorted(kc.items()))}'
def donor(blank, M, at, i):
    """a bare tile of the same window: M wholly on blank px, >= 160 px from the item's tile; the first of a [7980, i]-seeded 16 px grid order"""
    H = blank.shape[0]; ys = np.arange(0, H - T0 + 1, 16); c = [(y, x) for y in ys for x in ys if max(abs(y - at[0]), abs(x - at[1])) >= T0]
    for q in np.random.default_rng([7980, i]).permutation(len(c)):
        y, x = c[q]
        if blank[y:y + T0, x:x + T0][M].all(): return y, x
    return None
def window_prep(px, m, P, w, cache, nm, torch):
    V = np.asarray(P.sv[w]); D_ = type('D', (), dict(V=staticmethod(lambda n: P.sv[P.names.index(n)]), P=staticmethod(lambda n: P.pap[P.names.index(n)]))); st = px.norm_stats(D_, [P.names[w]], {})[0]
    blank = px.allow_of(P.t[w], P.pap[w]); X5 = FI.prep(V, st); cf = f'{cache}/J__{nm}__{w}.npz'
    if os.path.exists(cf): z = np.load(cf); S = [(torch.from_numpy(z['mu'][k]), torch.from_numpy(z['var'][k])) for k in (0, 1)]; G = FI.stem_map(m, X5, S); sb = z['sb']
    else:
        S = FI.stats(m, X5); G = FI.stem_map(m, X5, S); sb = np.sort(px.smooth(FI.body_tiled(m, G))[blank]); os.makedirs(cache, exist_ok=True)
        np.savez(cf + '.tmp.npz', mu=np.stack([s[0].numpy() for s in S]), var=np.stack([s[1].numpy() for s in S]), sb=sb); os.replace(cf + '.tmp.npz', cf)
    return V, st, S, G, sb, blank
def frozen():
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); return px, a2, torch
def dry(a):
    """made-up input only; nothing of the paint is scored"""
    px, a2, torch = frozen(); pins(); sp = json.load(open(SPLIT)); P = cg5.Pack(PACK, 1, 'train'); t0 = time.time()
    L, c, crop, imd = load_items(); print(f'draw (ITEMS.npz {imd}): {c} | {counts(L, P)} ({time.time() - t0:.0f} s; no item is scored)', flush=True)
    nms, load = readers(px, a2, torch); m = load(nms[0]); w = P.names.index(L[0]['w']); t = time.time(); V, st, S, G, sb, blank = window_prep(px, m, P, w, f'{a.out}/cache_dry', nms[0], torch); tw = time.time() - t
    at, M = L[0]['at'], L[0]['M']; yy, xx = np.mgrid[:160, :160]; K = (yy - 80) ** 2 + (xx - 80) ** 2 <= 30 ** 2; Md = (yy - 80) ** 2 + (xx - 80) ** 2 <= 40 ** 2   # a made-up disk, not the item
    B = np.asarray(V[:, at[0]:at[0] + T0, at[1]:at[1] + T0]); Pd = q8(B.astype(np.float32) + .07 * st[1] * K); dn = donor(blank, Md, at, L[0]['i']); Bd = None if dn is None else np.asarray(V[:, dn[0]:dn[0] + T0, dn[1]:dn[1] + T0])
    o, Dd, gD = tiles(B, Pd, Md, Bd); dec, dfl, ncl = decomp(B, Pd, Md, o, Dd, gD)
    t = time.time(); sc = {v: YC.score_W(px, m, V, st, S, G, sb, K, at, edit_of(o[v], Md, at) if v != 'BARE' else None) for v in ('BARE', 'PAINT', 'BUMP', 'REST', 'STRONG') + (('TWIN',) if Bd is not None else ())}; tv = (time.time() - t) / len(sc)
    p, s = YC.map_W(m, V, st, S, G, at, edit_of(o['PAINT'], Md, at)); y0, y1, x0, x1, s2 = YC.box(at); cr = np.array(V[:, y0:y1, x0:x1]); wy, wx, val = edit_of(o['PAINT'], Md, at); cr[:, wy - y0, wx - x0] = val
    chk = float(np.abs(p[s] - FI.forward(m, cr, st, S)[s2]).max())
    print(f'W path vs a full forward on the edited crop: max |d| {chk:.2e} (must be < 1e-4)\ndecomposition: before 8 bit max |BUMP + REST - BARE - PAINT| = {dfl:.1e} (must be < 1e-3); in 8 bit, at the px where no version clips, {dec:.0f} grey levels (rounding only, must be <= 1); {ncl} halo px clip at 0 or 255 (A3: counted, not checked)\n'
          f'made-up disk (+.07 IQR) scores - BARE: ' + ', '.join(f'{v} {x - sc["BARE"]:+.3f}' for v, x in sc.items() if v != 'BARE') + f'\nwindow prep {tw:.0f} s, a version {tv:.2f} s; footprint now {YC.foot()} (peak)', flush=True)
    chk < 1e-4 and dec <= 1 and dfl < 1e-3 or stop('the dry checks failed')
def run(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_JUDGE.txt'); px, a2, torch = frozen(); pins(); sp = json.load(open(SPLIT)); P = cg5.Pack(PACK, 1, 'train'); os.makedirs(a.out, exist_ok=True)
    L, c, crop, imd = load_items(); print(f'draw (ITEMS.npz {imd}): {c} | {counts(L, P)}', flush=True); nms, load = readers(px, a2, torch); wins = sorted({P.names.index(it['w']) for it in L})
    for nm in nms:
        f = f'{a.out}/JUDGE__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        m = load(nm); X = np.full((len(VER), len(L)), np.nan); CL = np.zeros((len(L), 2), int); t = time.time()
        for w in wins:
            V, st, S, G, sb, blank = window_prep(px, m, P, w, f'{a.out}/cache', nm, torch)
            for q, it in enumerate(L):
                if P.names.index(it['w']) != w: continue
                at, K, M = it['at'], it['K'], it['M']; B = np.asarray(V[:, at[0]:at[0] + T0, at[1]:at[1] + T0]); dn = donor(blank, M, at, it['i']); Bd = None if dn is None else np.asarray(V[:, dn[0]:dn[0] + T0, dn[1]:dn[1] + T0])
                Pt = crop(B, it['i'], it['e']); o, Dt_, gDt = tiles(B, Pt, M, Bd); dec, dfl, ncl = decomp(B, Pt, M, o, Dt_, gDt); dfl < 1e-3 and dec <= 1 or stop(f'decomposition fails on item {q}'); CL[q] = ncl, M.sum() * B.shape[0]
                for v, name in enumerate(VER):
                    if name == 'BARE': X[v, q] = YC.score_W(px, m, V, st, S, G, sb, K, at, None)
                    elif name in o: X[v, q] = YC.score_W(px, m, V, st, S, G, sb, K, at, edit_of(o[name], M, at))
        rows = np.array([(it['i'], it['j'], P.names.index(it['w']), it['at'][0], it['at'][1], it['k']) for it in L]); comp = np.array([P.w[r[2]]['comp'] for r in rows])
        np.savez(f + '.tmp.npz', X=X, ver=np.array(VER), rows=rows, comp=comp, clip=CL, meta=json.dumps(dict(reader=nm, code=md5f(os.path.abspath(__file__)), items=imd, pins=PINS, draw=c, sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {len(L)} items, {time.time() - t:.0f} s (scores not printed)', flush=True)
def lines(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_JUDGE.txt'); sys.path.insert(0, NX); import proof3d as Q
    Z = [np.load(f'{a.out}/JUDGE__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]; meta = [json.loads(str(z['meta'])) for z in Z]
    all(m['code'] == md5f(os.path.abspath(__file__)) for m in meta) or stop('saved by other code'); all((z['rows'] == Z[0]['rows']).all() for z in Z) or stop('readers read other items'); len({m['items'] for m in meta}) == 1 or stop('readers read other ITEMS files')
    comp = Z[0]['comp']; P_ = sorted(set(comp)); g_ = np.searchsorted(P_, comp); ver = list(Z[0]['ver']); ln = lambda e: f'{e[0]:+.3f} [{e[0] - e[1]:+.3f}, {e[0] + e[1]:+.3f}] ({e[2]:.1f} effective places)'
    def line(v, sel=None):
        x = np.stack([z['X'][ver.index(v)] - z['X'][ver.index('BARE')] for z in Z]); k = np.isfinite(x[0]) & (sel if sel is not None else True); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[k], 0), 1)
        d = np.stack([np.bincount(g_[k], weights=r[k], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); d = np.where(n[:, 0] > 0, d, np.nan)[:, :, None]; return Q.est(n, {'1B': d}), int(n.sum()), int((n > 0).sum())
    print(f'PAINT JUDGE, part 1 (0814): frozen 1B RP s131-s134, mode W; today\'s paint (arm S, 0814 strength) at its own 1A host spots; X - BARE, 95 %, places resampled. Draw: {meta[0]["draw"]}')
    E = {}
    for v in VER[1:]: E[v], nl, npl = line(v); print(f'  {v} - BARE: {nl} items, {npl} places: {ln(E[v])}')
    lo = lambda e: e[0] - e[1]; hi = lambda e: e[0] + e[1]; ctrl = lo(E['STRONG']) > 0 and lo(E['TWIN']) <= 0 <= hi(E['TWIN'])
    for tag, (p, r) in (("TODAY'S PAINT", ('PAINT', 'REST')),):
        w = 'CONTROLS FAILED, no word' if not ctrl else 'SEEN BEYOND ITS BUMP' if lo(E[r]) > 0 else 'SEEN ONLY AS A BUMP' if lo(E[p]) > 0 else 'NOT SEEN'
        print(f'WORD, {tag}: {w}   (STRONG lower end {lo(E["STRONG"]):+.3f}; TWIN {ln(E["TWIN"])}; {p} lower end {lo(E[p]):+.3f}; {r} lower end {lo(E[r]):+.3f})')
    cl = Z[0]['clip']; print(f'disclosed (A3): {int(cl[:, 0].sum())} of {int(cl[:, 1].sum())} halo voxels ({cl[:, 0].sum() / cl[:, 1].sum():.4%}) clip at 0 or 255 in BUMP or REST; {int((cl[:, 0] > 0).sum())} of {len(cl)} items have any')
    print('beside, never deciding: real faint 0814 letters, look 1 base (same readers and scorer, other outlines and places, cited): +.070 [+.036, +.103]')
    Y = [np.load(f'{LB}/yard/out/YC1__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]; yv = [str(x) for x in Y[0]['ver']]; yc = Y[0]['comp']; YP = sorted(set(yc)); yg = np.searchsorted(YP, yc)
    all((y['row'] == Y[0]['row']).all() for y in Y) or stop('YARD stage 1 readers read other letters')
    for tag, (u, v) in (('UNTOUCHED-CT, real H1A letters: own - target (letter site minus bare target, both untouched)', ('own', 'target')), ('MOVED, real H1A letters: tgtink - target (the letter pasted on the bare target, like the paint)', ('tgtink', 'target'))):
        x = np.stack([y['X'][yv.index(u)] - y['X'][yv.index(v)] for y in Y]); k = np.isfinite(x).all(0); n = np.zeros((len(YP), 1)); np.add.at(n, (yg[k], 0), 1)
        d = np.stack([np.bincount(yg[k], weights=r[k], minlength=len(YP)) / np.maximum(n[:, 0], 1) for r in x]); d = np.where(n[:, 0] > 0, d, np.nan)[:, :, None]; e = Q.est(n, {'1B': d}); print(f'  {tag}: {int(n.sum())} letters, {int((n > 0).sum())} places: {ln(e)}')
    print('  (from YARD stage 1 saved scores, md5s ' + ' '.join(md5f(f'{LB}/yard/out/YC1__T3__RP__1B__s{s}.npz')[:8] for s in (131, 132, 133, 134)) + '; read and reported at stage 1; printed only)')
    k = Z[0]['rows'][:, 5]
    for b in sorted(set(k.tolist())):
        for v in ('PAINT', 'REST'): e, nl, npl = line(v, k == b); print(f'  class {b}, {v} - BARE: {nl} items, {npl} places: {ln(e)}')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['items', 'dry', 'run', 'lines']); p.add_argument('out'); a = p.parse_args(); dict(items=items, dry=dry, run=run, lines=lines)[a.cmd](a)
