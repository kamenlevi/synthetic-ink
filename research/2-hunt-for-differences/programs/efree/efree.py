"""lab bench EDIT-FREE study (PF0_EFREE.md; the test rules section 3, the lead 02:5x). Nothing is edited: real fold-0 faint letters are read as they are.
(i) PROPERTIES: each letter's INTACT (letter - mean of its NEAR sites; one untouched mode-W pass per window and reader) against reader-free
    properties computed and saved BEFORE any score: B, DEPTH_AT, TEX_FINE, TEX_MID, TEX_COARSE, WIDTH, EDGE, COHER, CRACK (see props()).
    One regression (scroll intercepts, properties standardised within scroll, letters weighted 1/sqrt(letters of their place)); places
    resampled within scroll and readers resampled as seeds; Bonferroni over the 9 properties. Words: TRACKS BEING SEEN / NOT SHOWN TO TRACK.
(ii) SENSITIVITY: the input gradient of the first-order rank score (mean over the outline of the rank of the smoothed map among the window's
    blank px) at a seeded subset of letters and at their first NEAR site, with the window's own statistics fixed (mode W). Energy by layer
    relative to the surface, by band (FINE < 6.3 px, MIDDLE 6.3-25, COARSE > 25) and by region (stroke, edge band, halo, beyond); first-order
    projections of today's paint (the letter's own 0A painted item at its scroll's strength, averaged over the paint's depth law), of a smooth
    made-up ink and of +1 grey level in the stroke. No word.
Letters: read_mix.py's selection (cd485b4b), copied: cell 0B's TEST windows (SPLIT3) minus (107)'s dropped windows, fold 0, a label component
on papyrus >= 100 px, median teacher value in the faint bin, < 1 % empty px, NEAR sites 8-64 px, donor D 64-160 px; 0139 and 0814 only.
Asserted: no window in cell 1B's training, LIST_ea1 (7b71be78), V2's TEST (FRESH_SPLIT_14A 04d3afa8, by segment) or the reserve segments
(LIST_b0c 1da6cdbc). Real letters only with the test rules's md5 ((105) 2c).
Readers: RP 1B s131-s134 (RP_SEAL 45164a08), mode W (yard_cause / fixin, exact on CPU).
Commands: dry OUT (made-up input only: gradient vs finite differences on a 1A training window's bare site; timings) | props OUT | score OUT |
          grad OUT | lines OUT.   CPU: nice 17, <= 4 threads, <= 6 GB; no launch-time taskpolicy -b."""
import argparse, json, os, sys, time, hashlib
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'
sys.path[:0] = [f'{LB}/yard', NX, f'{FA}/code/proxy4']
import numpy as np, cv2
from scipy import ndimage as ndi
import yard_cause as YC
FI, T3, A, cg5 = YC.FI, YC.T3, YC.A, YC.cg5
TE = f'{FA}/data/teach'; PACK, SPLIT, SHARES = f'{FA}/data/cgen5/pack', f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json', f'{LB}/tiny/TINY_SHARES.json'
WTS, SEAL, DEV = f'{TE}/rp_set', f'{TE}/RP_SEAL.json', f'{TE}/away/DEVLIST.json'; INK0A = 'DISK/prizes_renders/the painter lab/a3main/ink_0A'
LIST_ea1, V2S, RES = f'{FA}/data/proxy4/LIST_ea1.json', 'LABS/TUNERS/data/FRESH_SPLIT_14A.json', f'{FA}/data/d4x/kit/LIST_b0c.json'
R122, R122_MD5 = 'LABS/checks/work/deliver_v8/preregs/the test rules', '5d2f3fe24777aa9005685981f9dcec52'
CHECKED = f'{HERE}/CHECKED_EXT2_EFREE.txt'
PINS = {SEAL: '45164a0887a10515c2ed91a689d6707f', DEV: '996ed568ca8b5f0dd0bbf4bf7a1e4365', SPLIT: '9a50c243ad3e181ed336c78768dbcb63', LIST_ea1: '7b71be78', V2S: '04d3afa8', RES: '1da6cdbc',
        f'{NX}/read_mix.py': 'cd485b4b9b53474a4087fa1fd618e2bb', f'{NX}/proof3d.py': 'fddc56d974d5c896005980e5b3b3e774', f'{LB}/yard/yard_cause.py': '7cf7de0986bf7f873d6863bbbad3904e',
        f'{LB}/yard/fixin.py': '72b3efeb156c2e4d2625e540e5568f55', f'{TE}/dials/V2.json': '389b632c04c7b681a8009713cf0ca376', f'{INK0A}/LAWS.json': 'fe30d6a4ce5b68ffb905a63b9f6b32ef', f'{INK0A}/ITEMS3_0A.npz': 'b73cd960015fd92a06227398101a08d9'}
PROPS = ('B', 'DEPTH_AT', 'TEX_FINE', 'TEX_MID', 'TEX_COARSE', 'WIDTH', 'EDGE', 'COHER', 'CRACK')
S63, S25 = 6.3 * np.sqrt(np.log(2)) / (2 * np.pi), 25 * np.sqrt(np.log(2)) / (2 * np.pi); MARG, N2, SEED = 72, 400, 8811
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def pins():
    for f, m in PINS.items(): m is None or md5f(f).startswith(m) or stop(f'{os.path.basename(f)} is not at its pinned md5')
def filed():
    md5f(R122) == R122_MD5 and 'edit-free' in open(R122).read() or stop('(105) 2c: no test rules that names these letters for this study')
def frozen():
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); return px, a2, torch
def readers(px, a2, torch):
    Z = json.load(open(SEAL)); DV = json.load(open(DEV)); nm = {n: h for n, h in Z['weights'].items() if n.split('__')[2] == '1B'}
    for n in nm: (n.split('__')[1] == 'RP' and n not in DV['weights']) or stop(f'{n}: not a real-ink reader, or a declared paint reader')
    sorted(nm) == [f'T3__RP__1B__s{s}' for s in (131, 132, 133, 134)] or stop('not the four sealed 1B RP readers')
    def load(n):
        md5f(f'{WTS}/{n}.pt') == nm[n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{WTS}/{n}.pt', map_location='cpu', weights_only=True)); return m.eval()
    return sorted(nm), load
# ---------------------------------------------------------------- letters (read_mix.letters, copied; + the exclusion asserts and the 0A paint item)
def letters(px):
    SP = json.load(open(SPLIT)); SH = json.load(open(SHARES)); keep = {n for n in SH['rows'] if n not in SH['dropped']}; tw = sorted(set(SP['cells']['0B']['test']) & keep); tr = set(SP['cells']['0B']['train'])
    t1b = set(SP['cells']['1B']['train']); sel = set(json.load(open(LIST_ea1))['windows']); v2 = {w['seg'] for w in json.load(open(V2S))['windows'] if w['part'] == 'TEST'}; rs = {s for L in json.load(open(RES))['reserved'].values() for s in L}
    comp = {q['win']: q['comp'] for q in json.load(open(f'{PACK}/MANIFEST_V5.json'))['windows']}; trp = {comp[x] for x in tr if x in comp}; P = cg5.Pack(PACK, 0, 'train')
    I = np.load(f'{INK0A}/ITEMS3_0A.npz')['items']; item = {}
    for q, r in enumerate(I): item.setdefault(int(r[2]), q)
    L, C = [], dict(windows=0, components=0, other_scroll=0, small=0, not_faint=0, empty=0, place_in_training=0, no_near=0, no_d=0, used=0, excluded_windows=0)
    g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]
    for w, n in enumerate(P.names):
        if n not in tw: continue
        seg = P.segs[w]
        if n in t1b or n in sel or seg in v2 or seg in rs: C['excluded_windows'] += 1; continue
        C['windows'] += 1; v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); vz = (v == 0).mean(0).astype(np.float32); HW = lab.shape
        bad = cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~pap
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            C['components'] += 1; K = (lab == int(P.comps[j, 1])) & pap
            if P.w[w]['sample'] not in ('PHerc0139', 'PHerc0814'): C['other_scroll'] += 1; continue
            if K.sum() < 100: C['small'] += 1; continue
            if np.digitize(np.median(t[lab == int(P.comps[j, 1])]), px.CUTS) != 0: C['not_faint'] += 1; continue
            if vz[K].mean() >= .01: C['empty'] += 1; continue
            if comp[n] in trp: C['place_in_training'] += 1; continue
            ys, xs = np.nonzero(K); y0, x0 = ys.min(), xs.min(); k = K[y0:ys.max() + 1, x0:xs.max() + 1]; dk = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            def site(dy, dx):
                a, b = y0 + dy, x0 + dx
                if a < 0 or b < 0 or a + k.shape[0] > HW[0] or b + k.shape[1] > HW[1]: return None
                s = (slice(a, a + k.shape[0]), slice(b, b + k.shape[1])); d = dk[s][k]
                if bad[s][k].any() or vz[s][k].mean() >= .01: return None
                return d.min(), (a, b)
            near, D, used = [], None, [(int(y0), int(x0))]; kd = cv2.dilate(np.pad(k, 8).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
            def apart(p, q):
                da, db = q[0] - p[0], q[1] - p[1]; h, w_ = k.shape
                if abs(da) >= h + 8 or abs(db) >= w_ + 8: return True
                o = np.zeros((h + 16 + 2 * abs(da), w_ + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w_ + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w_] = k; return not (o & z).any()
            for dy, dx in OFF:
                q = site(int(dy), int(dx))
                if q is None or q[0] < 8 or not all(apart(u, q[1]) for u in used[1:]): continue
                if q[0] <= 64 and len(near) < 3: near.append(q[1]); used.append(q[1])
                elif 64 < q[0] <= 160 and D is None: D = q[1]; used.append(q[1])
                if len(near) == 3 and D is not None: break
            if not near: C['no_near'] += 1; continue
            C['no_d'] += D is None; L.append(dict(w=w, n=n, place=comp[n], scroll=P.w[w]['sample'], j=j, k=k, own=(int(y0), int(x0)), near=near, D=D, item=item.get(j, -1))); C['used'] += 1
    return P, L, C
# ---------------------------------------------------------------- reader-free properties (CT and labels only)
def surface(prof):
    """the layer of the steepest rise of a depth profile (smoothed over layers, sub-layer by a parabola)"""
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
def at(X, p, k): return X[..., p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]][..., k]
def boxc(p, k, H, m=24):
    """a canvas around the outline at p: (window slice, the outline on it)"""
    y0, x0 = max(0, p[0] - m), max(0, p[1] - m); y1, x1 = min(H, p[0] + k.shape[0] + m), min(H, p[1] + k.shape[1] + m); Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; return (slice(y0, y1), slice(x0, x1)), Kc
def site_feats(V, p, k, s, iqr):
    """per site (the outline at p): mean CT per layer; band energies per layer (FINE, MIDDLE, COARSE); edge contrast, coherence and crack response at the surface layers"""
    H = V.shape[1]; sl, Kc = boxc(p, k, H); X = np.asarray(V[:, sl[0], sl[1]], np.float32); g1 = np.stack([cv2.GaussianBlur(x, (0, 0), S63) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), S25) for x in X])
    bands = (X - g1, g1 - g2, g2 - g2.mean((1, 2), keepdims=True)); E = np.stack([(b[:, Kc] ** 2).mean(1) for b in bands])          # (3, 17)
    zs = [z for z in range(17) if abs(z - s) <= 1.5] or [int(round(s))]; Xs = X[zs].mean(0); din = cv2.distanceTransform(Kc.astype(np.uint8), cv2.DIST_L2, 3); dout = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, 3)
    edge = (Xs[(din > 0) & (din <= 2)].mean() - Xs[(dout > 0) & (dout <= 3)].mean()) / iqr
    gx, gy = (cv2.Sobel(cv2.GaussianBlur(Xs, (0, 0), 1.), cv2.CV_32F, *o, ksize=3) for o in ((1, 0), (0, 1))); J = [cv2.GaussianBlur(a, (0, 0), 2.) for a in (gx * gx, gy * gy, gx * gy)]
    l = np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2); coh = (l / np.maximum(J[0] + J[1], 1e-6)) ** 2; log = ndi.gaussian_laplace(Xs, 1.)                       # LoG > 0: thin dark lines / spots
    return X[:, Kc].mean(1), E, float(edge), float(coh[Kc].mean()), float(np.maximum(log[Kc], 0).mean() / iqr)
def width(k):
    per = int((k & ~cv2.erode(k.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).sum()); return 2. * k.sum() / max(per, 1)
def props(a):
    filed(); pins(); px = A.frozen()[1]; t0 = time.time(); P, L, C = letters(px); print(f'selection: {C}; {time.time() - t0:.0f} s', flush=True)
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); R = []
    for l in L:
        V = P.sv[l['w']]; st = px.norm_stats(D_, [l['n']], {})[0]; iqr = st[1]; k = l['k']
        nf = [site_feats(V, p, k, 8., iqr) for p in l['near']]; s = surface(np.mean([f[0] for f in nf], 0)); nf = [site_feats(V, p, k, s, iqr) for p in l['near']]; lf = site_feats(V, l['own'], k, s, iqr)
        nm_ = lambda q: np.mean([f[q] for f in nf], 0); dprof = (lf[0] - nm_(0)) / iqr; zs = [z for z in range(17) if abs(z - s) <= 1.5] or [int(round(s))]
        tex = np.log(lf[1].sum(1) / nm_(1).sum(1)); grp = [[z for z in range(17) if z < s - 1.5], zs, [z for z in range(17) if z > s + 1.5]]
        tg = np.array([[np.log(lf[1][b, g].sum() / nm_(1)[b, g].sum()) if g else np.nan for g in grp] for b in range(3)])
        b = float((at(V, l['own'], k).mean() - at(V, l['D'], k).mean()) / iqr) if l['D'] is not None else np.nan
        R.append(dict(B=b, DEPTH_AT=float(dprof[zs].mean() - dprof.mean()), TEX_FINE=tex[0], TEX_MID=tex[1], TEX_COARSE=tex[2], WIDTH=width(k), EDGE=lf[2] - nm_(2), COHER=lf[3] - nm_(3), CRACK=lf[4] - nm_(4), surf=s, dprof=dprof, tg=tg))
    os.makedirs(a.out, exist_ok=True); f = f'{a.out}/EF_PROPS.npz'
    np.savez(f + '.tmp.npz', X=np.array([[r[p] for p in PROPS] for r in R]), props=np.array(PROPS), surf=[r['surf'] for r in R], dprof=np.array([r['dprof'] for r in R]), tg=np.array([r['tg'] for r in R]),
             w=[l['w'] for l in L], name=np.array([l['n'] for l in L]), place=np.array([l['place'] for l in L]), scroll=np.array([l['scroll'] for l in L]), j=[l['j'] for l in L], item=[l['item'] for l in L],
             own=[l['own'] for l in L], near=np.array([(l['near'] + [(-1, -1)] * 3)[:3] for l in L]), D=np.array([l['D'] if l['D'] is not None else (-1, -1) for l in L]),
             K=np.array([np.packbits(l['k']) for l in L], dtype=object), kshape=np.array([l['k'].shape for l in L]), meta=json.dumps(dict(code=md5f(os.path.abspath(__file__)), sel=C, sec=time.time() - t0)), allow_pickle=True)
    os.replace(f + '.tmp.npz', f); X = np.array([[r[p] for p in PROPS] for r in R])
    print(f'{len(R)} letters, {len(set(l["place"] for l in L))} places ({dict(zip(*np.unique([l["scroll"] for l in L], return_counts=True)))}); with a 0A paint item {sum(l["item"] >= 0 for l in L)}; '
          f'property medians: ' + ', '.join(f'{p} {np.nanmedian(X[:, i]):+.3f}' for i, p in enumerate(PROPS)) + f'; correlations |r| max {np.nanmax(np.abs(np.triu(np.ma.corrcoef(np.ma.masked_invalid(X).T).filled(0), 1))):.2f}', flush=True)
    print(f'saved {f} md5 {md5f(f)} (no reader, no score); {time.time() - t0:.0f} s; peak {YC.foot()}', flush=True)
def load_props(a):
    z = np.load(f'{a.out}/EF_PROPS.npz', allow_pickle=True); json.loads(str(z['meta']))['code'] == md5f(os.path.abspath(__file__)) or stop('EF_PROPS saved by other code')
    K = [np.unpackbits(np.asarray(b, np.uint8))[:int(np.prod(s))].reshape(s).astype(bool) for b, s in zip(z['K'], z['kshape'])]; return z, K
# ---------------------------------------------------------------- (i) INTACT, one untouched mode-W pass per window and reader
def wpass(px, m, P, w, st, torch):
    V = np.asarray(P.sv[w]); X5 = FI.prep(V, st); S = FI.stats(m, X5); G = FI.stem_map(m, X5, S); del X5; mp = px.smooth(FI.body_tiled(m, G)); sb = np.sort(mp[px.allow_of(P.t[w], P.pap[w])]); return V, S, G, mp, sb
def score(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_EFREE.txt'); filed(); px, a2, torch = frozen(); pins(); P = cg5.Pack(PACK, 0, 'train'); z, K = load_props(a); n = len(K); nms, load = readers(px, a2, torch)
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); os.makedirs(a.out, exist_ok=True)
    for nm in nms:
        f = f'{a.out}/EF_SCORE__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        m = load(nm); X = np.full((n, 4), np.nan); t = time.time()
        for w in sorted(set(z['w'].tolist())):
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = wpass(px, m, P, w, st, torch); del G
            for q in np.flatnonzero(z['w'] == w):
                X[q, 0] = px.rank_in(sb, at(mp, tuple(z['own'][q]), K[q])).mean()
                for u, p in enumerate(z['near'][q]):
                    if p[0] >= 0: X[q, 1 + u] = px.rank_in(sb, at(mp, tuple(p), K[q])).mean()
        np.savez(f + '.tmp.npz', X=X, meta=json.dumps(dict(reader=nm, code=md5f(os.path.abspath(__file__)), props=md5f(f'{a.out}/EF_PROPS.npz'), sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {n} letters, {time.time() - t:.0f} s (scores not printed)', flush=True)
# ---------------------------------------------------------------- (ii) input gradients
def grad_at(m, V, st, S, sb, p, k, torch):
    """d (mean over the outline of the rank of the smoothed map, first order) / d (input grey levels), on a crop of the outline's box + MARG px.
    The window's statistics S are fixed (mode W); the rank's slope is the blank reference's density at each px's value (Gaussian kernel, bw .01)."""
    import torch.nn.functional as F
    H = V.shape[1]; y0, x0 = max(0, p[0] - MARG), max(0, p[1] - MARG); y1, x1 = min(H, p[0] + k.shape[0] + MARG), min(H, p[1] + k.shape[1] + MARG)
    y1 = min(H, y0 + -(-(y1 - y0) // 32) * 32); y0 = y1 - -(-(y1 - y0) // 32) * 32 if (y1 - y0) % 32 else y0; x1 = min(H, x0 + -(-(x1 - x0) // 32) * 32); x0 = x1 - -(-(x1 - x0) // 32) * 32 if (x1 - x0) % 32 else x0   # U-Net body: sides x 32
    Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k
    raw = torch.tensor(np.asarray(V[:, y0:y1, x0:x1], np.float32), requires_grad=True); x = ((raw - st[0]) / st[1])[None, None]; f = m.stem.features
    h = F.leaky_relu(FI._in(f[3](F.leaky_relu(FI._in(f[0](x), *S[0], f[1]), .01)), *S[1], f[4]), .01); wt = torch.softmax(m.stem.attention_logits(h).float(), 2); g = torch.cat([(h * wt).sum(2), h.amax(2)], 1)
    mp = torch.sigmoid(m.body(g))[0]; r = int(np.ceil(4 * 1.5)); ker = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * 1.5 ** 2)); ker = torch.tensor(ker / ker.sum(), dtype=torch.float32)
    sm = F.conv2d(F.pad(mp[None, None], (r, r, r, r), mode='reflect'), ker.view(1, 1, 1, -1)); sm = F.conv2d(sm, ker.view(1, 1, -1, 1))[0, 0]       # = cv2.GaussianBlur(sigma 1.5) away from the crop's edge
    Kt = torch.from_numpy(Kc); v = sm[Kt].detach().numpy(); sbs = sb[np.linspace(0, len(sb) - 1, 20000).astype(int)]; dens = np.exp(-((v[:, None] - sbs[None]) / .01) ** 2 / 2).mean(1) / (.01 * np.sqrt(2 * np.pi))
    (sm[Kt] * torch.from_numpy(dens.astype(np.float32))).mean().backward(); return raw.grad.numpy().astype(np.float64), Kc, (y0, x0), float(np.mean(v))
def gsum(G, Kc, s):
    """energy fractions: by layer relative to the surface (-8..+8), by band, by region; and per-layer sums over the stroke (signed)"""
    E = G ** 2; tot = E.sum(); rel = np.zeros(17)
    for z in range(17):
        q = z - int(round(s)) + 8
        if 0 <= q < 17: rel[q] += E[z].sum()
    g1 = np.stack([cv2.GaussianBlur(x.astype(np.float32), (0, 0), S63) for x in G]); g2 = np.stack([cv2.GaussianBlur(x.astype(np.float32), (0, 0), S25) for x in G]); band = np.array([((G - g1) ** 2).sum(), ((g1 - g2) ** 2).sum(), (g2 ** 2).sum()])
    din = cv2.distanceTransform(Kc.astype(np.uint8), cv2.DIST_L2, 3); dout = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, 3); reg = [Kc & (din > 2), (Kc & (din <= 2)) | (~Kc & (dout <= 2)), ~Kc & (dout > 2) & (dout <= 20), ~Kc & (dout > 20)]
    return rel / tot, band / band.sum(), np.array([E[:, r].sum() for r in reg]) / tot, G[:, Kc].sum(1), tot
def mv(d, k):
    o = np.zeros_like(d); n = len(d)
    if k == 0: return d.copy()
    if abs(k) < n: o[max(k, 0):n + min(k, 0)] = d[max(-k, 0):n - max(k, 0)]
    return o
def paint_of(Q, i, iqr, scroll, Kt):
    """the 0A painted item i (rendered, /128) on its 160 tile, scaled as gate4 arm S does at the scroll's mean strength t (V2): e * t / level, level = mean over
    the stroke of (unit depth weights @ e) / iqr; -> the tile's (17, 160, 160) paint, before the depth shift"""
    a = 128 * (i // 128); y = np.load(f'{INK0A}/A3_0A/D_A3_0A_{a:05d}.npz'); x = y['d'][:, y['off'][i - a]:y['off'][i - a + 1]] / 128.
    M = Q[1]; e = np.zeros((17, 160, 160)); e[:, M] = x; lvl = float((Q[0] @ e[:, Kt]).mean() / iqr); t = json.load(open(f'{TE}/dials/V2.json'))['S'][scroll]['t']; return e * np.clip(t / max(lvl, 1e-2), 0, 12)
def grad(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_EFREE.txt'); filed(); px, a2, torch = frozen(); pins(); P = cg5.Pack(PACK, 0, 'train'); z, K = load_props(a); nms, load = readers(px, a2, torch)
    import items3, diag_ct as Q1; q0 = Q1.lean(np.load(f'{os.environ["LE_DIALS"]}/unit.npy'))[0]; I = np.load(f'{INK0A}/ITEMS3_0A.npz')['items']; LW = json.load(open(f'{INK0A}/LAWS.json'))['depth']
    ok = np.flatnonzero((z['item'] >= 0) & (z['near'][:, 0, 0] >= 0)); pl = z['place'][ok]; rng = np.random.default_rng(SEED); order = []
    byp = {p: list(rng.permutation(ok[pl == p])) for p in sorted(set(pl))}
    while len(order) < min(N2, len(ok)):
        for p in sorted(byp):
            if byp[p] and len(order) < N2: order.append(byp[p].pop(0))
    sub = np.array(sorted(order)); D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    kl = {sc: np.bincount(np.array([int(np.floor(LW[f'1 {sc}']['c'] + r.uniform(-LW[f'1 {sc}']['a'], LW[f'1 {sc}']['a']) + r.random())) for r in [np.random.default_rng([8812, u]) for u in range(2000)]]) + 9, minlength=19) / 2000 for sc in ('PHerc0139', 'PHerc0814')}
    for nm in nms:
        f = f'{a.out}/EF_GRAD__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        m = load(nm); OUT = {k_: [] for k_ in ('rel', 'band', 'reg', 'kz', 'tot', 'proj', 'v')}; t = time.time()
        for w in sorted(set(z['w'][sub].tolist())):
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = wpass(px, m, P, w, st, torch); del G, mp
            for q in sub[z['w'][sub] == w]:
                k = K[q]; s = float(z['surf'][q]); sc = str(z['scroll'][q]); r = I[int(z['item'][q])]
                Kt, Mt = items3.masks(P, r); int(r[3]) == w or stop('paint item in another window'); e = paint_of((q0, Mt), int(z['item'][q]), st[1], sc, Kt)
                for site, p in (('L', tuple(z['own'][q])), ('N', tuple(z['near'][q][0]))):
                    Gr, Kc, (y0, x0), v = grad_at(m, V, st, S, sb, p, k, torch); rel, band, reg, kz, tot = gsum(Gr, Kc, s)
                    # projections (rank units per the input change): today's paint (the item's tile placed so its stroke's box lies on this outline's box; averaged over the
                    # paint's depth law), a smooth made-up ink (the paint's depth profile x the outline blurred at 25 px, 3.3 grey levels mean in the stroke, same law),
                    # and +1 grey level in the stroke at every layer
                    ty, tx = np.nonzero(Kt); ya, xa = p[0] - ty.min() - y0, p[1] - tx.min() - x0; pr = np.zeros(3)
                    sy0, sx0, sy1, sx1 = max(0, ya), max(0, xa), min(Gr.shape[1], ya + 160), min(Gr.shape[2], xa + 160); prof = e[:, Kt].mean(1); prof = prof / max(prof.sum(), 1e-9)
                    blob = cv2.GaussianBlur(Kc.astype(np.float32), (0, 0), S25).astype(np.float64); base = blob[None] * prof[:, None, None]; base *= 3.3 / max(base[:, Kc].mean(), 1e-9)
                    for kk, wk in enumerate(kl[sc]):
                        if wk == 0: continue
                        pr[0] += wk * float((Gr[:, sy0:sy1, sx0:sx1] * mv(e, kk - 9)[:, sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa]).sum()); pr[1] += wk * float((Gr * mv(base, kk - 9)).sum())
                    pr[2] = float(Gr[:, Kc].sum())
                    for k_, x_ in zip(('rel', 'band', 'reg', 'kz', 'tot', 'proj', 'v'), (rel, band, reg, kz, tot, pr, v)): OUT[k_].append(x_)
        np.savez(f + '.tmp.npz', sub=sub, **{k_: np.array(v_) for k_, v_ in OUT.items()}, meta=json.dumps(dict(reader=nm, code=md5f(os.path.abspath(__file__)), props=md5f(f'{a.out}/EF_PROPS.npz'), sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {len(sub)} letters x 2 sites, {time.time() - t:.0f} s', flush=True)
def dry(a):
    """made-up input only: a bare site of a 1A training window (the judge items' first), a made-up outline; the gradient against central finite differences on 6 voxels; timings"""
    px, a2, torch = frozen(); pins(); P = cg5.Pack(PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); nms, load = readers(px, a2, torch); m = load(nms[0])
    for wn in dict.fromkeys(str(x) for x in J['w']):
        w = P.names.index(wn); ok = px.allow_of(P.t[w], P.pap[w]); p = next(((y, x) for y in range(80, 880, 16) for x in range(80, 880, 16) if ok[y - 10:y + 70, x - 10:x + 70].all()), None)
        if p is not None: break
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); st = px.norm_stats(D_, [P.names[w]], {})[0]
    t = time.time(); V, S, G, mp, sb = wpass(px, m, P, w, st, torch); tw = time.time() - t; yy, xx = np.mgrid[:60, :60]; k = (np.abs(yy - 30) < 5) | (np.abs(xx - 30) < 5)   # a made-up cross
    t = time.time(); Gr, Kc, (y0, x0), v = grad_at(m, V, st, S, sb, p, k, torch); tg = time.time() - t; rel, band, reg, kz, tot = gsum(Gr, Kc, 8.)
    f0 = lambda Vx: px.rank_in(sb, at(px.smooth(FI.forward(m, Vx[:, y0:y0 + Gr.shape[1], x0:x0 + Gr.shape[2]], st, S)), (p[0] - y0, p[1] - x0), k)).mean()
    cropf = lambda Vx: px.smooth(FI.forward(m, Vx[:, y0:y0 + Gr.shape[1], x0:x0 + Gr.shape[2]], st, S))[Kc]; v0 = cropf(np.asarray(V, np.float32)); sbs = sb[np.linspace(0, len(sb) - 1, 20000).astype(int)]
    dens = np.exp(-((v0[:, None] - sbs[None]) / .01) ** 2 / 2).mean(1) / (.01 * np.sqrt(2 * np.pi)); obj = lambda Vx: float((dens * cropf(Vx)).mean())          # the same first-order objective, weights fixed
    ii = np.argsort(-np.abs(Gr).ravel())[:6]; chk = []
    for flat in ii:
        z_, y_, x_ = np.unravel_index(flat, Gr.shape); hh = .5; Vp = np.array(V, np.float32); Vm = np.array(V, np.float32); Vp[z_, y0 + y_, x0 + x_] += hh; Vm[z_, y0 + y_, x0 + x_] -= hh; chk.append(((obj(Vp) - obj(Vm)) / (2 * hh), Gr[z_, y_, x_]))
    c = np.array(chk); re_ = np.abs(c[:, 0] - c[:, 1]) / np.abs(c[:, 1]); rel_err, rel_med = float(re_.max()), float(np.median(re_))
    print(f'made-up outline at {p} on bare papyrus of {P.names[w]}; window pass {tw:.0f} s; one gradient {tg:.1f} s; crop {Gr.shape}')
    print('finite differences (+-0.5 grey levels) of the same objective vs the gradient, 6 largest voxels: ' + ', '.join(f'{fd:+.2e}/{g:+.2e}' for fd, g in c) + f'; relative error median {rel_med:.3f} (must be < .05), max {rel_err:.3f} (must be < .10; float32 forward)')
    print(f'energy by band FINE/MIDDLE/COARSE {np.round(band, 3).tolist()}; by region stroke/edge/halo/beyond {np.round(reg, 3).tolist()}; by layer (-8..+8 from 8) {np.round(rel, 3).tolist()}; footprint {YC.foot()}', flush=True)
    rel_med < .05 and rel_err < .10 or stop('the gradient check failed')
def lines(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_EFREE.txt'); import proof3d as Q
    z, K = load_props(a); Z = [np.load(f'{a.out}/EF_SCORE__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]; meta = [json.loads(str(x['meta'])) for x in Z]
    all(m_['code'] == md5f(os.path.abspath(__file__)) and m_['props'] == md5f(f'{a.out}/EF_PROPS.npz') for m_ in meta) or stop('saved by other code or on other properties')
    IN = np.stack([x['X'][:, 0] - np.nanmean(x['X'][:, 1:], 1) for x in Z]); place, scroll = z['place'], z['scroll']; P_ = sorted(set(place)); g_ = np.searchsorted(P_, place)
    def est(x, sel):
        k = np.isfinite(x).all(0) & sel; n = np.zeros((len(P_), 1)); np.add.at(n, (g_[k], 0), 1); d = np.stack([np.bincount(g_[k], weights=r[k], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x])
        return Q.est(n, {'1B': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]})
    ln = lambda e: f'{e[0]:+.3f} [{e[0] - e[1]:+.3f}, {e[0] + e[1]:+.3f}] ({e[2]:.1f} effective places)'; allk = np.ones(len(place), bool); E = est(IN, allk); ctrl = E[0] - E[1] > 0
    print(f'EDIT-FREE (i): frozen 1B RP s131-s134, mode W, one untouched pass; {len(place)} fold-0 faint letters, {len(P_)} places; INTACT = letter - mean NEAR')
    print(f'  CONTROL, INTACT all letters: {ln(E)} -> {"PASS" if ctrl else "FAIL: NO WORD"}'); [print(f'  beside, {sc}: {ln(est(IN, scroll == sc))}') for sc in sorted(set(scroll))]
    X = np.array(z['X'], float); y = IN.mean(0); ok = np.isfinite(X).all(1) & np.isfinite(IN).all(0); Xs = X.copy()
    for sc in set(scroll):
        q = (scroll == sc) & ok; Xs[q] = (X[q] - X[q].mean(0)) / np.maximum(X[q].std(0), 1e-12)
    S_ = sorted(set(scroll)); Dm = np.column_stack([(scroll == sc).astype(float) for sc in S_] + [Xs]); cnt = {p: (place == p).sum() for p in P_}; wl = np.array([1 / np.sqrt(cnt[p]) for p in place])
    def fit(rows, yv):
        W = np.sqrt(wl[rows]); b, *_ = np.linalg.lstsq(Dm[rows] * W[:, None], yv[rows] * W, rcond=None); return b[len(S_):]
    rows0 = np.flatnonzero(ok); b0 = fit(rows0, y); rng = np.random.default_rng(8813); B = []; byp = {sc: [p for p in P_ if (scroll[place == p][0] == sc)] for sc in S_}
    for _ in range(4000):
        ps = [p for sc in S_ for p in rng.choice(byp[sc], len(byp[sc]))]; rows = np.concatenate([np.flatnonzero((place == p) & ok) for p in ps]); rd = rng.integers(0, 4, 4); B.append(fit(rows, IN[rd].mean(0)))
    B = np.array(B); lv = 1 - .025 / len(PROPS); lo, hi = np.quantile(B, 1 - lv, 0), np.quantile(B, lv, 0)
    print(f'  ONE REGRESSION: INTACT (mean of the readers) ~ scroll + the {len(PROPS)} properties (standardised within scroll; letters weighted 1/sqrt(letters of their place)); {len(rows0)} letters; '
          f'places resampled within scroll and readers as seeds, 4000 draws; {lv:.2%} ends (Bonferroni over {len(PROPS)}); coefficient = INTACT per 1 SD')
    for i, pn in enumerate(PROPS):
        wd = ('TRACKS BEING SEEN' if lo[i] > 0 or hi[i] < 0 else 'NOT SHOWN TO TRACK') if ctrl else 'no word (control)'; print(f'    {pn:11s} {b0[i]:+.4f} [{lo[i]:+.4f}, {hi[i]:+.4f}] -> {wd}')
    print('  beside, never deciding: one property at a time (same weights), r with INTACT: ' + ', '.join(f'{pn} {np.corrcoef(Xs[ok, i], y[ok])[0, 1]:+.2f}' for i, pn in enumerate(PROPS)))
    tg = np.array(z['tg'], float); print('  beside: texture log-ratio letter / NEAR, mean over letters, bands (FINE, MIDDLE, COARSE) x layers (below, at, above the surface): ' + str(np.round(np.nanmean(tg, 0), 3).tolist()))
    dp = np.array(z['dprof']); print('  beside: depth profile letter - NEAR (IQR), mean by layer relative to the surface (-8..+8): ' + str(np.round(np.nanmean([np.roll(np.pad(d, 8), 8 - int(round(s)))[8:25] for d, s in zip(dp, z['surf'])], 0), 3).tolist()))
    print('  pairwise property correlations |r| > .5: ' + (', '.join(f'{PROPS[i]}-{PROPS[j]} {r:+.2f}' for i in range(len(PROPS)) for j in range(i + 1, len(PROPS)) for r in [np.corrcoef(Xs[ok, i], Xs[ok, j])[0, 1]] if abs(r) > .5) or 'none'))
    G = [f'{a.out}/EF_GRAD__T3__RP__1B__s{s}.npz' for s in (131, 132, 133, 134)]
    if all(os.path.exists(f) for f in G):
        Y = [np.load(f) for f in G]; sub = Y[0]['sub']; print(f'EDIT-FREE (ii), no word: input gradients of the rank score at {len(sub)} letters (seeded, by place) and their first NEAR site; mean over letters and readers')
        for nm_, key, lab in (('by layer relative to the surface (-8..+8)', 'rel', None), ('by band (FINE, MIDDLE, COARSE)', 'band', None), ('by region (stroke, edge band, halo 3-20 px, beyond)', 'reg', None)):
            for si, sn in ((0, 'letter'), (1, 'NEAR')): print(f'  energy share {nm_}, {sn}: {np.round(np.mean([y[key][si::2] for y in Y], (0, 1)), 3).tolist()}')
        for si, sn in ((0, 'letter'), (1, 'NEAR')): print(f'  signed gradient summed over the stroke, by layer (rank per grey level, x1e4), {sn}: {np.round(1e4 * np.mean([y["kz"][si::2] for y in Y], (0, 1)), 2).tolist()}')
        pj = np.mean([y['proj'] for y in Y], 0); sc_ = scroll[sub]
        for si, sn in ((0, 'letter'), (1, 'NEAR')):
            for sc in sorted(set(sc_)):
                q = pj[si::2][sc_ == sc]; print(f'  first-order effect at the {sn}, {sc} ({len(q)}): today\'s paint {q[:, 0].mean():+.4f}; made-up smooth ink 3.3 levels {q[:, 1].mean():+.4f}; +1 level in the stroke {q[:, 2].mean():+.4f}')
        print('  beside, measured (cited, other letters): JUDGE 0814 PAINT +.003 [-.004, +.011], STRONG (2.5x) +.003 [-.016, +.021]; the dry run\'s made-up smooth ink -.002 (se .006, s131)')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'props', 'score', 'grad', 'lines']); p.add_argument('out'); a = p.parse_args(); dict(dry=dry, props=props, score=score, grad=grad, lines=lines)[a.cmd](a)
