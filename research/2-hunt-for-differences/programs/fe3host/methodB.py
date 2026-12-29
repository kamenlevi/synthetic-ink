"""lab fe3host, the test rules / PREFILE_FE3HOST_A1 e747cefc section 4 (+ A2 bc548213): ONE driver for Paris4's FE3 targets per half, three ink sources on the same pipeline:
  B     = our own reader first: the painter lab's MB s511 0B anchor (01eca415, fold 0 only), read_mix's map calls unchanged (px.build_net(a2.NETS['HS']), px.norm_stats, px.smooth(px.infer(...)), CPU);
          t' = clip(round(255 * prob)) uint8 replaces the teacher EVERYWHERE (ink, faint class, bad mask). Maps are cached per window in out/p4maps/ (t' only).
  VC    = the public VC teacher (the P4 pack's t) as pseudo-ink: B-VC, beside, no word ("may be in-sample on Paris4").
  HAND  = the TRUTH: ink = the hand-label array (P4BUILD's per-window *_lab.npy, bit 0: (lab & 1) > 0; bit 1 = supervised, NOT ink), faint class and bad mask from the VC teacher. Only on P4BUILD's full-label window list (--windows).
          It is in this file so the truth goes through the identical chain; it is run only when (240)'s order allows (after the checker's check of this code; by P4BUILD or on its go).
Chain, the same for all three: components by cg5.py a749a0a0 L75 (ndi.label(binary_closing(ink, iterations=3) & ink), >= 100 px);
  tr2's letter selection (cells.py's copy: papyrus, faint = median t in bin 0 of px.CUTS, < 1 % empty, NEAR 8-64 px, D 64-160 px; place = MANIFEST comp of the P4 pack);
  SPLIT_RULE 6's guard band: a letter with any K px in its window's outer 8 px is dropped; tr2's surface (E.surface of the NEAR sites' mean profile) and l4 finiteness (tr2.measure / lrms / ell);
  then the PINNED basics.py 9ab417d2 real() and depth.py 3a8b3d00 real(), unchanged, through targets.py's adapter (load_letters / OUT / Pack answered with this half's data; no_h1 a no-op).
Halves: a half H's targets are measured on the windows of half H (SPLIT_RULE 7: cell H-bar's train half). Output: targets.py-format JSON (basics / depth per-letter lists) -> meas_targets / compare.py.

       methodB.py wltargets WINLIST.tsv OUTDIR OUT.json   (B's targets on those windows; letters touching blanked px or within 8 px dropped; window-edge 8 px rule as SPLIT_RULE 6)
       methodB.py selftest                          (fold-0 fidelity check, no Paris4)
       methodB.py map HALF                         (B maps for the half's windows; resumable)
       methodB.py targets SRC HALF OUT.json [--windows LIST.txt] [--count]     SRC in B | VC | HAND (P2, (252), the truth) | HAND1 (P1, beside) (HAND* require --windows; --count = selection count only)      CPU, nice >= 10, <= 8 threads."""
import os, sys, json, time, argparse
TH = os.environ.get('FE3HOST_THREADS', '8')
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = TH
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
LB = 'LABS/'; HERE = f'{LB}/fe3host'; OUT = f'{HERE}/out'; FA = 'LABS/first_painters/'
sys.path[:0] = [f'{LB}/depth', f'{LB}/basics', HERE]
import basics as BS
import depth as DP
import tr2 as T2
import numpy as np, cv2
from scipy import ndimage as ndi
E, cg5 = T2.E, T2.cg5
IDX = f'{LB}/p4build/P4_INDEX.json'; P4PACK = 'DISK/paris4_places/build/pack'; PT = f'{FA}/data/pod_out/mix-0b-a/out/T3__MB__0B__s511.pt'
PIN = {IDX: 'a06690308c52b2755722f2bf3a5814db', PT: '01eca415b9bcdbea412531d51db54abc', f'{FA}/code/proxy/px.py': '67bb90da11c0e5d52b5a8e9c57cb98b3', f'{FA}/code/proxy2/a2.py': '6f3058f495949a4b02887a44109d4b4f',
       f'{FA}/code/cgen4/cg5.py': 'a749a0a0a68289356a1e8add2cdbb106', f'{LB}/basics/basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', f'{LB}/depth/depth.py': '3a8b3d00f95fc7d171421f41ea118582', f'{LB}/tratio2/tr2.py': '560c8351fdc9f525d8402448fa4b5a01'}
GUARD = 8
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins(p4=True):
    for f, m in PIN.items():
        if f == IDX and not p4: continue          # P4_INDEX only for the Paris4 commands (map / targets); WINLIST and selftest do not read it
        BS.md5f(f) == m or stop(f'{f} is not {m}')
def windows(half, only=None):
    J = json.load(open(IDX)); M = {q['win']: q for q in json.load(open(f'{P4PACK}/MANIFEST_V5.json'))['windows']}; st = json.load(open(f'{P4PACK}/STORES.json'))['stores']
    W = [dict(w, comp=M[w['win']]['comp'], store=st[w['win']]) for w in J['windows'] if w['half'] == half and not w['dropped']]
    if only is not None: W = [w for w in W if w['win'] in only]
    return W
# B's reader setup uses efree.frozen() = read_mix's A.frozen() + T3.stem3.add(px, a2) + full_precision() (which registers a2.NETS['HS'])
def components(ink):
    """cg5.py a749a0a0 L75, unchanged: lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)"""
    lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); assert n < 65535; return lab.astype(np.uint16)
class View:
    """the half's windows as the pack interface tr2 / basics / depth use: names, segs, w (sample), sv, pap, t, lab, comps (window, comp id) for components >= 100 px"""
    def __init__(self, W, src):
        T0 = np.load(f'{P4PACK}/t_0.npy', mmap_mode='r'); self.names = [w['win'] for w in W]; self.segs = [w['seg'] for w in W]; self.w = [dict(sample='PHercParis4') for _ in W]; self.comp = {w['win']: w['comp'] for w in W}
        self.sv = [np.load(w['sv'], mmap_mode='r') for w in W]; self.pap = [np.unpackbits(np.load(w['pap']), axis=-1).astype(bool) for w in W]; self.t, self.lab, C = [], [], []
        if src in ('HAND', 'HAND1'): self.blank = []; self.strict = src == 'HAND'          # (252): HAND = P2 (strict, the truth); HAND1 = P1 (beside, no word)
        for i, w in enumerate(W):
            if src == 'B': t = np.load(f'{OUT}/p4maps/{w["win"]}_tprime.npy'); ink = t >= 128
            else:
                t = np.asarray(T0[int(w['store'][1])]); LB_ = np.load(w['lab']) if src in ('HAND', 'HAND1') else None; ink = ((LB_ & 1) > 0) if LB_ is not None else (t >= 128)
                if LB_ is not None: self.blank.append(self.pap[i] & ~((LB_ & 2) > 0))          # (252): unsupervised papyrus px join the bad mask like missing CT (WINLIST blank path: no NEAR / D site, 8 px ellipse; letters within 8 px dropped)
            lab = components(ink); self.t.append(t); self.lab.append(lab); cnt = np.bincount(lab.ravel())
            C += [(i, c) for c in range(1, len(cnt)) if cnt[c] >= 100]
        self.comps = np.array(C, int).reshape(-1, 2)
def letters(px, V):
    """cells.py 98dea155 letters() (tr2 560c8351's selection), copied, over the View's windows; + SPLIT_RULE 6's guard band"""
    L, C = [], dict(windows=0, components=0, small=0, not_faint=0, empty=0, no_near=0, no_d=0, guard_band=0, used=0)
    g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]
    for w, n in enumerate(V.names):
        C['windows'] += 1; v = np.asarray(V.sv[w]); lab = np.asarray(V.lab[w]); pap = V.pap[w]; t = np.asarray(V.t[w]); vz = (v == 0).mean(0).astype(np.float32); HW = lab.shape
        bad = cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~pap
        bl = getattr(V, 'blank', None); bl = None if bl is None else bl[w]
        if bl is not None: bl8 = cv2.dilate(bl.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool); bad |= bl8          # WINLIST: blanked px and 8 px around them are never a site
        for j in map(int, np.flatnonzero(V.comps[:, 0] == w)):
            C['components'] += 1; K = (lab == int(V.comps[j, 1])) & pap
            if K.sum() < 100: C['small'] += 1; continue
            tb = int(np.digitize(np.median(t[lab == int(V.comps[j, 1])]), px.CUTS))
            if tb != 0: C['not_faint'] += 1; continue
            if vz[K].mean() >= .01: C['empty'] += 1; continue
            if bl is not None and (K & bl8).any(): C['guard_band'] += 1; continue          # WINLIST: a letter touching blanked px or within 8 px of them is dropped (like the window-edge rule)
            if GUARD > 0 and (K[:GUARD].any() or K[HW[0] - GUARD:].any() or K[:, :GUARD].any() or K[:, HW[1] - GUARD:].any()): C['guard_band'] += 1; continue          # SPLIT_RULE 6 (rows / cols 0-7 and 1016-1023)
            ys, xs = np.nonzero(K); y0, x0 = ys.min(), xs.min(); k = K[y0:ys.max() + 1, x0:xs.max() + 1]
            if getattr(V, 'strict', False) and bl[max(0, y0 - 160):ys.max() + 161, max(0, x0 - 160):xs.max() + 161].any(): C['unsup_box'] = C.get('unsup_box', 0) + 1; continue          # (252) P2: the whole +-160 px search box (OFF range) must hold NO unsupervised papyrus px
            dk = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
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
            C['no_d'] += D is None; L.append(dict(w=w, n=n, place=V.comp[n], scroll='PHercParis4', j=j, k=k, own=(int(y0), int(x0)), near=near, D=D, tb=tb)); C['used'] += 1
    return L, C
def table(px, V):
    L, C = letters(px, V); S = []
    for l in L: nf = np.mean([E.site_feats(V.sv[l['w']], p, l['k'], 8., 1.)[0] for p in l['near']], 0); S.append(float(E.surface(nf)))
    z = dict(surf=np.array(S), tb=np.array([l['tb'] for l in L]), w=np.array([l['w'] for l in L]), name=np.array([l['n'] for l in L]), place=np.array([l['place'] for l in L]), scroll=np.array([l['scroll'] for l in L]),
             own=np.array([l['own'] for l in L]).reshape(-1, 2), near=np.array([(l['near'] + [(-1, -1)] * 3)[:3] for l in L]).reshape(-1, 3, 2), D=np.array([l['D'] if l['D'] is not None else (-1, -1) for l in L]).reshape(-1, 2))
    K = [l['k'] for l in L]; LPm, MED, SAT, meas, drop = T2.measure(V, z, K); rr = np.rint(z['surf'].astype(float)).astype(int); l4, _ = T2.ell(T2.lrms(LPm, rr, T2.L4, True)); z['l4'] = l4
    return z, K, C, drop
def run_targets(V, z, K, tag, d=None):
    d = d or f'{OUT}/tr2view_{tag}'; os.makedirs(d, exist_ok=True); np.savez(f'{d}/TR2_i.npz', l4=z['l4'])          # WINLIST: d = OUTDIR/tr2view (nothing of the caller's windows is written outside OUTDIR)
    T2.load_letters = lambda which, md5=None: (which == 'i' or stop('adapter: unexpected load_letters call')) and (z, K); T2.OUT = d
    T2.cg5.Pack = lambda *a, **k: V; T2.no_h1 = lambda names: (len(set(names)), 0)
    Lb, db = BS.real(); Ld, dd = DP.real(); ser = lambda x: json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else str(v))))
    return dict(basics=ser(Lb), basics_drop=db, depth=ser(Ld), depth_drop=dd)
def bmap(half):
    px, a2, torch = E.frozen(); torch.set_num_threads(int(TH)); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(PT, map_location='cpu', weights_only=True)); m.eval(); os.makedirs(f'{OUT}/p4maps', exist_ok=True)
    for w in windows(half):
        f = f'{OUT}/p4maps/{w["win"]}_tprime.npy'
        if os.path.exists(f): continue
        sv = np.load(w['sv']); pap = np.unpackbits(np.load(w['pap']), axis=-1).astype(bool); D_ = type('D', (), dict(V=staticmethod(lambda nm: sv), P=staticmethod(lambda nm: pap))); t0 = time.time()
        st = px.norm_stats(D_, [w['win']], {})[0]; prob = px.smooth(px.infer(m, sv, st, 'cpu')); tp = np.clip(np.rint(255. * np.asarray(prob, np.float64)), 0, 255).astype(np.uint8)
        np.save(f + '.tmp.npy', tp); os.replace(f + '.tmp.npy', f); print(f'{w["win"]}: map {time.time() - t0:.0f} s; share t\' >= 128 {float((tp >= 128).mean()):.4f}', flush=True)
def winlist(path):
    """WINLIST.tsv rows (tab-separated, header-free): name, place, sv.npy (17 x H x W uint8, pack spacing), pap.npy (H x W bool / uint8), blank.npy or '-' (H x W, nonzero = blanked), flip (0 / 1: reverse the 17 layers)"""
    R = []
    for ln in open(path):
        if ln.strip(): q = ln.rstrip('\n').split('\t'); R.append(dict(win=q[0], comp=q[1], sv=q[2], pap=q[3], blank=None if q[4] == '-' else q[4], flip=q[5].strip() == '1'))
    return R
def wl_arrays(w):
    sv = np.load(w['sv'], mmap_mode='r'); sv = np.ascontiguousarray(sv[::-1]) if w['flip'] else sv; pap = np.asarray(np.load(w['pap'])).astype(bool); bl = None if w['blank'] is None else np.asarray(np.load(w['blank'])) != 0
    sv.ndim == 3 and sv.shape[0] == 17 and sv.dtype == np.uint8 and pap.shape == sv.shape[1:] and (bl is None or bl.shape == pap.shape) or stop(f'{w["win"]}: shapes / dtype not 17 x H x W uint8 + H x W masks')
    return sv, pap, bl
class WLView:
    def __init__(self, W, mapdir):
        self.names = [w['win'] for w in W]; self.segs = ['-'] * len(W); self.w = [dict(sample='WINLIST') for _ in W]; self.comp = {w['win']: w['comp'] for w in W}; self.sv, self.pap, self.blank, self.t, self.lab, C = [], [], [], [], [], []
        for i, w in enumerate(W):
            sv, pap, bl = wl_arrays(w); t = np.load(f'{mapdir}/{w["win"]}_tprime.npy'); lab = components(t >= 128)
            self.sv.append(sv); self.pap.append(pap); self.blank.append(bl); self.t.append(t); self.lab.append(lab); cnt = np.bincount(lab.ravel()); C += [(i, c) for c in range(1, len(cnt)) if cnt[c] >= 100]
        self.comps = np.array(C, int).reshape(-1, 2)
def wl_map(path, outdir):
    """B maps for a WINLIST: reader output over blanked px is set to 0 before anything is kept (never saved); t' only, in OUTDIR"""
    px, a2, torch = E.frozen(); torch.set_num_threads(int(TH)); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(PT, map_location='cpu', weights_only=True)); m.eval(); os.makedirs(outdir, exist_ok=True)
    for w in winlist(path):
        f = f'{outdir}/{w["win"]}_tprime.npy'
        if os.path.exists(f): continue
        sv, pap, bl = wl_arrays(w); D_ = type('D', (), dict(V=staticmethod(lambda nm: sv), P=staticmethod(lambda nm: pap))); t0 = time.time()
        st = px.norm_stats(D_, [w['win']], {})[0]; prob = np.asarray(px.smooth(px.infer(m, np.asarray(sv), st, 'cpu')), np.float64)
        if bl is not None: prob[bl] = 0.
        tp = np.clip(np.rint(255. * prob), 0, 255).astype(np.uint8); del prob; np.save(f + '.tmp.npy', tp); os.replace(f + '.tmp.npy', f); print(f'{w["win"]}: map {time.time() - t0:.0f} s', flush=True)
def selftest():
    """fidelity on FOLD-0 data only (no Paris4 file): View-style object over cell 0B's train windows (cells.py's window rule, V2-excluded default), ink = pack t >= 128 through components(),
    GUARD = 0; methodB.letters must equal cells.letters(px, '0B') letter for letter (name, own, near, D, K, tb, place), and components() must equal the pack's lab on every window."""
    global GUARD
    import cells as CE
    px = E.A.frozen()[1]; P, Lc, _ = CE.letters(px, '0B'); names = sorted({l['n'] for l in Lc}); idx = {n: i for i, n in enumerate(P.names)}; comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}
    V = type('V', (), {})(); V.names = [n for n in P.names if n in set(names)]; V.segs = [P.segs[idx[n]] for n in V.names]; V.w = [P.w[idx[n]] for n in V.names]; V.comp = {n: comp[n] for n in V.names}
    V.sv = [P.sv[idx[n]] for n in V.names]; V.pap = [np.asarray(P.pap[idx[n]]).astype(bool) for n in V.names]; V.t = [np.asarray(P.t[idx[n]]) for n in V.names]; V.lab = [components(t >= 128) for t in V.t]
    labeq = all(np.array_equal(V.lab[i], np.asarray(P.lab[idx[n]])) for i, n in enumerate(V.names)); C = []
    for i, lab in enumerate(V.lab): cnt = np.bincount(lab.ravel()); C += [(i, c) for c in range(1, len(cnt)) if cnt[c] >= 100]
    V.comps = np.array(C, int).reshape(-1, 2); GUARD = 0; Lm, Cm = letters(px, V); print("selftest selection", Cm, flush=True)
    key = lambda l: (l['n'], l['own'], tuple(map(tuple, l['near'])), tuple(l['D']) if l['D'] is not None else None, l['k'].tobytes(), l['k'].shape, l['tb'], l['place'])
    eq = [key(a) == key(b) for a, b in zip(Lm, Lc)]; ok = labeq and len(Lm) == len(Lc) and all(eq)
    print(f'selftest: components() == pack lab on {len(V.names)} windows: {labeq}; letters {len(Lm)} vs cells.py {len(Lc)}, equal {sum(eq)}: {"PASS" if ok else "FAIL"}', flush=True); return ok
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('a', nargs='*'); p.add_argument('--windows'); p.add_argument('--count', action='store_true'); a = p.parse_args()
    os.getpriority(os.PRIO_PROCESS, 0) >= 10 or stop('run at nice >= 10'); pins(a.cmd in ('map', 'targets')); me = BS.md5f(os.path.abspath(__file__))
    if a.cmd == 'map': bmap(a.a[0]); sys.exit(0)
    if a.cmd == 'selftest': sys.exit(0 if selftest() else 2)
    if a.cmd == 'wlmap': wl_map(a.a[0], a.a[1]); sys.exit(0)
    if a.cmd == 'wltargets':
        W = winlist(a.a[0]); px = E.A.frozen()[1]; t0 = time.time(); V = WLView(W, a.a[1]); z, K, C, drop = table(px, V); nb32 = [int(sum(1 for c in np.unique(V.lab[i][cv2.dilate(V.blank[i].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))).astype(bool)]) if c > 0)) if V.blank[i] is not None else 0 for i in range(len(W))]
        print(f'WINLIST B, beside (the checker cond. 5): B components (t\' >= 128, cg5 rule) within 32 px of blanked px: {sum(nb32)} in all, per window {dict(zip(V.names, nb32))}', flush=True)
        print(f'WINLIST B: {len(W)} windows; selection {C}; l4 finite {int(np.isfinite(z["l4"]).sum())} / {len(K)}; drops {drop}', flush=True)
        R = run_targets(V, z, K, None, f'{a.a[1]}/tr2view'); out = a.a[2]; json.dump(dict(code=me, src='B', winlist=a.a[0], winlist_md5=BS.md5f(a.a[0]), windows=[w['win'] for w in W], selection=C, **R), open(out, 'w'))
        print(f'{out} {BS.md5f(out)}; basics {len(R["basics"])} letters; {time.time() - t0:.0f} s', flush=True); sys.exit(0)
    src, half, out = a.a; src in ('B', 'VC', 'HAND', 'HAND1') or stop('SRC is B, VC, HAND or HAND1'); (src not in ('HAND', 'HAND1') or a.windows) or stop('HAND needs --windows (the (252) list)')
    only = set(open(a.windows).read().split()) if a.windows else None; W = windows(half, only)
    if src == 'B': missing = [w['win'] for w in W if not os.path.exists(f'{OUT}/p4maps/{w["win"]}_tprime.npy')]; missing and stop(f'{len(missing)} B maps missing: run map {half} first')
    if a.count:          # (252): coverage count only, filed before the run: letters() selection, no measurement, no target
        px = E.A.frozen()[1]; V = View(W, src); L, C = letters(px, V); P_ = {}; [P_.__setitem__(l['place'], P_.get(l['place'], 0) + 1) for l in L]
        json.dump(dict(code=me, src=src, half=half, windows=[w['win'] for w in W], selection=C, letters=len(L), places=len(P_), letters_per_place=P_), open(out, 'w')); print(f'COUNT {src} {half}: {len(W)} windows; selection {C}; kept letters {len(L)}; places {len(P_)}; {out} {BS.md5f(out)}', flush=True); sys.exit(0)
    px = E.A.frozen()[1]; t0 = time.time(); V = View(W, src); z, K, C, drop = table(px, V); print(f'{src} {half}: {len(W)} windows; selection {C}; l4 finite {int(np.isfinite(z["l4"]).sum())} / {len(K)}; drops {drop}; {time.time() - t0:.0f} s', flush=True)
    R = run_targets(V, z, K, f'p4_{src}_{half}'); json.dump(dict(code=me, src=src, half=half, windows=[w['win'] for w in W], selection=C, **R), open(out, 'w'))
    print(f'{out} {BS.md5f(out)}; basics {len(R["basics"])} letters, {len({o["place"] for o in R["basics"]})} places; {time.time() - t0:.0f} s', flush=True)
