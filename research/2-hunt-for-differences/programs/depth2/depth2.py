"""lab depth2 (the test rules the test rules 7b8dc370, diagnostic D2; PF0_DEPTH2.md): does E4 sit differently against the papyrus on FE3's training hosts than on real letters?
Real side: TR2 (i), lab depth's DEPTH.json 9d1731fe per-letter E4 and E3 (reused exactly, nothing recomputed).
Host side: FE3's training draws (train3arms15 ebc6a6be, mode FE3, cell 0B, seed 512, rng([ts, 8686, k, 0]), k = 0..N-1; both views a and b): at each paint site,
  E4 = lab depth depth.h_site's E4 (pinned 3a8b3d00, imported), and E3_host = TR2's surf rule (tr2.py 560c8351 letters()/select(), re-typed below and checked to reproduce TR2_LETTERS_i's
  stored NEAR sites and surf exactly on real letters) at NEAR sites beside the paint site, the paint outline treated as the letter.

One process: the painter lab's world and swap pool FIRST (replay), LAB modules imported after (the tr2-before-Mix crash of 21:51). E4 / E3_host are computed on the POOL's own host volume s.v[w]
(the volume FE3 paints into; the painter lab 02:39: the A3 kit's, not cgen5/pack's sv), with the pool's label (FE3's ok) for E4, and labelled = pack label | pool label | paint K for the NEAR search.

       depth2.py run N      (N pairs = 2N sites; the one reading -> out/DEPTH2.json)"""
import os, sys, json, time, argparse, resource, subprocess, threading, hashlib
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '2'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
LB = 'LABS/'; FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'; HERE = f'{LB}/depth2'; OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_DEPTH2.txt'
PACK, SPLIT, INKR = f'{FA}/data/cgen5/pack', f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json', 'DISK/prizes_renders/the painter lab/a3main'
CELL, SEED, SHIFT = '0B', 512, 2
FP_MAX = float(os.environ.get('DEPTH2_FP_MAX', '4.0'))      # phys footprint cap, GB (4 by the standing rule; a higher cap only on the lead's written yes, logged at start)
PIN = {f'{NX}/train3arms15.py': 'ebc6a6be7d5ffe8c0af8f39e4d5925c3', f'{NX}/train3arms11.py': 'd4d7d2b9e2077f847cca05e7dde03d25', f'{LB}/depth/depth.py': '3a8b3d00f95fc7d171421f41ea118582',
       f'{LB}/depth/out/DEPTH.json': '9d1731fe98777b3928249e9ae90ab115', f'{LB}/tratio2/tr2.py': '560c8351fdc9f525d8402448fa4b5a01', f'{LB}/tratio2/out/TR2_LETTERS_i.npz': '0c3bb45b9a317c8c8e0ad7e9ba2e49df',
       f'{LB}/efree/efree.py': '13cf7d7ad0fe0b0ab482d8674432f397', f'{LB}/tratio/tratio.py': 'decf15d2e252ca119fc9e47b863fa342'}
HELD = ('valid1667', 'LIST_300', '_h1', '_h2', 'h1_harness', 'eyeset_')
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x, code=1): print('REFUSED / STOP: ' + x, flush=True); os._exit(code)
for f_, m_ in PIN.items(): md5f(f_) == m_ or stop(f'{f_} is not {m_}')
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
def mem():
    o = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout; d = {}
    for l in o.splitlines():
        if ':' in l:
            k, v = l.split(':', 1); v = v.strip().rstrip('.')
            if v.isdigit(): d[k.strip()] = int(v)
    fi = (d.get('Pages free', 0) + d.get('Pages inactive', 0)) * 16384 / 2 ** 30
    sw = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout; u = sw.split('used = ')[1].split('M')[0]; return fi, float(u) / 1024
def footprint():
    o = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True).stdout
    for l in o.splitlines():
        if 'Footprint' in l and ('MB' in l or 'GB' in l or 'KB' in l):
            t = l.split(':')[-1].strip().split(); v = float(t[0]); u = t[1]; return v / {'KB': 2 ** 20, 'MB': 1024, 'GB': 1}[u]
    return float('nan')
SW0 = mem()[1]
def guard_loop():
    """"""
    while True:
        time.sleep(10); fi, sw = mem()
        if sw - SW0 > .5: stop(f'YIELD: swap {sw:.2f} GB > start {SW0:.2f} + .5', 3)
        if fi < 16: stop(f'YIELD: free + inactive {fi:.1f} GB < 16', 3)
        fp = footprint()
        if fp == fp and fp > FP_MAX: stop(f'footprint {fp:.2f} GB > {FP_MAX}', 3)
def no_held(names):
    bad = [n for n in names if any(h in str(n) for h in HELD)]; bad and stop(f'held-out name {bad[:3]}')
# ================================================================ stage 1: FE3's draws (the painter lab's module; no LAB module imported yet)
def draws(n):
    sys.path.insert(0, NX); import numpy as np, cv2; import train3arms15 as Q; cv2.setNumThreads(2)
    cg5, px, a2, run_ = Q.A.frozen(); Q.stem3.add(px, a2); S = json.load(open(SPLIT)); P = cg5.Pack(PACK, 0, 'train'); NI = {nm: k for k, nm in enumerate(P.names)}
    D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=PACK, split=SPLIT, ink=INKR), px, a2, CELL, SEED, S, True); seed = Q.M.ts(CELL, SEED)
    print(f'world; ts {seed}; ru_maxrss {rss():.1f} GB; footprint {footprint():.2f} GB', flush=True)
    CAP = []; F0 = Q.s4_of
    def s4w(sw, w, ty, tx, i, key):
        o = F0(sw, w, ty, tx, i, key); CAP.append((sw, w, ty, tx, i, key, o)); return o
    Q.s4_of = s4w; Q.MODE = 'FE3'; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, CELL, SEED, src, ink), ink, px, seed); R = []; chk = dict(tile_equal=0, box_equal=0, n=0); SW = None
    for k in range(n):
        CAP.clear(); Q.LOG = []; pl.duo(np.random.default_rng([seed, 8686, k, 0])); (len(CAP) == 1 and len(Q.LOG) == 1) or stop(f'draw {k}: {len(CAP)} s4 calls, {len(Q.LOG)} LOG entries')
        sw, w, ty, tx, i, key, o = CAP[0]; SW = sw; e = Q.LOG[-1]; j, dy, dx = (int(q) for q in key); name = sw.w[w]; no_held([name]); wi = NI[name]
        np.array_equal(np.asarray(sw.v[w][:, ty:ty + 160, tx:tx + 160]), np.asarray(e['B'])) or stop('LOG B is not the pool tile')
        chk['tile_equal'] += int(np.array_equal(np.asarray(P.sv[wi][:, ty:ty + 160, tx:tx + 160]), np.asarray(e['B']))); chk['box_equal'] += int(np.array_equal(np.asarray(P.lab[wi])[ty:ty + 160, tx:tx + 160], np.asarray(e['box']))); chk['n'] += 1
        for side, Kt, (s4, _) in (('a', np.asarray(sw.ink_.lab[i]) == 1, o[0]), ('b', Q._mv(np.asarray(sw.ink_.lab[j]) == 1, dy, dx, False), o[1])):
            p, kk = Q.pk_of(Kt, ty, tx)
            if p is None: continue
            pl_ = np.asarray(P.lab[wi])[ty:ty + 160, tx:tx + 160][Kt]
            R.append(dict(k=k, view=side, name=name, w=int(w), wi=int(wi), ty=ty, tx=tx, p=(int(p[0]), int(p[1])), kk=kk, s4=int(s4), packlab_ink_share=float(((pl_ > 0) & (pl_ != 255)).mean())))
        if k % 50 == 0: print(f'  draw {k}: ru_maxrss {rss():.1f} GB, footprint {footprint():.2f} GB', flush=True)
    print(f'DRAWS {n} pairs -> {len(R)} sites on {len({r["name"] for r in R})} windows; pool tile == pack CT tile {chk["tile_equal"]}/{chk["n"]}; pool label == pack label (tile) {chk["box_equal"]}/{chk["n"]}; '
          f'paint outlines over pack-labelled ink (mean share of K px) a {np.mean([r["packlab_ink_share"] for r in R if r["view"] == "a"]):.3f} b {np.mean([r["packlab_ink_share"] for r in R if r["view"] == "b"]):.3f}', flush=True)
    return SW, P, R, chk, md5f(Q.__file__), int(seed)
# ================================================================ stage 2: E4 and E3_host on the host volume (LAB modules imported now)
def stage2_imports():
    global np, cv2, DP, T2, E, Q11
    sys.path[:0] = [NX, f'{LB}/basics', f'{LB}/labelcheck', f'{LB}/depth', f'{LB}/tratio2', f'{LB}/tratio']
    import numpy as np, cv2; import depth as DP; import tr2 as T2; import train3arms11 as Q11; E = T2.E; cv2.setNumThreads(2)
def win_ctx(SW, P, r):
    """tr2.letters()'s per-window arrays on the HOST: v = the pool's volume (what FE3 paints into), lab = the pool's label (FE3's ok), pap / t from the pack (same window geometry, shape checked);
    labelled = pack label > 0 | pool label > 0 (a superset of tr2's lab > 0, disclosed) | t >= 64"""
    v = np.asarray(SW.v[r['w']]); lab = np.asarray(SW.lab[r['w']]); plab = np.asarray(P.lab[r['wi']]); pap = np.asarray(P.pap[r['wi']]).astype(bool); t = np.asarray(P.t[r['wi']])
    (lab.shape == plab.shape == pap.shape == t.shape == v.shape[1:]) or stop(f'window shapes differ {lab.shape} {plab.shape} {v.shape}')
    vz = (v == 0).mean(0).astype(np.float32); return dict(v=v, lab=lab, pap=pap, t=t, vz=vz, bad0=(plab > 0) | (lab > 0) | (t >= 64), HW=lab.shape)
def win_real(P, w):
    """tr2.letters()'s per-window arrays on a REAL window, unchanged (C1)"""
    v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); vz = (v == 0).mean(0).astype(np.float32)
    return dict(v=v, lab=lab, pap=pap, t=t, vz=vz, bad0=(lab > 0) | (t >= 64), HW=lab.shape)
def near_sites(C, K, extra=None):
    """tr2.letters()'s NEAR search, re-typed byte for byte in logic: K = the letter's (here: the paint outline's) full-window mask; bad = dilate(labelled | t >= 64 [| extra], ellipse 17) | ~pap.
    -> (near list of (a, b), k, (y0, x0)); the own-site 'empty' test is applied by the caller"""
    b0 = C['bad0'] if extra is None else (C['bad0'] | extra); bad = cv2.dilate(b0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~C['pap']; HW = C['HW']; vz = C['vz']
    g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]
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
    return near, k, (int(y0), int(x0))
def e3_of(V, near, k): return float(E.surface(np.mean([E.site_feats(V, p, k, 8., 1.)[0] for p in near], 0)))      # tr2.select's s (site_feats[0] does not depend on s or iqr)
def shifted(V, sh):
    """the volume moved sh layers deeper: V'[z] = V[clip(z - sh)] (edge layer repeated)"""
    return V[np.clip(np.arange(V.shape[0]) - sh, 0, V.shape[0] - 1)]
def selfcheck(P, limit=None):
    """CONTROL C1: the re-typed NEAR search + e3_of on TR2 (i)'s own letters must reproduce TR2_LETTERS_i's stored near sites and surf exactly"""
    z, K = T2.load_letters('i', PIN[f'{LB}/tratio2/out/TR2_LETTERS_i.npz']); n = len(K) if limit is None else limit; ok_n = ok_s = 0; cache = {}
    for q in range(n):
        w = int(z['w'][q]); C = cache.get(w) or win_real(P, w); cache = {w: C}; comp = int(P.comps[int(z['j'][q]), 1]); Kf = (C['lab'] == comp) & C['pap']
        near, k, own = near_sites(C, Kf); st = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
        ok_n += int(near == st and own == tuple(int(v) for v in z['own'][q])); ok_s += int(abs(e3_of(C['v'], near, k) - float(z['surf'][q])) < 1e-9) if near else 0
    return n, ok_n, ok_s
def host(SW, P, r):
    """one paint site on its host: E4 (depth.h_site's E4, pool label 0 = FE3's ok), NEAR sites by the TR2 rule with the paint outline as the letter, E3_host; the plants (volume moved SHIFT layers deeper)"""
    C = win_ctx(SW, P, r); k = r['kk']; p = r['p']; Kf = np.zeros(C['HW'], bool); Kf[p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]] = k
    o = dict(k=r['k'], view=r['view'], name=r['name'], place=r['place'], s4=r['s4'], K_area=int(Kf.sum()), small=bool(Kf.sum() < 100), empty=bool(C['vz'][Kf].mean() >= .01), packlab_ink_share=r['packlab_ink_share'])
    ok = C['lab'] == 0; o['E4'] = DP.h_site(Q11, C['v'], ok, p, k)[1]
    near, k2, own = near_sites(C, Kf, extra=Kf); (own == p and np.array_equal(k2, k)) or stop('outline re-crop mismatch'); o['near'] = near; o['n_near'] = len(near); o['E3h'] = e3_of(C['v'], near, k) if near else None
    if near:
        Vs = shifted(C['v'], SHIFT); o['E4_sh'] = DP.h_site(Q11, Vs, ok, p, k)[1]; o['E3h_sh'] = e3_of(Vs, near, k)
    return o
def run(n, smoke):
    print(f'guard: FP_MAX {FP_MAX} GB, swap at start {SW0:.2f} GB, free+inactive {mem()[0]:.1f} GB; nice {os.getpriority(os.PRIO_PROCESS, 0)}', flush=True)
    threading.Thread(target=guard_loop, daemon=True).start(); t0 = time.time(); SW, P, R, chk, mod, ts = draws(n)
    stage2_imports(); comp = {q['win']: q['comp'] for q in json.load(open(f'{PACK}/MANIFEST_V5.json'))['windows']}; T2.no_h1(sorted({r['name'] for r in R}))
    for r in R: r['place'] = comp[r['name']]
    nsc = 20 if smoke else None; nc, okn, oks = selfcheck(P, nsc); print(f'C1 self-check (TR2 (i) letters through the re-typed NEAR rule): {nc} letters, near+own identical {okn}, surf identical {oks}; {time.time() - t0:.0f} s', flush=True)
    H = [host(SW, P, r) for r in R]; c2 = sum(int(np.rint(h['E4'])) == h['s4'] if h['E4'] is not None else h['s4'] == -1 for h in H)
    print(f'C2 (E4 here = FE3\'s own logged s4): {c2}/{len(H)}; hosts {len(H)} sites; {time.time() - t0:.0f} s; ru_maxrss {rss():.1f} GB; footprint {footprint():.2f} GB', flush=True)
    if smoke:
        print(f'SMOKE keys {sorted(H[0])}; n_near {[h["n_near"] for h in H]}; None E4 {sum(h["E4"] is None for h in H)}, None E3h {sum(h["E3h"] is None for h in H)} (no statistic printed); code {md5f(os.path.abspath(__file__))}', flush=True); return
    os.path.exists(CHECKED) and md5f(os.path.abspath(__file__)) in open(CHECKED).read() or stop('CHECKED_EXT2_DEPTH2.txt does not name this code')
    (nc == okn == oks) or stop(f'C1 FAILED ({okn}/{oks} of {nc}): no reading'); c2 == len(H) or stop(f'C2 FAILED ({c2}/{len(H)}): no reading')
    f = f'{OUT}/DEPTH2.json'; os.path.exists(f) and stop('DEPTH2.json exists: one reading')
    json.dump(dict(code=md5f(os.path.abspath(__file__)), module=mod, ts=ts, n=n, chk=chk, c1=[nc, okn, oks], c2=c2, shift=SHIFT, hosts=H), open(f + '.tmp', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else (None if x is None else str(x))); os.replace(f + '.tmp', f)
    print(f'DEPTH2.json {md5f(f)} written; {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15'); os.makedirs(OUT, exist_ok=True); a = sys.argv[1:]
    if a[0] == 'smoke': run(3, True)
    elif a[0] == 'run': run(int(a[1]), False)
    else: stop('mode?')
