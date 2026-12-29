"""CHECKER chk_twin_r5.py (fresh context, report-only, the painter lab-PC-dev3): blank-twin claim on the round-5 family (gen_9a29850a + v06_rep_fixop + bank c3all).
Definitions exec'd from obs_v5d.py up to its per-window loop. Own seeds (CHK|...). K 3 spots per unit; per spot k an OWN far blank source (good px, random) and a
NEAR blank source (16-24 px from the spot: background matched, fine texture still different). Kinds: real, blank (b-matched), spot (untouched target), ink, twin (far),
"""
import sys, os
OUT = sys.argv[1]; LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
S = 'LABS/first_painters/'; BANKD = f'{S}/data/cbank/c3all'; TW = f'{S}/data/cbank/c3all_blank_chk'; _p = f'{S}/code/obs_v5d.py'; _t = open(_p).read()
import hashlib as _h; assert _h.md5(_t.encode()).hexdigest() == 'e3731f335b96fb789e9128b325cf590d'
sys.argv = ['obs_v5d.py', '--d1root', f'{S}/data/d1merged', '--split-tag', 'the painter lab-PC-dev3', '--out', OUT, '--real-index', f'{BANKD}/INDEX.json', '--pc-only', '--blank-v2']
_k = _t.index('\nfor n in names:\n    t0 = time.time(); wd = ALLW[n]'); __file__ = _p; exec(compile(_t[:_k], _p, 'exec'))
from scipy.signal import fftconvolve
GENP, CFGP = f'{S}/code/frozen/gen_9a29850a.py', f'{S}/configs/v06_rep_fixop.json'
assert md5f(GENP) == '9a29850afaddb4a163de1b47b2fc0124' and md5f(f'{BANKD}/INDEX.json') == '73550622328a2865edace6529b1e207d'
gen = load_mod('chk_gen', GENP); SH = json.load(open(CFGP)); assert gen.cfg_md5(SH) == '0a8d29c89cPLACE_B38efe757011deb516e9'
GC = gen.public_variant(SH); SIGJ = json.load(open(GC['sig'])); BK = gen.Bank(BANKD, exclude=RES); BIX = {it['name']: i for i, it in enumerate(BK.items)}
K = 3; CUR = {}; _load = BK.load
def load_(i):
    u = _load(i)
    if CUR.get('R') is not None: u['R'] = CUR['R']
    return u
BK.load = load_; os.makedirs(TW, exist_ok=True); rows = []; STAT = {}; TWI = []
def st_(k, v=1): STAT[k] = STAT.get(k, 0) + v
def plant(sv, allow, nm, st, y0, x0, seed, R=None):
    gp = gen.positions; gen.positions = lambda *a, **k: iter([(y0 - 1, x0 - 1)]); CUR['R'] = R; BK.by = {s: [] for s in gen.SI}; BK.by[st] = [BIX[nm]]
    try: o, _, pu, _m = gen.plant(sv, allow, BK, dict(GC, strength_mix={st: 1.0}), np.random.default_rng(seed), SIGJ, n=1)
    finally: gen.positions = gp; CUR['R'] = None
    if not pu: return None, None
    ch = (o != sv).any(0); h, w = pu[0]['h'], pu[0]['w']; bb = np.zeros_like(ch); bb[y0 - 1:y0 - 1 + h, x0 - 1:x0 - 1 + w] = 1; assert not (ch & ~bb).any(), 'change outside the box'
    return o, pu[0]
def add(kind, vol, cy, cx, T, **kw):
    s = sl(cy, cx); d = dict(kind=kind, _cy=int(cy), _cx=int(cx), f64=float((T['t'][s] > 64).mean()), f128=float((T['t'][s] >= 128).mean()), edt=float(T['edt'][cy, cx]), nopap=float((~T['pap'][s]).mean()),
                             bb=float(vol[6:22, s[0], s[1]].mean()), **kw); rows.append(d); a3_add(d, vol)
def dump(final=False):
    json.dump(dict(doc=__doc__, final=final, stat=STAT, folds=FOLD, match=MATCH, K=K, md5=dict(gen=md5f(GENP), cfg=md5f(CFGP), judge=md5f(_p)), rows=[{**{k: v for k, v in r.items() if k != '_a3'}, 'a3': r['_a3'].tolist()} for r in rows if '_a3' in r]), open(OUT, 'w'))
for wi, n in enumerate(names[:LIMIT] if LIMIT else names):
    wd = ALLW[n]; t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = t.shape; sv = np.load(f'{wd}/sv.npy'); svf = sv.astype(np.float32)
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; ink128 = t >= 128; allow = (t <= 64) & ~near & pap; rej = {k: 0 for k in ('border', 'other')}
    lab2, units = unit_table(t, pap); clab, comps = comp_label(n, H, W); units = [u for u in units if clab[u['cy'], u['cx']] > 0]
    if not units: continue
    T = dict(t=t, pap=pap, edt=ndi.distance_transform_edt(~(t > 64)))
    I = sv[6:22].astype(np.float32).mean(0); ni = ~ink128; BM = np.full((H, W), np.nan, np.float32)
    v_, n_ = integral(I * ni), integral(ni); Y, X = np.mgrid[C:H - C + 1, C:W - C + 1]; BM[C:H - C + 1, C:W - C + 1] = boxmean(v_, Y, X) / np.maximum(boxmean(n_, Y, X), 1e-6)
    ia, io = integral(allow), integral(ink128); far = T['edt'] > BLANK_EDT; far[:C] = far[H - C + 1:] = far[:, :C] = far[:, W - C + 1:] = False
    cy_, cx_ = np.nonzero(far); ok = (boxmean(ia, cy_, cx_) >= BLANK_MIN) & (boxmean(io, cy_, cx_) <= OTHER_MAX); bc = np.stack([cy_[ok], cx_[ok]], 1); bcb = BM[bc[:, 0], bc[:, 1]]; bused = np.zeros(len(bc), bool)
    rb_ = np.random.default_rng(zlib.crc32(f'CHK|BLANK|{n}'.encode())); good = allow.copy(); MG = 72; good[:MG] = good[H - MG:] = False; good[:, :MG] = good[:, W - MG:] = False; bad = (~good).astype(np.float32)
    for u in units:
        st = strat(u['tmed']); it = comps[int(clab[u['cy'], u['cx']]) - 1]; nm = it['name']; kept = []
        with np.load(f'{RX_NPZ}/{nm}.npz') as z: wgt = z['weight'].astype(np.float32); dl = z['dil'] & (wgt > 0); dil = z['dil'].astype(bool); oy, ox = int(z['y0']), int(z['x0'])
        meta = dict(st=st, seg=WJ[n]['seg'], win=n, fold=WF[n], unit=f'{n}|{u["k"]}', comp=nm)
        for ci, cy, cx, c in unit_crops(sv, lab2, u, ink128, H, W, rej):
            b = bval(sv, ink128, cy, cx); cand = np.nonzero(~bused & (np.abs(bcb - b) <= B_TOL))[0]; MATCH['real_crops'][st] += 1
            if not len(cand): MATCH['real_no_blank'][st] += 1; continue
            js = rb_.choice(cand, size=min(3, len(cand)), replace=False); bused[js] = True; kept.append((ci, cy, cx, b)); add('real', sv, cy, cx, T, ci=ci, b=b, **meta)
            for j in js: by, bx = map(int, bc[j]); add('blank', sv, by, bx, T, ci=ci, b=float(BM[by, bx]), **meta)
        if not kept: continue
        st_(f'units_{st}'); h, w = dl.shape; rng = np.random.default_rng(zlib.crc32(f'CHK|{n}|{u["k"]}'.encode())); zy, zx = np.nonzero(allow & (np.abs(np.nan_to_num(BM, nan=-1e9) - kept[0][3]) <= B_TOL)); spots = []
        for _ in range(3000 if len(zy) else 0):
            if len(spots) == K: break
            i = int(rng.integers(len(zy))); dy, dx = int(zy[i]) - u['cy'], int(zx[i]) - u['cx']; y0, x0 = oy + dy, ox + dx
            if y0 < 1 or x0 < 1 or y0 + h + 1 > H or x0 + w + 1 > W or any(np.hypot(dy - a, dx - b_) < 48 for a, b_ in spots): continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() < .98 or not all(inb(cy + dy, cx + dx, H, W) and ink128[sl(cy + dy, cx + dx)].mean() <= OTHER_MAX for _, cy, cx, _b in kept): continue
            spots.append((dy, dx))
        if not spots: st_(f'nospot_{st}'); continue
        bad_n = fftconvolve(bad, dil[::-1, ::-1].astype(np.float32), mode='valid'); vy, vx = np.nonzero(bad_n < .5); srcs = []; tag = f'CHKBT|{nm}'
        if len(vy): srcs = [(int(vy[i]), int(vx[i])) for i in np.random.default_rng(zlib.crc32(tag.encode())).integers(len(vy), size=K)]
        else: st_(f'nosrc_{st}')
        def cut(yb, xb): lp = gen.lowpass_t(svf, dl, yb, xb, 12.0); return ((svf[:, yb:yb + h, xb:xb + w] - lp) * wgt[None] * dl[None]).astype(np.float16).astype(np.float32), lp
        wl = (wgt * dl)[None]; sv_tw = {}
        for kk, (dy, dx) in enumerate(spots):
            y0, x0 = oy + dy, ox + dx; sd = zlib.crc32(f'CHKP|{n}|{u["k"]}|{kk}'.encode()); Bt = gen.lowpass_t(svf, dl, y0, x0, 12.0)[6:22]; arms = [('spot', sv, 0, 0, {})]
            o, q = plant(sv, allow, nm, st, y0, x0, sd)
            if o is None: st_('refused'); continue
            arms.append(('ink', o, 0, 0, dict(amp=q['amp'])))
            def mis(lp): e = lp[6:22] - Bt; return dict(dB=float((e * wl).sum() / wl.sum() / 16), rB=float(np.sqrt((e ** 2 * wl).sum() / wl.sum() / 16)))
            if srcs:
                yb, xb = srcs[kk]; Rb, lp = cut(yb, xb); sv_tw[f'Rb{kk}'] = Rb.astype(np.float16); TWI.append(dict(name=nm, k=kk, win=n, seg=meta['seg'], strength=it['strength'], y0b=yb, x0b=xb)); m_ = mis(lp)
                o2, q2 = plant(sv, allow, nm, st, y0, x0, sd, R=Rb); e0, _q = plant(sv, allow, nm, st, yb, xb, sd, R=Rb); assert dil.any() and t[yb:yb + h, xb:xb + w][dil].max() <= 64
                D = dict(m_, dist=float(np.hypot(y0 - yb, x0 - xb)), amp=q2['amp'], srcb=float(svf[6:22, yb:yb + h, xb:xb + w][:, dl].mean()), tgtb=float(svf[6:22, y0:y0 + h, x0:x0 + w][:, dl].mean()), edt_src=float(T['edt'][yb:yb + h, xb:xb + w][dl].min()), edt_tgt=float(T['edt'][y0:y0 + h, x0:x0 + w][dl].min()))
                arms.append(('twin', o2, 0, 0, D))
                if e0 is not None:
                    D0 = dict(D, rms0=float(np.sqrt(((e0[:, yb:yb + h, xb:xb + w].astype(np.float32) - svf[:, yb:yb + h, xb:xb + w])[:, dl] ** 2).mean()))); arms += [('twin0', e0, yb - y0, xb - x0, D0), ('twinsrc', sv, yb - y0, xb - x0, D0)]
            for _ in range(60):
                r_, a_ = rng.uniform(16, 24), rng.uniform(0, 2 * np.pi); yn, xn = int(round(y0 + r_ * np.sin(a_))), int(round(x0 + r_ * np.cos(a_)))
                if yn < 0 or xn < 0 or yn + h > H or xn + w > W or not allow[yn:yn + h, xn:xn + w][dl].all(): continue
                Rn, lp = cut(yn, xn); o3, q3 = plant(sv, allow, nm, st, y0, x0, sd, R=Rn); arms.append(('near', o3, 0, 0, dict(mis(lp), dist=r_, amp=q3['amp']))); break
            else: st_(f'nonear_{st}')
            for kd, vol, ay, ax, ex in arms:
                for ci, cy, cx, _b in kept:
                    Y_, X_ = cy + dy + ay, cx + dx + ax
                    if inb(Y_, X_, H, W): add(kd, vol, Y_, X_, T, ci=ci, k=kk, b=float(BM[Y_, X_]), **ex, **meta)
            a3_flush()
        if sv_tw: np.savez_compressed(f'{TW}/{nm}.npz', **sv_tw)
    a3_flush(); rss_check('window')
    if wi % 10 == 9: dump(); print(wi + 1, n, len(rows), round(time.time() - T0), 's', STAT, RSS.get('window'), flush=True)
dump(True); json.dump(dict(doc='checker blank twins of c3all components: Rb_k = (sv - gen_9a29850a.lowpass_t(sv, dil & W>0, 12)) x W, 3 random teacher-blank sources each; seed CHKBT|name', bank=BANKD, bank_index_md5=md5f(f'{BANKD}/INDEX.json'), n=len(TWI), items=TWI), open(f'{TW}/INDEX.json' if not LIMIT else OUT + '.twins.json', 'w'), indent=0)
print('DONE', len(rows), STAT, MATCH, round(time.time() - T0), 's', flush=True)
