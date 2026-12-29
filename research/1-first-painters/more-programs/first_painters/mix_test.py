"""the painter lab mix_test.py (report-only, tag the painter lab-PC-dev3): per-crop argus3 probe features + CHO features for the label-mixture test of the faint excess.
Definitions (crops, units, b-matching, blank-v2 k 3 and its config-independent seed, argus3 features, CHO channels, folds, safety asserts) are exec'd

with its own bank component (real-index = c3all_pm), K 4 spots in its OWN window: the unit's ridge centroid lands on an allow px with |Bmap - b_unit| <= 2,
halo >= 98 % in allow, every real crop centre of the unit translated by the same shift stays in bounds with other ink <= 5 %; spots >= 48 px apart.
NO selection on the planted result (no bin / b re-check; b recorded). At each spot, three crops per real crop, at the SAME translated centres:
  spot = the untouched target crop; ink = own component planted by gen_v07dev.plant (public_variant of configs/v07_cand.json, min_allow etc. unchanged);
  twin = same footprint / weight / spot / dither seed, residual cut from teacher-BLANK papyrus of the same window with the planting estimator
  Rb = (sv - lowpass_t(sv, dl, yb, xb, 12)) x W (saved in data/cbank/c3_blank; source = seeded random position with the whole dil on blank & inner px).
"""
import sys, os
OUT = sys.argv[1]; LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
S = 'LABS/first_painters/'; BANKD = f'{S}/data/cbank/c3all_pm'; TW = f'{S}/data/cbank/c3_blank'
_p = f'{S}/code/obs_v5c.py'; _t = open(_p).read()
import hashlib as _h; assert _h.md5(_t.encode()).hexdigest() == '0dbfa4ff2882b21c1373495862b06ab1', 'obs_v5c changed'
sys.argv = ['obs_v5c.py', '--d1root', f'{S}/data/d1merged2', '--split-tag', 'the painter lab-PC-dev3', '--out', OUT, '--real-index', f'{BANKD}/INDEX.json', '--pc-only', '--blank-v2']
_k = _t.index('\nfor n in names:\n    t0 = time.time(); wd = ALLW[n]'); __file__ = _p; exec(compile(_t[:_k], _p, 'exec'))
from scipy.signal import fftconvolve
GENP, CFGP = f'{S}/code/gen_v07dev.py', f'{S}/configs/v07_cand.json'; GEN_MD5 = md5f(GENP); CFG_MD5 = md5f(CFGP)
assert CFG_MD5 == 'ff249693f0b5bfb355afe163ae39f4a7' and GEN_MD5 == '5cabe1fe1adf7d59fae50ec384acd478', (GEN_MD5, CFG_MD5)
gen = load_mod('mix_gen', GENP); GC = gen.public_variant(json.load(open(CFGP))); SIGJ = json.load(open(GC['sig'])); BK = gen.Bank(BANKD, exclude=RES); BIX = {it['name']: i for i, it in enumerate(BK.items)}
assert GC['rot_deg_sd'] == 0 and GC['letter_scale'] == 1 and GC['x_scale'] == 1 and md5f(f'{BANKD}/INDEX.json').startswith('31f3c1d6')
K, TWIN = 4, {}; _load = BK.load
def load_(i):
    u = _load(i); 
    if TWIN.get('R') is not None: u['R'] = TWIN['R']
    return u
BK.load = load_; os.makedirs(TW, exist_ok=True); TWI = []
_yy, _xx = np.mgrid[0:64, 0:64] - 31.5; _r2 = _yy ** 2 + _xx ** 2
LG = np.stack([np.sqrt(2) / LG_A * np.exp(-np.pi * _r2 / LG_A ** 2) * eval_laguerre(j, 2 * np.pi * _r2 / LG_A ** 2) for j in range(LG_N)]).reshape(LG_N, -1)
OLD = set(os.listdir(f'{S}/data/d1merged')); rows = []; STAT = {}
def st_(k, v=1): STAT[k] = STAT.get(k, 0) + v
def add(kind, vol, cy, cx, **kw):
    s = sl(cy, cx); x = vol[:, s[0], s[1]]; d = dict(kind=kind, _cy=int(cy), _cx=int(cx), cho=np.concatenate([LG @ (x[a:b].astype(np.float64).mean(0) / 255.).ravel() for a, b in BANDS]).tolist(), **kw)
    rows.append(d); a3_add(d, vol)
def elig(m):
    m = np.pad(m, 2); e = ndi.distance_transform_edt(m); return bool(m.sum() >= 150 and (m & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)).sum() >= 20)
def plant(sv, allow, bi, st, y0, x0, seed, R=None):
    _gp = gen.positions; gen.positions = lambda *a_, **k_: iter([(y0 - 1, x0 - 1)]); TWIN['R'] = R; BK.by = {s_: [] for s_ in gen.SI}; BK.by[st] = [bi]   # gen.warp pads 1 px
    try: o, _, pu, _m = gen.plant(sv, allow, BK, dict(GC, strength_mix={st: 1.0}), np.random.default_rng(seed), SIGJ, n=1)
    finally: gen.positions = _gp; TWIN['R'] = None
    return (o, pu[0]) if pu else (None, None)
def dump(final=False):
    json.dump(dict(doc=__doc__, final=final, gen_md5=GEN_MD5, config_md5=CFG_MD5, obs_v5c_md5=md5f(_p), bank_index_md5=md5f(f'{BANKD}/INDEX.json'), K=K, stat=STAT, folds=FOLD, blank_v2=BV2, match=MATCH,
                   rows=[{**{k: v for k, v in r.items() if k != '_a3'}, 'a3': r['_a3'].tolist()} for r in rows]), open(OUT + '.rows.json', 'w'))
for wi, n in enumerate(names[:LIMIT] if LIMIT else names):
    wd = ALLW[n]; t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = t.shape; sv = np.load(f'{wd}/sv.npy')
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; ink128 = t >= 128; allow = (t <= 64) & ~near & pap; rej = {k: 0 for k in ('border', 'other')}
    lab2, units = unit_table(t, pap); clab, comps = comp_label(n, H, W); units = [u for u in units if clab[u['cy'], u['cx']] > 0]
    if not units: continue
    # ---- matching maps + blank candidates: obs_v5c lines, unchanged ----
    I = sv[B_LAYERS[0]:B_LAYERS[1]].astype(np.float32).mean(0); ni = ~ink128; ii_v, ii_n = integral(I * ni), integral(ni)
    BM = np.full((H, W), np.nan, np.float32); yy, xx = np.mgrid[C:H - C + 1, C:W - C + 1]
    BM[C:H - C + 1, C:W - C + 1] = ((ii_v[yy + C, xx + C] - ii_v[yy - C, xx + C] - ii_v[yy + C, xx - C] + ii_v[yy - C, xx - C]) /
                                     np.maximum(ii_n[yy + C, xx + C] - ii_n[yy - C, xx + C] - ii_n[yy + C, xx - C] + ii_n[yy - C, xx - C], 1)); del yy, xx
    ii_b, ii_o = integral(allow), integral(ink128)
    far = ndi.distance_transform_edt(~(t > 64)) > BLANK_EDT; far[:C] = far[H - C + 1:] = far[:, :C] = far[:, W - C + 1:] = False
    cy_, cx_ = np.nonzero(far); ok = (boxmean(ii_b, cy_, cx_) >= BLANK_MIN) & (boxmean(ii_o, cy_, cx_) <= OTHER_MAX)
    bc = np.stack([cy_[ok], cx_[ok]], 1); bcb = BM[bc[:, 0], bc[:, 1]]; bused = np.zeros(len(bc), bool)
    rngb = np.random.default_rng(zlib.crc32(f'OBS|BLANK|{A.split_tag}|{n}'.encode())); MG = 72
    good = allow.copy(); good[:MG] = good[H - MG:] = False; good[:, :MG] = good[:, W - MG:] = False; bad = (~good).astype(np.float32); TWC = {}; jobs = []
    for u in units:
        st = strat(u['tmed']); it = comps[int(clab[u['cy'], u['cx']]) - 1]; kept = []
        with np.load(f'{RX_NPZ}/{it["name"]}.npz', allow_pickle=False) as z: wgt = z['weight'].astype(np.float32); dl = z['dil'] & (wgt > 0); dil = z['dil'].astype(bool); mk = z['mask']; oy, ox = int(z['y0']), int(z['x0'])
        meta = dict(st=st, seg=WJ[n]['seg'], win=n, fold=WF[n], pm=n not in OLD, unit=f'{n}|{u["k"]}', comp=it['name'], cst=it['strength'], cnpx=it['npx'], cel=elig(mk), tmed=u['tmed'])
        for ci, cy, cx, c in unit_crops(sv, lab2, u, ink128, H, W, rej):
            b = bval(sv, ink128, cy, cx); cand = np.nonzero(~bused & (np.abs(bcb - b) <= B_TOL))[0]; MATCH['real_crops'][st] += 1
            if not len(cand): MATCH['real_no_blank'][st] += 1; continue
            js = [int(x) for x in rngb.choice(cand, size=min(BLANK_K, len(cand)), replace=False)]; bused[js] = True
            add('real', sv, cy, cx, ci=ci, b=b, **meta); kept.append((ci, cy, cx, b))
            for j in js: by, bx = map(int, bc[j]); BV2['blanks'][st] += 1; add('blank', sv, by, bx, ci=ci, b=bval(sv, ink128, by, bx), **meta)
        if kept: jobs.append((u, st, it, wgt, dl, dil, oy, ox, meta, kept))
    for u, st, it, wgt, dl, dil, oy, ox, meta, kept in jobs:
        st_(f'units_{st}'); h, w = dl.shape; nm = it['name']
        if nm not in TWC:   # blank twin residual, same footprint, planting estimator
            bad_n = fftconvolve(bad, dil[::-1, ::-1].astype(np.float32), mode='valid'); vy, vx = np.nonzero(bad_n < .5); TWC[nm] = None
            if len(vy):
                i = int(np.random.default_rng(zlib.crc32(f'BT3|{nm}'.encode())).integers(len(vy))); yb, xb = int(vy[i]), int(vx[i]); assert good[yb:yb + h, xb:xb + w][dil].all()
                Rb = ((sv[:, yb:yb + h, xb:xb + w].astype(np.float32) - gen.lowpass_t(sv.astype(np.float32), dl, yb, xb, 12.0)) * wgt[None] * dl[None]).astype(np.float16); TWC[nm] = (Rb, yb, xb)
                np.savez_compressed(f'{TW}/{nm}.npz', Rb=Rb, y0b=yb, x0b=xb); TWI.append(dict(name=nm, win=n, seg=meta['seg'], strength=it['strength'], y0b=yb, x0b=xb))
        rng = np.random.default_rng(zlib.crc32(f'MIX|{n}|{u["k"]}'.encode())); zy, zx = np.nonzero(allow & (np.abs(np.nan_to_num(BM, nan=-1e9) - kept[0][3]) <= B_TOL)); spots = []
        for _ in range(3000 if len(zy) else 0):
            if len(spots) == K: break
            i = int(rng.integers(len(zy))); dy, dx = int(zy[i]) - u['cy'], int(zx[i]) - u['cx']; y0, x0 = oy + dy, ox + dx
            if y0 < 1 or x0 < 1 or y0 + h + 1 > H or x0 + w + 1 > W or any(np.hypot(dy - a, dx - b_) < 48 for a, b_ in spots): continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() < .98 or not all(inb(cy + dy, cx + dx, H, W) and ink128[sl(cy + dy, cx + dx)].mean() <= OTHER_MAX for _, cy, cx, _b in kept): continue
            spots.append((dy, dx))
        if not spots: st_(f'nospot_{st}'); continue
        st_(f'spots_{st}', len(spots))
        if TWC[nm] is None: st_(f'notwin_{st}')
        for kk, (dy, dx) in enumerate(spots):
            y0, x0 = oy + dy, ox + dx; sd = zlib.crc32(f'MIXP|{n}|{u["k"]}|{kk}'.encode()); vols = [('spot', sv, None)]; tw = TWC[nm]
            o, q = plant(sv, allow, BIX[nm], st, y0, x0, sd)
            if o is None: st_('gen_refused'); continue
            vols.append(('ink', o, q))
            if tw is not None: o2, q2 = plant(sv, allow, BIX[nm], st, y0, x0, sd, R=tw[0].astype(np.float32)); vols.append(('twin', o2, q2))
            for kd, vol, q in vols:
                for ci, cy, cx, _b in kept: add(kd, vol, cy + dy, cx + dx, ci=ci, k=kk, b=float(BM[cy + dy, cx + dx]), amp=None if q is None else float(q['amp']), dtw=None if tw is None else float(np.hypot(y0 - tw[1], x0 - tw[2])), **meta)
            a3_flush()
    a3_flush(); rss_check('window')
    if wi % 10 == 9: dump(); print(wi + 1, n, len(rows), round(time.time() - T0), 's', STAT, RSS.get('window'), flush=True)
dump(True); json.dump(dict(doc='blank twins of c3all_pm components used by code/mix_test.py: Rb = (sv - lowpass_t(sv, dil & W>0, y0b, x0b, 12)) x W on teacher-blank papyrus of the same window; seed BT3|name', bank=BANKD, bank_index_md5=md5f(f'{BANKD}/INDEX.json'), n=len(TWI), items=TWI), open(f'{TW}/INDEX.json' if not LIMIT else OUT + '.twins.json', 'w'), indent=0)
print('DONE', len(rows), STAT, round(time.time() - T0), 's', flush=True)
