"""the painter lab mix_twin0.py (report-only, the painter lab-PC-dev3): control for mix_test.py's blank twins: each c3_blank twin planted back at its OWN source position
(zero distance; kind twin0) and the same source position untouched (kind twinsrc), crops at the unit's real crop offsets. Setup text exec'd from mix_test.py.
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
_D = json.load(open(f'{S}/data/obs_dev/mix_dev3.rows.json'))['rows']; UT = {}
for r in _D:
    if r['kind'] == 'real': UT.setdefault(r['unit'], []).append(r)
placed = {r['unit'] for r in _D if r['kind'] == 'twin'}; RM = []
byw = {}
for q in sorted(placed): byw.setdefault(UT[q][0]['win'], []).append(UT[q])
for n in sorted(byw):
    wd = ALLW[n]; t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = t.shape; sv = np.load(f'{wd}/sv.npy')
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; allow = (t <= 64) & ~near & pap
    for cr in byw[n]:
        nm = cr[0]['comp']; z = np.load(f'{TW}/{nm}.npz'); yb, xb, Rb = int(z['y0b']), int(z['x0b']), z['Rb'].astype(np.float32); c = np.load(f'{BK.dir}/{nm}.npz'); oy, ox = int(c['y0']), int(c['x0'])
        cs = [(r, r['_cy'] - oy + yb, r['_cx'] - ox + xb) for r in cr]; cs = [q for q in cs if inb(q[1], q[2], H, W)]
        if not cs: st_('oob'); continue
        o, q = plant(sv, allow, BIX[nm], cr[0]['st'], yb, xb, zlib.crc32(f'T0|{nm}'.encode()), R=Rb)
        if o is None: st_('refused'); continue
        m = c['dil'] & (c['weight'] > 0); hh, ww = m.shape; df = (o[:, yb:yb + hh, xb:xb + ww].astype(np.float32) - sv[:, yb:yb + hh, xb:xb + ww])[:, m]; RM.append(float(np.sqrt((df ** 2).mean())))
        for r, cy, cx in cs:
            meta = {k_: r[k_] for k_ in ('st', 'seg', 'win', 'fold', 'pm', 'unit', 'comp', 'cst', 'cel', 'ci', 'tmed')}
            add('twin0', o, cy, cx, **meta); add('twinsrc', sv, cy, cx, **meta)
    a3_flush()
print('zero-distance twin halo rms median / max', np.median(RM), max(RM), STAT); dump(True)
