"""VERSION 2 (the lead asked for more letters): LETTER windows need >= 30 % papyrus instead of 60 %; BLANK windows still >= 60 %. Nothing else changed.
v5.1 fresh held-out windows: candidates = TUNERS's 704 never-used surface-clean TRAIN windows minus its 160; labels = local 1/8 previews of the public teacher maps; geometry and labels only, no CT, no network.
Shares are the larger of both directions (touch), < 1 %: against v5's 292 windows, all 240 D1 windows (v4.1's ground and split B2 included), TUNERS's fresh TEST windows; and the window's share in DEV / TEST / reserve segments.
LETTER windows hold >= 1 unit. BLANK windows hold none and have < .1 % label pixels >= 128: ground for check A only; 60 are drawn by seeded hash, at most 1 per surface component and 6 per segment."""
import sys, json, collections, os, hashlib, io, contextlib
FS = 'LABS/first_painters/'; FG = 'LABS/TUNERS'; sys.path[:0] = [f'{FS}/code/proxy3']; sys.argv = sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()): import fdata as f
sys.path.insert(0, f'{FG}/code')
import numpy as np, cv2
with contextlib.redirect_stdout(io.StringIO()): from common import unit_table, strat, BINS, RES, DEVSEGS, SPL
D = f'{FG}/data'; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); SS = json.load(open(f'{D}/SPLIT_SURF.json')); key = lambda w: (w['sample'], w['seg'], w['y0'], w['x0'])
V = {key(w) for w in json.load(open(f'{D}/PROXY_WINDOWS_V2.json'))['windows']}; left = [tuple(x) for x in SS['fresh'] if tuple(x) not in V]; L = f.leak()
FO = json.load(open(f'{FS}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json')); v5 = [key(i) for i in FO['window_info'].values()]; test = [key(w) for w in json.load(open(f'{D}/FRESH_SPLIT_14A.json'))['windows'] if w['part'] == 'TEST']
W240 = json.load(open(f'{FS}/data/cgen4/pack_v1/MANIFEST.json')); W240 = [key(w) if 'sample' in w else w for w in (W240['windows'] if isinstance(W240, dict) and 'windows' in W240 else [])]
B2 = SS['B2']; D1 = [n for n in SS['window'] if '0841' not in n]; blank = []; out = []; no = collections.Counter()
for x in left:
    sc, s, y, xx = x
    if SPL.get(s) != 'TRAIN' or s in RES or s in DEVSEGS: no['segment role'] += 1; continue
    a = dict(v5=f.touch(L, x, v5), TEST=f.touch(L, x, test), B2=f.touch(L, x, B2), D1_240=f.touch(L, x, D1)); l = L[sc[-4:]]
    hold = [q for q in l.segs if q in RES or q in DEVSEGS or SPL.get(q) != 'TRAIN']; a['DEV_TEST_reserve_segments'] = float(l.share((s, y, xx), hold)) if hold else 0.
    if max(a.values()) >= .01: no['shares >= 1 %'] += 1; continue
    p = f'{D}/prev/{s}.jpg'
    if not os.path.exists(p): no['no local preview'] += 1; continue
    cv = np.load(f'{D}/geom/{sc}_{s}.npz')['canvas']; t = cv2.resize(cv2.imread(p, 0), (int(cv[1]), int(cv[0])), interpolation=cv2.INTER_LINEAR); full = np.percentile([l.surf[i] for i, c in enumerate(l.cells) if l.segs[c[0]] == s], 99); cov = l.surf[l.id[(s, y, xx)]] / full
    w = t[y:y + 1024, xx:xx + 1024]
    if w.shape != (1024, 1024) or cov < .3: no['< 30 % papyrus'] += 1; continue
    _, U = unit_table(w, np.ones(w.shape, bool)); c = collections.Counter(strat(u['tmed']) for u in U)
    if not c:
        ok = float((w >= 128).mean()) < .001; no['no letter, blank' if ok else 'no letter, some ink'] += 1
        if ok and cov >= .6: blank.append(dict(sample=sc, seg=s, y0=y, x0=xx, cover=round(float(cov), 2), share={k: round(v, 5) for k, v in a.items()}))
        continue
    out.append(dict(sample=sc, seg=s, y0=y, x0=xx, cover=round(float(cov), 2), units={b: c.get(b, 0) for b in BINS}, share={k: round(v, 5) for k, v in a.items()}))
P = list(range(len(out)))
def fi(i):
    while P[i] != i: i = P[i]
    return i
for i, a in enumerate(out):
    for j in range(i):
        if out[j]['sample'] == a['sample'] and f.touch(L, key(a), [key(out[j])]) >= .01: P[fi(i)] = fi(j)
for i, a in enumerate(out): a['comp'] = fi(i)
import zlib
bk, seg = [], collections.Counter()
for q in sorted(blank, key=lambda q: zlib.crc32(f"V51|{key(q)}".encode())):
    if len(bk) == 60: break
    if seg[q['seg']] >= 6 or f.touch(L, key(q), [key(z) for z in bk + out]) >= .01: continue
    bk.append(q); seg[q['seg']] += 1
print('blank windows eligible', len(blank), '| drawn', len(bk), dict(collections.Counter(q['sample'] for q in bk)), 'segments', len(seg))
s = lambda Q: {b: sum(q['units'][b] for q in Q) for b in BINS}; print('candidates', len(left), '| dropped', dict(no)); print('usable windows', len(out), s(out), 'components', len({q['comp'] for q in out}), 'segments', len({q['seg'] for q in out}))
for sc in sorted({q['sample'] for q in out}): Q = [q for q in out if q['sample'] == sc]; print(' ', sc, len(Q), s(Q), 'components', len({q['comp'] for q in Q}))
ms = [q for q in out if q['units']['mid'] + q['units']['strong']]; print('with mid / strong letters', len(ms), s(ms), 'components', len({q['comp'] for q in ms})); print('max share', {k: max(q['share'][k] for q in out) for k in out[0]['share']}); cs = collections.Counter(); [cs.update({q['comp']: sum(q['units'].values())}) for q in out]; print('largest component holds', round(max(cs.values()) / sum(cs.values()), 2))
p = f'{FS}/data/cgen51/FRESH51_V2.json'; json.dump(dict(rule=__doc__, split_surf_md5=m5(f'{D}/SPLIT_SURF.json'), code_md5=m5(__file__), folds_md5=m5(f'{FS}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json'), windows=out, blank=bk), open(p, 'w'), indent=0); print(p, m5(p))
