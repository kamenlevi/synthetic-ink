"""lab diverse nd_noise.py: (295) 2's non-degradation test with a noise check. A row flagged by the filed table (nd_table da7525a0, unchanged) counts only if the candidate is also WORSE THAN v2 beyond noise.
WORSE: paired bootstrap over HOST PLACES (both candidates redrawn on the same places; 2000 draws, seed 59); worse = distance to real grows (band rows: |x - real|; zero-width rows: SD_cand - SD_v2, the U arm being shared).
A flag COUNTS if P(worse) >= .95. Never softened: MISSING rows, structural rows, context share, near-copy, NN median (R3 / R4 stay as filed). Rows withdrawn by (300d) are dropped as in pick_v3c.
"""
import sys, os, json, hashlib, numpy as np
H = 'LABS/diverse_v3/v3b'; sys.path.insert(0, H); sys.path.insert(0, 'LABS/variety')
import variety as VA, dv_table as TB
NB, BAR = 2000, .95; VR = {r[0]: (r[1], r[4]) for r in VA.ROWS}; WD = ('DOSE depth o=', 'DOSE core dose', 'DOSE EDGE ')
_c = {}
def views(f):
    if f not in _c: _c[f] = [v for v in json.load(open(f))['views'] if v['arm'] == 'D']
    return _c[f]
def stat(src, row):
    """-> (per-view extractor, statistic(x, place weights-free sample index list) ) of a graded row"""
    if src == 'variety': k, pex = VR[row]; return pex, lambda x, p: VA.gstat(k, x, None)
    if src == 'median': return VR[row][1], lambda x, p: float(np.nanmedian(x))
    if src == 'quantile': q = float(row.split(' p')[1].split()[0]); w = row[-1]; return (lambda v: v['shape'][0] if v['view'] == w else np.nan), lambda x, p: float(np.nanpercentile(x, q))
    if row in TB.PX: return TB.PX[row], pm
    return None, None
def pm(x, p):
    ok = np.isfinite(x); x, p = x[ok], p[ok]; n = np.bincount(p); q = n > 0; return float((np.sqrt(n[q]) * (np.bincount(p, x)[q] / n[q])).sum() / np.sqrt(n[q]).sum())
def boot(V, pex, st, idx):
    """idx: list over draws of place lists (names); duplicated places get distinct labels (place-weighted rows)"""
    x = np.array([pex(v) for v in V], float); pl = np.array([str(v['place']) for v in V]); g = {u: np.flatnonzero(pl == u) for u in np.unique(pl)}; out = []
    for d in idx: q = [g.get(u, np.zeros(0, int)) for u in d]; out.append(st(x[np.concatenate(q)], np.repeat(np.arange(len(q)), [len(a) for a in q])))
    return np.array(out)
def check(nd, f2, f3, paired=True):
    N = json.load(open(nd)); V2, V3 = views(f2), views(f3); P = sorted({str(v['place']) for v in V2} | {str(v['place']) for v in V3}); R = []
    rng = np.random.default_rng(59); ia = [[P[j] for j in rng.integers(0, len(P), len(P))] for _ in range(NB)]; ib = ia if paired else [[P[j] for j in rng.integers(0, len(P), len(P))] for _ in range(NB)]
    for r in N['rows']:
        if 'note' in r: R.append((r['row'] + ': MISSING', 1., True)) if 'v3' in r['note'] else None; continue
        if not r['flags'] or (r['src'], r['row']) in (('diversity', 'near_copy'), ('diversity', 'nn_median')) or r['row'].startswith('context share'): continue
        nm = ('DOSE ' if r['dose'] else '') + r['row']
        if nm.startswith(WD): continue
        pex, st = stat(r['src'], r['row'])
        if pex is None: R.append((nm, 1., True)); continue
        a, b = boot(V2, pex, st, ia), boot(V3, pex, st, ib)
        w = b - a if r.get('zw3') is not None else np.abs(b - r['real']) - np.abs(a - r['real']); p = float((w > 0).mean() + .5 * (w == 0).mean()); R.append((nm, round(p, 3), p >= BAR))
    return R
