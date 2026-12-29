"""TUNERS common: safety, splits, the painter lab unit / crop rules (copied from obs_v5d.py e3731f33, read-only source)."""
import os, sys, json, glob, hashlib, random, re, ast, importlib.util, zlib
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_v, '4')
sys.dont_write_bytecode = True
import numpy as np
from scipy import ndimage as ndi
ROOT = 'LABS/TUNERS'; FAC = 'LABS/first_painters/'; DS = 'LABS/READERWORK/ds'
D1 = f'{FAC}/data/d1merged2'; BINS = ('faint', 'mid', 'strong')
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
assert md5f(f'{DS}/LIST_b0c.json') == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.load(open(f'{DS}/LIST_b0c.json'))['reserved'].values() for s in v}; assert len(RES) == 15
DEVSEGS = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{DS}/d1_fetch.py').read(), re.S).group(1))); assert len(DEVSEGS) == 10
SPL = {s['seg']: s['split'] for s in json.load(open(f'{DS}/SPLIT.json'))['segments']}
CUTS = json.load(open(f'{DS}/P5_RESULT.json'))['stratum_cuts_teacher']; assert list(CUTS) == [208., 226.]
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
def load_mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
U = load_mod('forge_unitscore', f'{DS}/unitscore.py')
def windows():
    W = {}
    for d in sorted(glob.glob(f'{D1}/a8_*')):
        j = json.load(open(f'{d}/win.json')); n = os.path.basename(d); rp = os.path.realpath(d)
        assert j['role'] in ('D1', 'D1b') and SPL.get(j['seg']) == 'TRAIN' and j['seg'] not in RES | DEVSEGS, n
        assert not any(x in rp for x in ('LIST_9f7', 'LIST_ec5', 'LIST_153', 'devdata')), rp
        W[n] = dict(j, dir=d)
    return W
def split_ab(W):
    """Segment-disjoint, stratified by scroll sample; seeded, fixed before any statistic."""
    out = {}; by = {}
    for j in W.values(): by.setdefault(j['sample'], set()).add(j['seg'])
    k = 0
    for s in sorted(by):
        sg = sorted(by[s]); random.Random(f'TUNERS-AB|{s}').shuffle(sg)
        for g in sg: out[g] = 'AB'[k % 2]; k += 1
    return out
C = 32; OTHER_MAX, BLANK_MIN, BLANK_EDT = .05, .90, 24; KMAX, MIN_SEP = 3, 32; B_TOL, BL = 2.0, (6, 22)
def integral(m): ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1)); ii[1:, 1:] = m.cumsum(0).cumsum(1); return ii
def boxmean(ii, cy, cx, c=C): return (ii[cy + c, cx + c] - ii[cy - c, cx + c] - ii[cy + c, cx - c] + ii[cy - c, cx - c]) / (4 * c * c)
def sl(cy, cx, c=C): return (slice(cy - c, cy + c), slice(cx - c, cx + c))
def unit_table(t, pap):
    H, W = t.shape; w = U.Win.__new__(U.Win); w.t = t; w.M0 = pap
    ink, lab, ridge, unit, ids, nink = w.units(pap)
    lab2 = np.zeros((H, W), np.int32); _, inv = np.unique(unit[ink], return_inverse=True); lab2[ink] = inv + 1; K = len(ids); out = []
    nr = np.bincount(lab2[ridge], minlength=K + 1)[1:]
    for k in range(K):
        if not (ids[k] > 0 and nink[k] >= 150 and nr[k] >= 20): continue
        m = lab2 == k + 1; ry, rx = np.nonzero(ridge & m); out.append(dict(k=k + 1, cy=int(round(ry.mean())), cx=int(round(rx.mean())), tmed=float(np.median(t[m & ink])), ry=ry, rx=rx))
    return lab2, out
def centres(u):
    cs = [(u['cy'], u['cx'])]; ry, rx = u['ry'].astype(float), u['rx'].astype(float); d = np.hypot(ry - u['cy'], rx - u['cx'])
    while len(cs) < KMAX and len(d):
        i = int(np.argmax(d))
        if d[i] < MIN_SEP: break
        cs.append((int(u['ry'][i]), int(u['rx'][i]))); d = np.minimum(d, np.hypot(ry - ry[i], rx - rx[i]))
    return cs
def ctx(a, cy, cx, h):
    H, W = a.shape[-2:]; y0, y1, x0, x1 = cy - h, cy + h, cx - h, cx + h
    c = a[..., max(0, y0):min(H, y1), max(0, x0):min(W, x1)]; p = [(0, 0)] * (a.ndim - 2) + [(max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W))]
    return np.pad(c, p, mode='reflect') if any(q != (0, 0) for q in p) else c.copy()
