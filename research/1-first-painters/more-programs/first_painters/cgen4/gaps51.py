"""the test rules papyrus rule on FRESH51 V2, before the look: which letters and blank windows have CT. The ONLY thing taken from a CT array is, per 128-px block, whether every voxel is 0 (= not on the host). No other value, statistic or picture is computed, stored or printed.
A letter has CT if its ink mask widened by 8 px (the blank rule's margin) touches no empty block; 'full halo' = the same with 20 px (the painter's hidden region)."""
import sys, json, os, hashlib, collections, io, contextlib; FS = 'LABS/first_painters/'; FG = 'LABS/TUNERS'; sys.path.insert(0, f'{FG}/code'); sys.argv = sys.argv[:1]
import numpy as np, cv2
with contextlib.redirect_stdout(io.StringIO()): from common import unit_table, strat, BINS
m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); T = 'DISK/prizes_renders/the painter lab/cgen51'; V = json.load(open(f'{FS}/data/cgen51/FRESH51_V2.json')); assert m5(f'{FS}/data/cgen51/FRESH51_V2.json')[:8] == '668bbd9c'; B = 128
MF = [w for n in ('MANIFEST51.json', 'MANIFEST51_EXTRA.json') for w in json.load(open(f'{T}/{n}'))['windows']]; K = lambda w: (w['seg'], w['y0'], w['x0']); P = {w['tag']: w['missing_blocks'] for w in MF}; assert len(P) == 196
def empty(w):
    a = np.load(f"{T}/f51_{w['sample'][-4:]}_{w['seg']}_{w['y0']}_{w['x0']}/sv.npy", mmap_mode='r'); assert a.ndim == 3 and a.shape[1:] == (1024, 1024), a.shape
    e = np.array([[not a[:, y:y + B, x:x + B].any() for x in range(0, 1024, B)] for y in range(0, 1024, B)]); return np.kron(e, np.ones((B, B), bool)).astype(bool)
dil = lambda m, r: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
N = {k: collections.Counter() for k in ('listed', 'has CT', 'full halo')}; pl = {k: {'ms': set(), 'faint': set(), 'all': set()} for k in N}; per = collections.Counter(); out = []
for w in V['windows']:
    e = empty(w); s = w['seg']; cv = np.load(f"{FG}/data/geom/{w['sample']}_{s}.npz")['canvas']; t = cv2.resize(cv2.imread(f'{FG}/data/prev/{s}.jpg', 0), (int(cv[1]), int(cv[0])), interpolation=cv2.INTER_LINEAR)[w['y0']:w['y0'] + 1024, w['x0']:w['x0'] + 1024]; lab, U = unit_table(t, np.ones(t.shape, bool)); r = collections.Counter(); full = collections.Counter()
    for u in U:
        b = strat(u['tmed']); k = lab == u['k']; ok = [k_ for k_, c in (('listed', True), ('has CT', not (dil(k, 8) & e).any()), ('full halo', not (dil(k, 20) & e).any())) if c]
        for k_ in ok: N[k_][b] += 1; [pl[k_][q].add(w['comp']) for q in (('faint', 'all') if b == 'faint' else ('ms', 'all'))]
        r[b] += 'has CT' in ok; full[b] += 'full halo' in ok
    assert sum(w['units'].values()) == len(U), (K(w), w['units'], len(U)); out.append(dict(seg=s, y0=w['y0'], x0=w['x0'], comp=w['comp'], empty_blocks=int(e.sum() // B ** 2), with_ct={b: r[b] for b in BINS}, full_halo={b: full[b] for b in BINS}))
bl = [(int(empty(w).sum() // B ** 2)) for w in V['blank']]
for k in N: print(f'{k:10s}', dict(N[k]), 'total', sum(N[k].values()), '| places', {q: len(v) for q, v in pl[k].items()})
print('blank windows', len(bl), 'with no empty block', sum(b == 0 for b in bl), 'with < 1/4 empty', sum(b < 16 for b in bl)); p = f'{FS}/data/cgen51/GAPS51.json'; json.dump(dict(code=m5(os.path.abspath(__file__)), rule=__doc__, windows=out, blank_empty_blocks=bl), open(p, 'w'), indent=0); print(p, m5(p))
