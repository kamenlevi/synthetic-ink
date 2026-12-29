"""labels only, quarter resolution: line pitch, gap heights, and faint-letter density in gaps too low to hold another line. No score is opened."""
import sys, time; sys.path.insert(0, 'LABS/synth/linegap'); from linegap import *
T0 = time.time(); Q = 4; E = json.loads(str(np.load(LT, allow_pickle=False)['letters']))['P4A']; st = json.load(open(f'{KIT}/STORES.json'))['stores']; TT = np.load(f'{KIT}/t_0.npy', mmap_mode='r'); PB = np.load(f'{KIT}/pap_0.npy', mmap_mode='r'); Z = json.load(open(f'{HERE}/LETTERS_LG.json'))
def prof(cl, c): return ndi.uniform_filter1d(cl[:, c].mean(1), 9, mode='nearest')
def look(cl, y, x0, x1):
    """-> state, gap height, centre-to-centre distance of the two lines around it (all in full px)"""
    c = np.ones(cl.shape[1], bool); c[max(0, int(x0 - FAR) // Q):int(x1 + FAR) // Q] = False
    if c.sum() < 384 // Q: return 2, 0, 0
    d = prof(cl, c); L = [q for q in runs(d >= LINE) if q[1] - q[0] >= 24 // Q]; y = y / Q
    if any(a <= y < b for a, b in L): return 0, 0, 0
    for p, q in zip(L[:-1], L[1:]):
        a, b = p[1], q[0]
        if a + 32 // Q <= y < b - 32 // Q and 64 <= (b - a) * Q <= 480 and d[min(int(y), len(d) - 1)] <= GAP: return 1, (b - a) * Q, (q[0] + q[1] - p[0] - p[1]) * Q / 2
    return 2, 0, 0
wins = {}
for e, z in zip(E, Z):
    if z[2] >= 0: wins.setdefault(e['n'], [e['place'], []])[1].append((e, z))
rng = np.random.default_rng(887100); n = 120; LET, PTS, HL, CC = [], [], [], []
for w, (p, l) in wins.items():
    t = np.array(TT[st[w][1]][::Q, ::Q]); lab, m = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=m + 1); ids = np.flatnonzero(ar >= 8); ids = ids[ids > 0]; med = ndi.median(t, lab, ids) if len(ids) else np.zeros(0); cl = np.isin(lab, ids[med >= 208]); H, W = np.array(cl.shape) * Q
    pap = np.unpackbits(np.array(PB[st[w][1]][::Q]), axis=-1).astype(bool)[:, :W][:, ::Q]
    L = [q for q in runs(prof(cl, np.ones(cl.shape[1], bool)) >= LINE) if q[1] - q[0] >= 24 // Q]; HL += [(b - a) * Q for a, b in L]; CC += [(b[0] + b[1] - a[0] - a[1]) * Q / 2 for a, b in zip(L[:-1], L[1:])]
    for e, z in l:
        h, ww = e['kshape']; k = np.unpackbits(np.frombuffer(bytes.fromhex(e['k']), np.uint8))[:h * ww].reshape(h, ww); yy, xx = np.nonzero(k); y0, x0 = e['own'][:2]; LET.append((p, z[2]) + look(cl, y0 + yy.mean(), x0 + xx.min(), x0 + xx.max() + 1))
    for _ in range(n):
        y, x = int(rng.integers(16, H - 16)), int(rng.integers(16, W - 16))
        if pap[y // Q, x // Q] and not cl[y // Q, x // Q]: PTS.append((p, H * W / n / 1e6) + look(cl, y, x - 16, x + 16))
qs = lambda v: np.round(np.quantile(v, [.05, .25, .5, .75, .95])).astype(int).tolist()
print('windows', len(wins), 'example window px', int(H), int(W)); g = [r for r in LET if r[1] == 1]; gg = [r for r in g if r[2] == 1]
print('agreement of quarter-resolution with the filed decision', np.mean([r[1] == r[2] for r in LET]).round(3), '| filed gap letters', len(g), 'also gap here', len(gg))
print('line heights, 5/25/50/75/95 %', qs(HL), 'n', len(HL)); print('neighbouring line centres, distance', qs(CC), 'n', len(CC)); print('  histogram, 80 px bins from 0:', np.histogram(CC, np.arange(0, 1300, 80))[0].tolist())
print('gap letters: gap height', qs([r[3] for r in gg]), 'range', min(r[3] for r in gg), max(r[3] for r in gg), '| centre distance of the lines around it', qs([r[4] for r in gg])); print('  gap heights, 40 px bins from 40:', np.histogram([r[3] for r in gg], np.arange(40, 521, 40))[0].tolist())
u = sorted({r[0] for r in LET}); I = {p: i for i, p in enumerate(u)}
def dens(lo, hi):
    c = np.zeros((len(u), 2)); a = np.zeros((len(u), 2))
    for r in LET:
        if r[2] == 0 or (r[2] == 1 and lo <= r[3] < hi): c[I[r[0]], r[2]] += 1
    for r in PTS:
        if r[2] == 0 or (r[2] == 1 and lo <= r[3] < hi): a[I[r[0]], r[2]] += r[1]
    f = lambda i: (c[i, 1].sum() / max(a[i, 1].sum(), 1e-9)) / (c[i, 0].sum() / a[i, 0].sum()); q = np.random.default_rng(5); b = [f(q.integers(0, len(u), len(u))) for _ in range(1500)]
    return int(c[:, 1].sum()), int((c[:, 1] > 0).sum()), round(a[:, 1].sum(), 2), np.round([f(np.arange(len(u))), *np.quantile(b, [.025, .975])], 2).tolist()
print('faint letters, gap density / line density [95 %], by gap height'); 
for lo, hi in ((0, 999), (0, 160), (0, 200), (0, 240), (0, 280), (0, 320), (240, 999), (320, 999)): print(f'  {lo:3d}-{hi:3d} px: letters, places, open Mpx, ratio', *dens(lo, hi))
print('seconds', round(time.time() - T0, 1))
