"""mklist2.py (lab realp4): REAL2's training list and a fresh Paris 4 judge set. Geometry and the clear ink of the small public maps only; no reader's score, no scan.
Usable window: at least half free papyrus (counted once, 2 mm from every closed place), clear ink over at least MINC of it (out/WIN.npy from mklist.py).
JUDGE: windows whose papyrus lies wholly in one band of the scroll's height; every pair, and every judge window against all 399 windows of lab p4build, more than .6 mm apart in space (about four wraps, or beside each other). No training window comes within 2 mm of the band.
TRAIN: the rest, drawn order from seed 970020, first N16 of them; dose d = the first d/16.
"""
import json, sys, os, hashlib, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lsmesh_fn import ls, B; import urllib.request, urllib.parse; from scipy.spatial import cKDTree
SEP = .6; MINC, N16, Z0, Z1 = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); V = 2.4e-3; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
J = json.load(open('out/STOCK_AREA.json')); S = J['order']; W = np.load('out/WIN.npy'); W = W[(W[:, 3] >= .5) & (W[:, 5] >= MINC)]; F = np.load('out/FREE_2mm.npz'); OP = np.load('out/OPEN_2mm.npz'); OP_ = {s: OP[s] for s in S}; P = {}
def pts(s, y0, y1, x0, x1, free=None):
    """points (mm) of a level-0 box, about 1.2 x .8 mm apart"""
    if s not in P: P[s] = np.load(f'out/meshn/{s}.npy', mmap_mode='r')
    r = np.arange(int(y0 // 320), int(y1 // 320) + 1); c = np.arange(int(x0 // 80), int(x1 // 80) + 1, 4); a = P[s]; r, c = r[r < a.shape[1]], c[c < a.shape[2]]; q = np.asarray(a[:, r[0]:r[-1] + 1, c[0]:c[-1] + 1])[:, :, ::4].reshape(3, -1).T; k = np.isfinite(q).all(1) & (q > 0).all(1); return q[k] * V
B4 = 4096; box = [pts(S[int(w[0])], w[1] * B4, w[1] * B4 + B4 - 1, w[2] * B4, w[2] * B4 + B4 - 1) for w in W]; lo, hi = np.array([p[:, 2].min() for p in box]), np.array([p[:, 2].max() for p in box])
inb = (lo >= Z0) & (hi <= Z1); near = (hi > Z0 - 2) & (lo < Z1 + 2); CL = np.concatenate([pts(w['seg'], w['level0_box']['y'][0], w['level0_box']['y'][1], w['level0_box']['x'][0], w['level0_box']['x'][1]) for w in json.load(open('LABS/p4build/P4_INDEX.json'))['windows']]); T = [cKDTree(CL)]; judge = []; rng = np.random.default_rng(970021)
for i in rng.permutation(np.nonzero(inb & (W[:, 3] >= .8))[0]):
    if len(judge) == 120: break
    if any(t.query(box[i], distance_upper_bound=SEP)[0].min() <= SEP for t in T): continue
    judge.append(int(i)); T.append(cKDTree(box[i]))
C2L = 1176 / 22.0 * .9191; print('band', Z0, Z1, 'mm: usable windows', len(W), 'inside', int(inb.sum()), 'lost to band + guard', int(near.sum()), '| judge windows', len(judge), 'on', len({int(W[i][0]) for i in judge}), 'pieces, clear letters about', round(sum(W[i][5] for i in judge) * C2L), 'download GB', round(len(judge) * .0723, 1))
whole = np.array([bool(OP_[S[int(w[0])]][int(w[1] * 12.8):int(w[1] * 12.8 + 12.8) + 1, int(w[2] * 51.2):int(w[2] * 51.2 + 51.2) + 1].all()) for w in W]); print('windows that touch a blanked place, left out of training (no holes to learn from):', int((~near & ~whole).sum()), 'and of the judge set', sum(not whole[i] for i in judge)); near = near | ~whole; tr = rng.permutation(np.nonzero(~near)[0]); full = len(tr); tr = tr[:N16]; big = cKDTree(np.concatenate([box[i][::3] for i in tr])); print('nearest listed training papyrus to a judge window, mm:', round(min(big.query(box[i])[0].min() for i in judge), 2))
lets = lambda k: round(sum(W[i][5] for i in k) * C2L); print('training list', len(tr), 'of', full, 'windows; letters by dose', {d: (max(1, round(len(tr) * d / 16)), lets(tr[:round(len(tr) * d / 16)]), f'{lets(tr[:round(len(tr) * d / 16)]) / 238 + 1:.0f}x of the 238') for d in (1, 2, 4, 8, 16)}, 'all usable', lets(np.nonzero(~near)[0]))
use = sorted({int(W[i][0]) for i in list(tr) + judge}); pc = []; L4 = json.load(open('out/LIST_P4.json'))
for i in use:
    s = S[i]; c = f'out/za_{s}.json'
    if not os.path.exists(c): v = [x for x in ls(f'PHercParis4/segments/{s}/surface-volumes/', '/')[0] if '/2.4um-0.22m-78keV-volume-PLACE' in x]; assert len(v) == 1, (s, v); d = json.loads(urllib.request.urlopen(f'{B}/{urllib.parse.quote(v[0])}2/.zarray', timeout=60).read()); d0 = json.loads(urllib.request.urlopen(f'{B}/{urllib.parse.quote(v[0])}0/.zarray', timeout=60).read()); json.dump(dict(sv=v[0].rstrip('/'), z=d, z0=d0['shape']), open(c, 'w'))
    q = json.load(open(c)); z = q['z']; assert z['shape'][0] == 109 and z['chunks'] == [109, 128, 128] and z['compressor'] is None and z['dtype'] == '|u1' and z.get('dimension_separator') == '/', (s, z); new = [k for k, _ in L4[s]['ink'] if '-2.4um-' in k]; sec = [k for k, _ in L4[s]['ink'] if 'mrg20736' in k]; assert len(new) == 1, (s, new); pc.append(dict(seg=s, sv=q['sv'], new=new[0], sec=sec[0] if sec else None, canvas=q['z0'][1:], level2=z['shape'][1:]))
at = {i: k for k, i in enumerate(use)}; name = lambda i: f"P4R_{S[int(W[i][0])]}_{int(W[i][1])}_{int(W[i][2])}"; ps = lambda f: {S[i]: f(i) for i in use}
from scipy.ndimage import binary_dilation; M = {}
for i in use:
    s = S[i]; f = F[s]; M[f'{s}|free'] = np.packbits(f, axis=-1); M[f'{s}|open'] = np.packbits(OP[s], axis=-1)
np.savez_compressed('out/MASKS_REAL2.npz', **M); H = dict(file='MASKS_REAL2.npz', md5=md5('out/MASKS_REAL2.npz')); wd = lambda k: [dict(win=name(i), p=at[int(W[i][0])], by=int(W[i][1]), bx=int(W[i][2]), rank=r) for r, i in enumerate(k)]
json.dump(dict(what='REAL2: public PHercParis4 windows to train on, drawn order', masks=H, faint=False, pieces=pc, windows=wd(tr)), open('out/LIST_REAL2.json', 'w')); R0 = json.load(open('out/JUDGE_P4.json')); md5('out/JUDGE_P4.json') == 'c330747e9d13652286a262c49ec4c53f' and {w['win'] for w in R0['windows']} == {name(i) for i in judge} or sys.exit('the judge set differs from the registered one')          # registered at lab scale128 03:54; never written again
print('LIST', md5('out/LIST_REAL2.json'), 'JUDGE', md5('out/JUDGE_P4.json'), 'MASKS', H['md5'], len(pc), 'pieces')
