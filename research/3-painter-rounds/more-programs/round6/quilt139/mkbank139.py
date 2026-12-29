"""mkbank139.py: a donor bank of REAL 0139 INK for lab match's inkquilt.py (same fields as its BANK_<side>_32.npz). Donors: lab fine's clear letters in the 47-window paint stock (the checker PASS, list 4572a27d), scroll 0139 only; every window is checked against that list again. Not a letter from anywhere else.
Same recipe as match/code/mkbank.py b7c396f0: blocks of 32 + 4 px, ink = letter, bare = the same px of its far bare spot, both minus the donor's own bare level a layer; spread evenly over places; empty scan never taken. It trains nothing and scores nothing.
"""
import sys, os, hashlib, numpy as np, cv2; al = int(sys.argv[1]); H = os.path.dirname(os.path.abspath(__file__)); FI = 'LABS/fine'; F = 'LABS/checks/work/ext2b/LIST_764.tsv'
md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); md(F) == '4572a27d169c8fc6e17faac970e8bbd0' or sys.exit('REFUSED: list md5'); C = {l.split('\t')[0] for l in open(F).read().splitlines()[1:] if l}; Z = np.load(f'{FI}/big/FM_clearS.npz'); win, place, sc, sd = Z['win'].astype(str), Z['place'].astype(str), Z['scroll'].astype(str), Z['sd']
all(w in C for w in win) or sys.exit('REFUSED: a crop outside the 47 windows'); X = np.load(f'{FI}/big/F_clearS.npy', mmap_mode='r'); b, M = 32, 2; W = b + 2 * M; NB = 3000; g = np.random.default_rng([909500, 139, b]); keep = np.flatnonzero(sc == 'PHerc0139'); up = np.unique(place[keep]); per = int(np.ceil(NB / len(up))); want = {}
def lift(w):
    """the layer shift of a window: the brightest layer of its bare spots"""
    p = np.mean([X[j, 1:].astype(np.float32).mean((0, 2, 3)) for j in keep if win[j] == w], 0); return int(np.argmax(p))
SH = {w: lift(w) for w in np.unique(win[keep])}; REF = int(np.median(list(SH.values()))); SH = {w: REF - v for w, v in SH.items()}
for p in up:
    c = keep[place[keep] == p]; n = 0
    for _ in range(per * 40):
        if n >= per: break
        j = int(g.choice(c)); y, x = (int(v) for v in g.integers(8, 121 - W, 2)); d = sd[j][y:y + W, x:x + W]
        if (d <= 0).mean() < .08: continue
        want.setdefault(j, []).append((y, x)); n += 1
I_, F_, T_, J_ = [], [], [], []
for j in sorted(want):
    A = np.asarray(X[j][:3]).astype(np.float32); s = SH[win[j]]; A = A[:, np.clip(np.arange(17) - s, 0, 16)] if al else A; K = (sd[j] <= 2) & (A[1] > 0).all(0); lev = A[1][:, K].mean(1)[:, None, None]; ok = (A[0] > 0).all(0) & (A[2] > 0).all(0)
    for y, x in want[j]:
        q = (slice(y, y + W), slice(x, x + W))
        if ok[q].all(): I_.append(np.rint(A[0][(slice(None),) + q] - lev).astype(np.int16)); F_.append(np.rint(A[2][(slice(None),) + q] - lev).astype(np.int16)); T_.append(cv2.resize(np.clip(sd[j][q], -8, 6).astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA).ravel()); J_.append(j)
o = f'{H}/BANK139{"_al" if al else ""}_32.npz'; np.savez(o, ink=np.array(I_), bare=np.array(F_), sd8=np.array(T_, np.float32), donor=np.array(J_), place=place[J_], side='both', block=b, ref=REF); d = np.array(T_).min(1)
print(o, md(o)); print('blocks', len(I_), 'letters', len(set(J_)), 'places', len(set(place[J_])), 'windows', len(set(win[J_])), '| sheet at layer', REF, '| shifts used' if al else '| shifts not used', sorted(SH.values()), '| ink minus bare a layer, mean over blocks, px well inside:', np.round((np.array(I_).astype(np.float32) - np.array(F_))[d <= -7].mean((0, 2, 3)), 1).tolist())
