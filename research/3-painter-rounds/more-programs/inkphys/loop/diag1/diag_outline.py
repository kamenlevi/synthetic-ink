"""lab inkphys diag1/diag_outline.py: where does the rest of the outline gap come from? Outlines only; no painted letter is opened. Rule: the test page.
Class 0 = real loop letters of one half, untouched. Class 1 = (R) other real letters of the same half after the painter's own outline steps, or (D) the painter's donor outlines (PHerc 0139 / 0814) before and after those steps.
steps: none | turn = turn + scale (Ro 1.0) | turn0 = turn + scale as in v2 (Ro 0) | width = the +-3 px stroke step alone | all = turn + scale (Ro 1.0) + stroke step = v4ro1's outline
"""
import sys, os; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [H, 'LABS/diverse_v3/v4']; from read import *; import cv2, dv, feat, fit as FT
md5f(dv.__file__) == '668b7bfe01fff8c6da073bec20bfa224' or stop('dv.py'); cv2.setNumThreads(1); STEP = dict(none=None, turn=(1, 0, 1.), turn0=(1, 0, 0.), width=(0, 1, 0.), all=(1, 1, 1.)); NS = 5
SIDEF = {'P4A': ('B', 'LABS/first_painters/data/teach/paris4/g2/HOSTS_P4v3.npz', '8c659055'), 'P4B': ('A', 'LABS/p4mirror/big/HOSTS_P4M.npz', '44d5a369')}
NM = ['area', 'stroke_w', 'bbox_h', 'bbox_w', 'solidity']
def numbers(K):          # the 5 shape features of diff2.py (its lines 59-60) and feat.outline's 6
    P = np.pad(K, 2).astype(np.uint8); c = cv2.findContours(P, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; per = sum(cv2.arcLength(q, True) for q in c); ys, xs = np.nonzero(K); a = len(ys); hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); return [a, 2. * a / max(per, 1), np.ptp(ys) + 1, np.ptp(xs) + 1, a / max(cv2.contourArea(hull), 1.)] + list(feat.outline(K).values())
def step(K, name, r, D):
    """dv.transform itself with the dials' ranges; then own component and the loop's size rule"""
    if STEP[name] is not None:
        t, w, ro = STEP[name]; T = np.zeros((160, 160), np.uint8); y, x = [(160 - q) // 2 for q in K.shape]; T[y:y + K.shape[0], x:x + K.shape[1]] = K; o = dv.transform(T, T, float(np.exp(r.uniform(-D['SS'], D['SS']))) if t else 1., float(r.uniform(-D['SR'], D['SR'])) if t else 0., float(r.uniform(-D['SW'], D['SW'])) if w else 0., ro=ro)
        if o is None: return None
        K = o[0]
    K = dv.own_comp(K); ys, xs = np.nonzero(K); return K[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) >= 100 and np.ptp(ys) <= 88 and np.ptp(xs) <= 88 else None
def box(K): ys, xs = np.nonzero(K); return K[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def main(half, mock=''):
    side, hosts, hm = SIDEF[half]; D = json.load(open(f'LABS/diverse_v3/v4/dials/DIALS_{side}_v4ro1.json'))['dials']; out = f'{H}/diag1/DIAG_{half}{"_mock" if mock else ""}.json'; os.path.exists(out) and stop('exists')
    if mock:          # two stocks of made-up shapes with the same law: every D step but 'none' has a known sign, 'none' must read about .50
        import pretrain as PT; g = np.random.default_rng(4); mk = lambda n: [box(PT.shape(g)) for _ in range(n)]; real = [k for k in mk(400) if k.sum() >= 100][:300]; pl = np.array([f'p{i % 60}' for i in range(len(real))]); don = [[k] for k in mk(500) if k.sum() >= 100]; pick = lambda r: int(r.integers(len(don))); get = lambda i, r: don[i][0]
    else:
        z = np.load(f'{H}/r1/F_REAL_{half}.npz'); real = [box(k) for k in z['K']]; pl = z['place']; md5f(hosts).startswith(hm) or stop('hosts'); lab = np.load(hosts)['lab']; comp = np.load('DISK/prizes_renders/the painter lab/a3main/ink_0B/ITEMS3_0B.npz')['items'][:, 2]; BI, BS = dv.bin_items(lab, dv.usable(lab, 60), D['SP'], comp)
        items = [(int(comp[g[0]]), g) for c in BI for g in c]; off = np.r_[0, np.cumsum([len(c) for c in BI])]; pick = lambda r: (lambda c: int(off[c] + r.integers(len(BI[c]))))(int(r.choice(len(BS), p=BS))); get = lambda i, r: lab[items[i][1][int(r.integers(len(items[i][1])))]] == 1
    F0 = np.array([numbers(k) for k in real]); n = len(real); names = NM + [k for k in feat.outline(real[0])]; L = {}; med = {}
    chk = 0. if mock else float(np.abs(F0 - z['F_crop'][:, [z['names'].tolist().index(q) for q in names]]).max()); chk < 1e-2 or stop(f'features differ from the loop: {chk}')
    for s in range(NS):
        r = np.random.default_rng([1221, s]); h = np.zeros(n, bool)
        for u in np.unique(pl): j = r.permutation(np.flatnonzero(pl == u)); h[j[:len(j) // 2 + int(len(j) % 2 and r.random() < .5)]] = True
        for nm in STEP:          # R: half of the real letters, stepped, against the other half
            q = [(i, k) for i in np.flatnonzero(h) if (k := step(real[i], nm, r, D)) is not None]; a = np.flatnonzero(~h); F = np.r_[F0[a], [numbers(k) for _, k in q]]; y = np.r_[np.zeros(len(a)), np.ones(len(q))]; P = np.r_[pl[a], pl[[i for i, _ in q]]]; L.setdefault('R ' + nm, []).append((y, FT.gbm(F, y, FT.folds(P, s), s, np.full(len(y), -1)), P, np.full(len(y), -1)))
        ds = []; ks = []
        while len(ds) < n: i = pick(r); k = get(i, r); ds.append(i); ks.append(k)
        slot = r.permutation(n)          # a donor letter gets a random real letter's place, for folds and intervals only
        for nm in STEP:          # D: as many donor outlines as real letters, all steps on the same donors
            q = [(j, k) for j in range(n) if (k := step(box(ks[j]), nm, r, D)) is not None]; F = np.r_[F0, [numbers(k) for _, k in q]]; y = np.r_[np.zeros(n), np.ones(len(q))]; P = np.r_[pl, pl[slot[[j for j, _ in q]]]]; dn = np.r_[np.full(n, -1), [ds[j] for j, _ in q]]; L.setdefault('D ' + nm, []).append((y, FT.gbm(F, y, FT.folds(P, s), s, dn), P, dn)); s or med.setdefault(nm, {x: [round(float(np.median(F0[:, t])), 3), round(float(np.median(F[n:, t])), 3)] for t, x in enumerate(names)})
    B = Boot(np.unique(pl), donors=np.unique(np.concatenate([q[3][q[3] >= 0] for l in L.values() for q in l]))); C = {k: Cell(l, B) for k, l in L.items()}; res = dict(half=half, mock=bool(mock), n_real=n, code=md5f(os.path.abspath(__file__)), cells={k: c.d() | dict(n1=int(L[k][0][0].sum())) for k, c in C.items()}, medians_real_donor=med, steps={})
    for a, b in (('R turn', 'R none'), ('R turn0', 'R turn'), ('R width', 'R none'), ('R all', 'R none'), ('D all', 'D none'), ('D turn', 'D none'), ('D width', 'D none')): res['steps'][f'{a} - {b}'] = diff(C[a], C[b])
    json.dump(res, open(out, 'w'), indent=1); print(half, 'real', n); [print(f'  {k:10s} {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}]') for k, c in C.items()]; [print(f'  {k:22s} {d["d"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]') for k, d in res['steps'].items()]; print('  medians real / donor, no step', med['none']); print(out, md5f(out))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice'); main(*sys.argv[1:])
