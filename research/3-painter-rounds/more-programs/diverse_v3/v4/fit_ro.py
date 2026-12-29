"""lab diverse v4/fit_ro.py: fits dial Ro (outline smoothing before the painter's turn) for one side, to an objective filed first (ASK_V4_OUTLINE.md). Outline masks only: no paint, no draw block, no reader, no classifier.
IDEA: a turn and a small scale must not change what an outline looks like. So: take real letters of the side's TRAINING half, put them through the painter's own transform (angle U[-SR, SR], scale exp(U[-SS, SS]) as dialled, no stroke
step), and pick the Ro at which two outline statistics come back to their unturned values.
  S1 = solidity (px / hull area through px centres = the fake-vs-real test's own row); S2 = log(contour length after 1 px smoothing along the contour / after 3 px smoothing) = wiggle at the scale of a few px, independent of S1's hull.
  GUARDS: a grid point counts only if it moves the letter's area by <= 1 % and keeps >= 70 % of what a planted 3 px cut costs in S1; 0 always counts.
  J(Ro) = (mean change of S1 / SD of S1 over unturned letters)^2 + (the same for S2)^2; pick = the grid point with the smallest J; 0 (= v2) is in the grid.
Letters: crops.real's rule (faint, >= 100 px, box <= 88 px, 48 px from the window edge). FIT PLACES = the half of the side's 3-D places whose md5(place + 'V4FIT') is even; the other half is never opened here (left for lab inkphys's test).

       fit_ro.py fit A|B --yes 'the judge line time'      refuses without the judge's time stamp; one reading per side (refuses if the output exists)"""
import os, sys, json, csv, hashlib
import numpy as np, cv2
from scipy import ndimage as ndi
cv2.setNumThreads(1); LB = 'LABS/'; HERE = f'{LB}/diverse_v3/v4'; sys.path[:0] = [HERE, f'{HERE}/tests']
_a = sys.argv; sys.argv = _a[:1]; import dv, synth_turn as ST; sys.argv = _a          # synth_turn reads argv for its own N
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); stop = lambda x: sys.exit('STOP: ' + x)
GRID = (0., .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.5, 1.75, 2.); NT = 4; HALF = {'A': 'P4B', 'B': 'P4A'}; P4 = 'DISK/paris4_places/build/pack'; PL = (f'{LB}/p4build/PLACES_P4.tsv', '0b05447fad2f04f44fe859b41484cbfc'); C = 48; Z0 = np.zeros((160, 160), bool)
def wig(K):
    c = max(cv2.findContours(np.pad(K, 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); q = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[c, c[:1]], axis=0).T))]; n = max(int(round(q[-1] * 2)), 16)
    p = np.stack([np.interp(np.arange(n) * q[-1] / n, q, np.r_[c[:, j], c[0, j]]) for j in (0, 1)], 1)          # even steps of ~.5 px along the contour
    L = [np.hypot(*(np.roll(u, -1, 0) - u).T).sum() for u in (ndi.gaussian_filter1d(p, s * 2, axis=0, mode='wrap') for s in (1., 3.))]; return float(np.log(L[0] / L[1]))
st = lambda K: (ST.sol(K), wig(K))
def tile(K): ys, xs = np.nonzero(K); k = K[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; T = np.zeros((160, 160), bool); y, x = (160 - k.shape[0]) // 2, (160 - k.shape[1]) // 2; T[y:y + k.shape[0], x:x + k.shape[1]] = k; return T
def bite(K, r, rng): ed = np.argwhere(K & ~ndi.binary_erosion(K)); y, x = ed[rng.integers(len(ed))]; Y, X = np.mgrid[:160, :160]; return dv.own_comp(K & ((Y - y) ** 2 + (X - x) ** 2 > r * r))
def turned(K, s, th, ro): o = dv.transform(K, Z0, s, th, 0, ro=ro); return dv.own_comp(np.pad(o[0], 2))
def fit(Ks, g, SR, SS, seed, truth=None):
    """-> dict: per Ro the mean changes with place-cluster intervals, J, area, cut kept; the pick"""
    r = np.random.default_rng(seed); tr = [[(float(np.exp(r.uniform(-SS, SS))), float(r.uniform(-SR, SR))) for _ in range(NT)] for _ in Ks]; S0 = np.array([st(K) for K in Ks]); sd = S0.std(0); BK = [bite(K, 3., r) for K in Ks]; b0 = np.array([ST.sol(K) for K in BK]) - S0[:, 0]
    u, j = np.unique(g, return_inverse=True); W = np.random.default_rng(1).integers(0, len(u), (1000, len(u))); m = np.bincount(j); out = dict(n=len(Ks), places=len(u), sd=sd.tolist(), grid={}); X = {}
    for ro in GRID:
        x = []; ar = []; bt = []
        for K, B, T in zip(Ks, BK, tr): q = [turned(K, s, th, ro) for s, th in T]; x.append(np.mean([st(k) for k in q], 0)); ar.append(np.mean([k.sum() / K.sum() / s ** 2 for k, (s, _) in zip(q, T)]) - 1); bt.append(ST.sol(turned(B, *T[0], ro)) - ST.sol(q[0]))
        X[ro] = d = np.array(x) - S0; bs = np.stack([np.bincount(j, d[:, i])[W].sum(1) / m[W].sum(1) for i in (0, 1)], 1); z = d.mean(0)
        out['grid'][str(ro)] = dict(dS1=float(z[0]), S1_lo=float(np.quantile(bs[:, 0], .025)), S1_hi=float(np.quantile(bs[:, 0], .975)), dS2=float(z[1]), S2_lo=float(np.quantile(bs[:, 1], .025)), S2_hi=float(np.quantile(bs[:, 1], .975)), J=float(((z / sd) ** 2).sum()), dA=float(np.mean(ar)), cut_kept=float(np.mean(bt) / b0.mean()))
    OK_ = [ro for ro in GRID if ro == 0 or (abs(out['grid'][str(ro)]['dA']) <= .01 and out['grid'][str(ro)]['cut_kept'] >= .70)]; out['allowed'] = OK_          # guards
    pk = lambda M: min(OK_, key=lambda ro: float(((X[ro][M].mean(0) / sd) ** 2).sum())); out['pick'] = pk(np.ones(len(Ks), bool)); out['pick_split'] = [pk(np.isin(j, np.arange(a, len(u), 2))) for a in (0, 1)]
    out['pick_boot'] = np.quantile([min(OK_, key=lambda ro: float(((np.stack([np.bincount(j, X[ro][:, i])[w].sum() for i in (0, 1)]) / m[w].sum() / sd) ** 2).sum())) for w in W[:300]], [.025, .5, .975]).tolist()
    if truth is not None: d = np.array([np.mean([st(dv.own_comp(ST.draw(f, th, s, c))) for s, th in T], 0) for (f, c), T in zip(truth, tr)]) - S0; out['truth'] = dict(dS1=float(d[:, 0].mean()), dS2=float(d[:, 1].mean())); E = {ro: np.mean([(lambda o, t: ((lambda F: F[160:320, 160:320] ^ t)(canvas(o))).sum() / ST.edge(t))(dv.transform(K, Z0, *T[0], 0, ro=ro), ST.draw(f, T[0][1], T[0][0], c)) for K, (f, c), T in zip(Ks, truth, tr)]) for ro in GRID}; out['err'] = {str(k): float(v) for k, v in E.items()}
    return out
def canvas(o): F = np.zeros((480, 480), bool); F[o[2][0]:o[2][0] + o[0].shape[0], o[2][1]:o[2][1] + o[0].shape[1]] = o[0]; return F
def show(nm, o):
    print('allowed', o['allowed']); print(f'{nm}: n {o["n"]} places {o["places"]} | pick Ro {o["pick"]} (halves {o["pick_split"]}, bootstrap {o["pick_boot"]})' + (f' | truth dS1 {o["truth"]["dS1"]:+.4f} dS2 {o["truth"]["dS2"]:+.4f}' if 'truth' in o else ''))
    for k, v in o['grid'].items(): print(f'  Ro {k:4s} dS1 {v["dS1"]:+.4f} [{v["S1_lo"]:+.4f}, {v["S1_hi"]:+.4f}]  dS2 {v["dS2"]:+.4f} [{v["S2_lo"]:+.4f}, {v["S2_hi"]:+.4f}]  J {v["J"]:.4f}  area {v["dA"]:+.4f}  3 px cut kept {v["cut_kept"]:.2f}' + (f'  err {o["err"][k]:.3f}' if 'err' in o else ''))
def fit_place(p): return int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
def real(half):
    md5f(PL[0]) == PL[1] or stop('PLACES_P4'); s = json.load(open(f'{P4}/STORES.json'))['stores']; sv, T, PP = (np.load(f'{P4}/{n}_0.npy', mmap_mode='r') for n in ('sv', 't', 'pap')); K_, G = [], []
    for wn, pl in sorted({(r['win'], r['place']) for r in csv.DictReader(open(PL[0]), delimiter='\t') if r['half'] == half and fit_place(r['place'])}):
        i = s[wn][1]; t = np.asarray(T[i]); pap = np.unpackbits(np.asarray(PP[i]), axis=-1).astype(bool)[:, :t.shape[1]]; ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); vz = (np.asarray(sv[i]) == 0).mean(0)
        for c in range(1, n + 1):
            K = (lab == c) & pap
            if K.sum() < 100 or np.median(t[lab == c]) >= 208 or vz[K].mean() >= .01: continue
            ys, xs = np.nonzero(K)
            if ys.min() < C or xs.min() < C or ys.max() >= t.shape[0] - C or xs.max() >= t.shape[1] - C or np.ptp(ys) > 88 or np.ptp(xs) > 88: continue
            K_.append(tile(dv.own_comp(K))); G.append(pl)
    return K_, np.array(G)
if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'dry':
        R = {}
        for fam in (sys.argv[2],):
            r = np.random.default_rng([77, len(fam)]); Ks, F = [], []
            while len(Ks) < 250:
                f = ST.shape(r, fam); K = ST.draw(f, 0, 1, (79.5, 79.5))
                if K.sum() < 120 or K[:14].any() or K[-14:].any() or K[:, :14].any() or K[:, -14:].any() or dv.own_comp(K).sum() != K.sum(): continue
                ys, xs = np.nonzero(K); Ks.append(K); F.append((f, (float(xs.mean()), float(ys.mean()))))
            R[fam] = fit(Ks, np.arange(250).astype(str), 30., .1, 5, truth=F); show(fam, R[fam])
        json.dump(dict(code=md5f(__file__), dv=md5f(dv.__file__), res=R), open(f'{HERE}/out/FIT_DRY_{sys.argv[2]}.json', 'w'), indent=1)
    elif len(sys.argv) == 5 and sys.argv[1] == 'fit' and sys.argv[2] in HALF and sys.argv[3] == '--yes' and sys.argv[4].startswith('2026-12-2'):
        side = sys.argv[2]; f = f'{HERE}/out/FIT_RO_{side}.json'; os.path.exists(f) and stop('exists: one reading'); D = json.load(open(f'{HERE}/dials/DIALS_{side}_v2off.json'))['dials']; Ks, g = real(HALF[side]); o = fit(Ks, g, D['SR'], D['SS'], 2112); show(f'side {side}, real {HALF[side]} letters of the fit places', o)
        json.dump(dict(side=side, half=HALF[side], ext_yes=sys.argv[4], code=md5f(__file__), dv=md5f(dv.__file__), synth=md5f(ST.__file__), **o), open(f, 'w'), indent=1); print(f, md5f(f))
    else: sys.exit(__doc__)
