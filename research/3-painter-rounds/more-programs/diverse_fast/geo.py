"""lab diverse geo.py: the SHAPE dials' range pick from geometry only (no paint, no world build). For one side:
  side A (Part A, mirror): items' outlines from HOSTS_P4M (44d5a369) lab, real = P4B letters (T_P4_VC_P4B cd2ef462), bands = BANDS_VARIETY.json rows / diversity 'P4B';
  side B (Part B, tonight): items' outlines from HOSTS_P4 (8c659055) lab, real = P4A letters (T_P4_VC_P4A 9dc74c58), bands 'P4A'.
Draws N letters per grid point with dv.draw_shape (the painter's own function) on a geometry seed (GSEED; never the painter's streams), measures them as lab variety does
(basics.shape_stats on the own component; variety.canon / variety.diversity / variety.w90 / variety.axsd) and grades each against the side's real band.
PICK RULE (PF0_DIVERSE): among grid points whose 5 clean rows (K area, box h, box w, stroke width W90; orientation axial SD) AND diversity near-copy / NN median all read GREEN, the one
with the smallest sum over those 7 rows of |sim - real point| / M (M = the row's materiality = half the band width); none GREEN -> shapes stay as Round 2 (SP / SS / SR / SW off) and READY says so.
"""
import os, sys, json, time, hashlib, argparse
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
LB = 'LABS/'; HERE = f'{LB}/diverse_fast'; sys.path[:0] = [HERE, f'{LB}/variety', f'{LB}/basics']
import numpy as np, cv2
cv2.setNumThreads(4)
import dv, variety as VA, basics as BA
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
SIDE = {'A': dict(hosts=(f'{LB}/p4mirror/big/HOSTS_P4M.npz', '44d5a369fed4ccd6b6ce1483e554a3f4'), real='P4B'),
        'B': (None)}
ITEMS = ('DISK/prizes_renders/the painter lab/a3main/ink_0B/ITEMS3_0B.npz', None)
GSEED, MIN = 28102, 60
GRID = dict(SP=(False, True), SS=(0.0, 0.1, 0.2, 0.3), SR=(0.0, 15.0, 30.0, 45.0), SW=(0.0, 1.5, 3.0))
ROWS5 = ['K area (px)', 'K box h (px)', 'K box w (px)', 'stroke width (px)', 'orientation (axial circular SD, deg)']
def real_areas(half):
    f, m = VA.TF[half]; md5f(f) == m or sys.exit(f'{f} not {m}'); return [o['shape'][0] for o in json.load(open(f))['basics']]
def main():
    p = argparse.ArgumentParser(); p.add_argument('side', choices=['A', 'B']); p.add_argument('--n', type=int, default=1500); p.add_argument('--hosts'); p.add_argument('--hosts-md5'); a = p.parse_args()
    out = f'{HERE}/out/GEO_{a.side}.json'; os.path.exists(out) and sys.exit(f'{out} exists'); os.makedirs(f'{HERE}/out', exist_ok=True)
    if a.side == 'A': hf, hm = SIDE['A']['hosts']; half = 'P4B'
    else: hf, hm = a.hosts, a.hosts_md5; half = 'P4A'
    md5f(hf) == hm or sys.exit(f'{hf} is not {hm}'); Z = np.load(hf, allow_pickle=False); lab = np.asarray(Z['lab']); bins_ = np.load(ITEMS[0])['items'][:, 0]
    B = json.load(open(VA.BANDS)); R = B['rows'][half]; DV_ = B['diversity'][half]; bins = dv.area_bins(real_areas(half)); ok = dv.usable(lab, MIN); cum_all, pinfo = dv.pool_weights(lab, ok, bins)
    faint = np.flatnonzero(bins_ == 0); print(f'side {a.side}: real {half}, hosts {hm[:8]}, items {len(lab)}, usable {ok.sum()}, faint {len(faint)}; pool {pinfo}', flush=True)
    Mzero = lambda it: np.zeros((160, 160), bool); t0 = time.time(); res = []
    for SP in GRID['SP']:
        for SS in GRID['SS']:
            for SR in GRID['SR']:
                for SW in GRID['SW']:
                    D = dict(dv.OFF, SP=bins if SP else False, SS=SS, SR=SR, SW=SW); rg = np.random.default_rng([GSEED, int(SP), int(SS * 100), int(SR), int(SW * 10)]); S, C = [], []
                    while len(S) < a.n:
                        i0 = int(faint[rg.integers(len(faint))])
                        if (lab[i0] == 1).sum() < 2 * MIN: continue
                        g = dv.draw_shape(rg, D, lab, Mzero, cum_all, i0, MIN) if dv.shape_on(D) else (i0, None, None, None, None)
                        if g is None: continue
                        K = (lab[i0] == 1) if g[1] is None else g[1]; Ko = dv.own_comp(K); S.append(BA.shape_stats(Ko)); C.append(VA.canon(np.pad(Ko, 20)))
                    S = np.array(S, float); C = np.stack(C)
                    if not dv.shape_on(D):          # Round 2: repeats are the same outline -> unique ids by hash (as variety's table)
                        hs = [hashlib.md5(c.tobytes()).hexdigest() for c in C]; uh = {}; ids = np.array([uh.setdefault(h, len(uh)) for h in hs]); U = np.stack([C[np.flatnonzero(ids == u)[0]] for u in range(len(uh))])
                    else: U, ids = C, np.arange(len(C))
                    dvs = VA.diversity(U, ids); v = {ROWS5[0]: VA.w90(S[:, 0]), ROWS5[1]: VA.w90(S[:, 1]), ROWS5[2]: VA.w90(S[:, 2]), ROWS5[3]: VA.w90(S[:, 5]), ROWS5[4]: VA.axsd(S[:, 4]),
                                                    'near_copy': float(np.median(dvs['near_copy'])), 'nn_median': float(np.median(dvs['nn_median']))}
                    wd = {k: VA.word(x, R[k] if k in R else DV_[k]) for k, x in v.items()}; dist = sum(abs(x - (R[k] if k in R else DV_[k])['v']) / max((R[k] if k in R else DV_[k])['M'], 1e-9) for k, x in v.items())
                    g_ = all(w == 'GREEN' for w in wd.values()); res.append(dict(SP=SP, SS=SS, SR=SR, SW=SW, vals=v, words=wd, all_green=g_, dist=dist, p50=dict(area=float(np.median(S[:, 0])), h=float(np.median(S[:, 1])), stroke=float(np.nanmedian(S[:, 5])))))
                    print(f'SP {int(SP)} SS {SS:.1f} SR {SR:4.0f} SW {SW:.1f}: ' + ' '.join(f'{k[:10]} {x:.3f}{"" if wd[k] == "GREEN" else "*"}' for k, x in v.items()) + f'  dist {dist:.2f} {"GREEN" if g_ else ""}  {time.time() - t0:.0f} s', flush=True)
    G = [r for r in res if r['all_green']]; pick = min(G, key=lambda r: r['dist']) if G else None
    real = {k: (R[k] if k in R else DV_[k]) for k in res[0]['vals']}
    J = dict(side=a.side, half=half, hosts=hm, n=a.n, gseed=GSEED, grid=GRID, area_bins=bins, pool=pinfo, real=real, results=res, pick=pick, code=dict(geo=md5f(__file__), dv=md5f(dv.__file__), variety=md5f(VA.__file__)), bands=md5f(VA.BANDS))
    json.dump(J, open(out, 'w'), indent=1, default=float); print('PICK', None if pick is None else {k: pick[k] for k in ('SP', 'SS', 'SR', 'SW', 'dist')}, 'GEO', md5f(out), flush=True)
if __name__ == '__main__': main()
