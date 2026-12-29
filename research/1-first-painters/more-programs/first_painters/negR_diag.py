"""Report-only (round-6 dev): where is the negative residual mass of the bank, and which voxels end below 0 after composition?
Sample: every 6th component of BANK INDEX (sources = public TRAIN windows in D1ROOT). Per component: R (28,h,w), W, mask; B_s = sv - R / W (W > .05).
Classes: layer (public 6..21; 'above' l <= 11, 'at' 12..15, 'below' >= 16 relative to the surface 13.5), position (core = mask eroded 2 px; edge =
mask boundary +- 2 px; halo = rest of W > 0). Composition test: the component replanted (rot 0, a 1, single weighting, as gen) into a TARGET window
(the next sampled component's source window, a seeded random spot with the halo inside teacher-blank papyrus), out = blk + W (B_t - blk) + R.
"""
import sys, os, json, zlib
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen_v07dev as g
ROOT, BANK, OUT = sys.argv[1:4]; I = json.load(open(f'{BANK}/INDEX.json')); D = I['npz_dir']; items = I['items'][::6]
rng = np.random.default_rng(zlib.crc32(b'negR')); C = {}
def win(w):
    if w not in C:
        if len(C) > 3: C.pop(next(iter(C)))
        t = np.load(f'{ROOT}/{w}/truth.npy'); pap = np.load(f'{ROOT}/{w}/pap.npy').astype(bool)
        C[w] = (np.load(f'{ROOT}/{w}/sv.npy'), (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap)
    return C[w]
LC = lambda l: 'above' if l <= 11 else ('at' if l <= 15 else 'below')
acc = {k: {} for k in ('negR', 'allR', 'zero', 'allcomp')}
def add(kind, key, vals):
    a = acc[kind].setdefault(key, []); a.append(vals)
for k, it in enumerate(items):
    with np.load(f"{D}/{it['name']}.npz") as z: R = z['R'].astype(np.float32); W = z['weight'].astype(np.float32); m = z['mask']; y0, x0 = int(z['y0']), int(z['x0'])
    h, w = m.shape; sv_s = win(it['win'])[0][:, y0:y0 + h, x0:x0 + w].astype(np.float32); ok = W > .05
    er = ndi.binary_erosion(m, iterations=2); edge = ndi.binary_dilation(m, iterations=2) & ~er; pos = np.where(er, 0, np.where(edge, 1, 2))   # 0 core 1 edge 2 halo
    Bs = np.where(ok[None], sv_s - R / np.maximum(W, 1e-3)[None], np.nan)
    tw = items[(k + 1) % len(items)]['win']; tsv, tal = win(tw); H_, W_ = tal.shape; dl = ok; place = None
    for _ in range(60):
        yy, xx = int(rng.integers(0, H_ - h)), int(rng.integers(0, W_ - w))
        if tal[yy:yy + h, xx:xx + w][dl].mean() >= .98: place = (yy, xx); break
    if place: Bt = g.lowpass_t(tsv.astype(np.float32), dl, place[0], place[1], 12.0); blk = tsv[:, place[0]:place[0] + h, place[1]:place[1] + w].astype(np.float32); out = blk + W[None] * (Bt - blk) + R
    for l in range(6, 22):
        for p in range(3):
            s = ok & (pos == p)
            if not s.any(): continue
            r = R[l][s]; neg = r < -30; key = (LC(l), p)
            add('allR', key, [s.sum(), neg.sum(), 0, 0, 0])
            if neg.any(): add('negR', key, [neg.sum(), float(sv_s[l][s][neg].mean()), float(Bs[l][s][neg].mean()), float(np.median(sv_s[l][s])), float((sv_s[l][s][neg] < 30).mean())])
            if place:
                o = out[l][s]; zz = o < 0; add('allcomp', key, [s.sum(), zz.sum(), 0, 0, 0])
                if zz.any(): add('zero', key, [zz.sum(), float(Bt[l][s][zz].mean()), float(Bs[l][s][zz].mean()), float(sv_s[l][s][zz].mean()), float(R[l][s][zz].mean())])
    if k % 50 == 0: print(k, len(items), flush=True)
res = {}
PN = ['core', 'edge', 'halo']
tot_neg = sum(np.sum([v[0] for v in a]) for a in acc['negR'].values()); tot_zero = sum(np.sum([v[0] for v in a]) for a in acc['zero'].values())
for (lc, p), a in sorted(acc['allR'].items()):
    a = np.array(a); n = a[:, 0].sum(); nn = a[:, 1].sum(); key = f'{lc}/{PN[p]}'
    r = dict(n_vox=int(n), negR_frac=float(nn / n), share_of_negR=float(nn / max(tot_neg, 1)))
    if (lc, p) in acc['negR']:
        b = np.array(acc['negR'][(lc, p)]); wts = b[:, 0]
        r.update(negR_sv_src_mean=float(np.average(b[:, 1], weights=wts)), negR_Bs_mean=float(np.average(b[:, 2], weights=wts)), sv_src_median_all=float(np.average(b[:, 3], weights=wts)),
                 negR_sv_src_below30=float(np.average(b[:, 4], weights=wts)))
    if (lc, p) in acc['allcomp']:
        c = np.array(acc['allcomp'][(lc, p)]); r['zero_frac'] = float(c[:, 1].sum() / c[:, 0].sum())
    if (lc, p) in acc['zero']:
        z = np.array(acc['zero'][(lc, p)]); wz = z[:, 0]; r.update(share_of_zero=float(wz.sum() / max(tot_zero, 1)), zero_Bt=float(np.average(z[:, 1], weights=wz)),
                                                                     zero_Bs=float(np.average(z[:, 2], weights=wz)), zero_sv_src=float(np.average(z[:, 3], weights=wz)), zero_R=float(np.average(z[:, 4], weights=wz)))
    res[key] = r; print(key, json.dumps({k: round(v, 3) for k, v in r.items()}))
json.dump(dict(doc=__doc__, n_components=len(items), result=res), open(OUT, 'w'), indent=1)
