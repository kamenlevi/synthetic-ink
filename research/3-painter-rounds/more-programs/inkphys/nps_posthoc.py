"""POST HOC (decides nothing): which extra blur would the TR2 / P4B air NPS need? Bins 2..8 only (drops f < .09 c/px, where smooth air gradients live), sD up to 40 um, both orientations."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as TF, nps as NS
S0, SP = TF.SCANS['0211'], TF.SCANS['PARIS4']
CG = NS.CG; sv = np.load(f'{CG}/sv_0.npy', mmap_mode='r'); st = json.load(open(f'{CG}/STORES.json'))['stores']; man = {w['win']: w for w in json.load(open(f'{CG}/MANIFEST_V5.json'))['windows']}
idx = sorted(v[1] for k, v in st.items() if v[0] == '0' and man[k]['sample'] == 'PHerc0139' and man[k]['fold'] == 0 and man[k]['part'] == 'train')
P = NS.air_patches(sv, idx, 43.7); N = NS.nps_of_patches(P)
bins, edges = NS.rad_bins(); m = np.array([N[b].mean() for b in bins])
print('0139 air NPS radial (abs):', np.round(m, 4).tolist(), 'edges', np.round(edges, 3).tolist())
# plain high-pass check: patch-mean-plane removed
Y, X = np.mgrid[:NS.NP, :NS.NP]; A = np.stack([np.ones(NS.NP * NS.NP), Y.ravel(), X.ravel()], 1)
Pr = P.reshape(len(P), -1); coef = np.linalg.lstsq(A, Pr.T, rcond=None)[0]; Pd = (Pr - (A @ coef).T).reshape(P.shape)
Nd = NS.nps_of_patches(Pd); md = np.array([Nd[b].mean() for b in bins]); print('  plane-detrended:', np.round(md, 4).tolist())
res = []
for c in (4.0, 0.0):
    for sD in (0, 4, 8, 12, 16, 20, 25, 30, 40):
        for av in (0, 1):
            E = NS.windowed_expect(dict(S0, c=c), float(sD), av); p = np.array([E[b].mean() for b in bins])
            lr = np.log(md[1:]) - np.log(p[1:]); rms = float(np.sqrt(np.mean((lr - lr.mean()) ** 2)))
            res.append((rms, c, sD, av, NS.axis_ratio(E)))
res.sort(); print('  best (rms_log bins 2-8, c, sD, axis_v, axis_ratio_pred):', [tuple(round(x, 3) if isinstance(x, float) else x for x in r) for r in res[:6]], '| meas axis ratio', round(NS.axis_ratio(Nd), 3))
# an additional isotropic Gaussian blur on the SV grid (e.g. rendering) instead of sD
f = np.fft.fftfreq(NS.NP); FY, FX = np.meshgrid(f, f, indexing='ij'); R2 = FY ** 2 + FX ** 2
res2 = []
for sD in (0, 4, 8):
    for av in (0, 1):
        E = NS.windowed_expect(S0, float(sD), av)
        for g in (0.3, 0.5, 0.7, 0.9, 1.1, 1.4):
            p = np.array([(E * np.exp(-4 * np.pi ** 2 * g ** 2 * R2))[b].mean() for b in bins])
            lr = np.log(md[1:]) - np.log(p[1:]); res2.append((float(np.sqrt(np.mean((lr - lr.mean()) ** 2))), sD, av, g))
res2.sort(); print('  extra SV-grid Gaussian blur g (px) [rms, sD, axis, g]:', [tuple(round(x, 3) if isinstance(x, float) else x for x in r) for r in res2[:5]])
