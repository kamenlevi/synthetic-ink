"""lab inkphys nps.py: is the metadata transfer function what the real SVs show? Noise power spectrum (NPS) of AIR patches (no papyrus, no ink) in SV layers.
Prediction (noise path, no propagation term): NPS3D(k) = |k_perp| * |D(k) P(k) U(k)|^2 (FBP ramp perpendicular to the rotation axis), sliced by the SV (one layer, trilinear / Paris4 resample),
folded into the SV's 9.362 um band. The rotation axis lies in the SV plane (scroll axis ~ vertical); which in-plane SV axis it is is fitted (two orientations), as is the scintillator blur sD.
Controls first: synthetic noise generated through the chain with KNOWN sD (green = recovered), and planted wrong chains (unsharp off; db 2000) = red (fit clearly worse / sD off).
Data: TR2 side = cgen5 pack fold-0 TRAIN windows of PHerc0139 / PHerc0814 (0211's protocol); Paris4 = P4B windows (training side for Part A / v3). Air patch = 32x32 px, no zero px, |mean - air| < 6, sd < 9.
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as TF

VS = TF.VS; NP = 32
CG = 'LABS/first_painters/data/cgen5/pack'
P4 = 'DISK/paris4_places/build/pack'
PLACES = 'LABS/p4build/PLACES_P4.tsv'

def chain_A(k, S, sD):
    """noise-path amplitude at the reconstruction voxel: detector aperture, scintillator, Paganin, unsharp, FBP linear interpolation"""
    lam = TF.HC / S['E'] * 1e-10; a = S['db'] * lam * S['z'] * np.pi * 1e12; s_um = S['sig'] * S['p']
    return (np.sinc(k * S['p']) * np.exp(-2 * np.pi ** 2 * sD ** 2 * k ** 2) / (1 + a * k ** 2) * (1 + S['c'] * (1 - np.exp(-2 * np.pi ** 2 * s_um ** 2 * k ** 2))) * np.sinc(k * S['p']) ** 2)

def predict_nps2d(S, sD, axis_v, n=NP, nkn=241):
    """predicted 2D NPS on the n x n patch DFT grid (cycles / SV px), axis_v = which patch axis (0 rows, 1 cols) is the rotation axis"""
    p = S['p']; fr = np.fft.fftfreq(n, VS)  # cycles/um on the SV grid
    out = np.zeros((n, n))
    rec_nyq = 0.5 / p
    if S['pipe'] == 'trilinear9362':
        kn = np.linspace(-rec_nyq, rec_nyq, nkn); dkn = kn[1] - kn[0]
        for i, ky in enumerate(fr):
            for j, kx in enumerate(fr):
                kv, ku = (ky, kx) if axis_v == 0 else (kx, ky)
                k = np.sqrt(ku ** 2 + kv ** 2 + kn ** 2); rho = np.sqrt(ku ** 2 + kn ** 2)
                g = rho * chain_A(k, S, sD) ** 2 * np.sinc(kn * VS) ** 4
                out[i, j] = g.sum() * dkn * np.sinc(ky * VS) ** 4 * np.sinc(kx * VS) ** 4
        return out
    # Paris4: recon at 2.4 um; depth = trilinear at 2.4 + 9.362 box; in-plane 4x4 mean + bilinear, folded into the 9.362 band
    kn = np.linspace(-rec_nyq, rec_nyq, nkn); dkn = kn[1] - kn[0]
    M = int(np.ceil(rec_nyq * VS)) + 1
    for i, ky in enumerate(fr):
        for j, kx in enumerate(fr):
            tot = 0.0
            for my in range(-M, M + 1):
                for mx in range(-M, M + 1):
                    Ky, Kx = ky + my / VS, kx + mx / VS
                    if abs(Ky) > rec_nyq or abs(Kx) > rec_nyq: continue
                    kv, ku = (Ky, Kx) if axis_v == 0 else (Kx, Ky)
                    k = np.sqrt(ku ** 2 + kv ** 2 + kn ** 2); rho = np.sqrt(ku ** 2 + kn ** 2)
                    g = rho * chain_A(k, S, sD) ** 2 * (np.sinc(kn * p) ** 2 * np.sinc(kn * VS)) ** 2
                    tot += g.sum() * dkn * (np.sinc(Ky * 9.6) * np.sinc(Kx * 9.6)) ** 2
            out[i, j] = tot * np.sinc(ky * VS) ** 4 * np.sinc(kx * VS) ** 4
    return out

WIN = np.outer(np.hanning(NP), np.hanning(NP))
def nps_of_patches(P):
    P = P - P.mean(axis=(1, 2), keepdims=True)
    F = np.fft.fft2(P * WIN); return (np.abs(F) ** 2).mean(0) / (WIN ** 2).sum()

def rad_bins(n=NP, nb=8):
    f = np.fft.fftfreq(n); FY, FX = np.meshgrid(f, f, indexing='ij'); R = np.sqrt(FY ** 2 + FX ** 2)
    edges = np.linspace(0.03, 0.5, nb + 1); return [(R >= a) & (R < b) for a, b in zip(edges[:-1], edges[1:])], edges

def axis_ratio(N):
    """high-frequency power along patch axis 0 vs axis 1 (|f| in .25-.5 on one axis, |f| < .1 on the other)"""
    f = np.abs(np.fft.fftfreq(NP)); FY, FX = np.meshgrid(f, f, indexing='ij')
    a0 = N[(FY >= .25) & (FX < .1)].mean(); a1 = N[(FX >= .25) & (FY < .1)].mean(); return float(a0 / a1)

def windowed_expect(S, sD, axis_v):
    """expected Hann-windowed periodogram on the NP grid: covariance from the predicted NPS on a 4x finer-in-extent grid, times the window autocorrelation"""
    big = 4 * NP; Sb = predict_nps2d(S, sD, axis_v, n=big)
    c = np.real(np.fft.ifft2(Sb)) * big * big / (big * big)      # covariance at integer lags (periodic over 128)
    lags = np.arange(-(NP - 1), NP)
    cw = c[np.ix_(lags % big, lags % big)]
    aw = np.zeros((2 * NP - 1, 2 * NP - 1)); W = WIN
    for dy in lags:
        for dx in lags:
            a = W[max(0, dy):NP + min(0, dy), max(0, dx):NP + min(0, dx)]; b = W[max(0, -dy):NP + min(0, -dy), max(0, -dx):NP + min(0, -dx)]
            aw[dy + NP - 1, dx + NP - 1] = (a * b).sum()
    G = cw * aw / (W ** 2).sum()
    f = np.fft.fftfreq(NP); E = np.exp(-2j * np.pi * np.outer(f, lags))
    return np.real(E @ G @ E.T)

def fit(Nmeas, S, sDs, preds=None):
    bins, _ = rad_bins(); rows = []
    for sD in sDs:
        for av in (0, 1):
            Np = windowed_expect(S, sD, av) if preds is None else preds[(sD, av)]
            m = np.array([Nmeas[b].mean() for b in bins]); p = np.array([Np[b].mean() for b in bins])
            lr = np.log(m) - np.log(p); c = lr.mean(); rms = float(np.sqrt(np.mean((lr - c) ** 2)))
            rows.append(dict(sD=sD, axis_v=av, rms_log=rms, shape_meas=(m / m[0]).round(4).tolist(), shape_pred=(p / p[0]).round(4).tolist(),
                             axis_ratio_meas=axis_ratio(Nmeas), axis_ratio_pred=axis_ratio(Np)))
    am = axis_ratio(Nmeas)
    for r_ in rows: r_['orient_consistent'] = bool((r_['axis_ratio_pred'] - 1) * (am - 1) > 0)
    return sorted(rows, key=lambda r: (not r['orient_consistent'], r['rms_log']))

def synth_patches(S, sD, axis_v, npatch=400, seed=7):
    """noise with exactly the predicted 2D NPS (Gaussian, random phase) -> patches; used to check the estimator + fit recover sD"""
    rng = np.random.default_rng(seed); big = 4 * NP
    Np = predict_nps2d(S, sD, axis_v, n=big)
    out = []
    for _ in range(npatch // 16):
        w = rng.standard_normal((big, big)) + 1j * rng.standard_normal((big, big))
        f = np.real(np.fft.ifft2(w * np.sqrt(Np))) * big
        out += [f[y:y + NP, x:x + NP] for y in range(0, big, NP) for x in range(0, big, NP)]
    return np.array(out)

def air_patches(sv, idxs, air, maxp=1500):
    out = []
    for i in idxs:
        for l in (0, 1, 15, 16):
            a = np.asarray(sv[i][l]).astype(np.float32); H, W = a.shape
            P = a[:H // NP * NP, :W // NP * NP].reshape(H // NP, NP, W // NP, NP).transpose(0, 2, 1, 3).reshape(-1, NP, NP)
            ok = ((P == 0).sum((1, 2)) == 0) & (np.abs(P.mean((1, 2)) - air) < 6) & (P.std((1, 2)) < 9)
            out.append(P[ok])
        if sum(len(o) for o in out) >= maxp: break
    return np.concatenate(out) if out else np.zeros((0, NP, NP))

if __name__ == '__main__':
    od = sys.argv[1] if len(sys.argv) > 1 else 'out'; os.makedirs(od, exist_ok=True)
    res = dict(note=__doc__.split('\n')[0])
    S0, SP = TF.SCANS['0211'], TF.SCANS['PARIS4']
    SDS0 = [0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0]; SDSP = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
    print('precomputing predictions...', flush=True)
    pre0 = {(sD, av): windowed_expect(S0, sD, av) for sD in SDS0 for av in (0, 1)}
    # ---------------- controls (synthetic)
    C = {}
    syn = synth_patches(S0, 6.0, 1); r = fit(nps_of_patches(syn), S0, SDS0, pre0)[0]
    C['C1_recover_0211_sD6_axis1'] = dict(best=r, green=bool(r['sD'] == 6.0 and r['axis_v'] == 1))
    syn2 = synth_patches(S0, 2.0, 0, seed=8); r2 = fit(nps_of_patches(syn2), S0, SDS0, pre0)[0]; C['C2_recover_0211_sD2_axis0'] = dict(best=r2, green=bool(r2['sD'] == 2.0 and r2['axis_v'] == 0))
    S_noU = dict(S0, c=0.0); syn = synth_patches(S_noU, 6.0, 1); rr = fit(nps_of_patches(syn), S0, SDS0, pre0)
    C['P1_planted_unsharp_off'] = dict(best=rr[0], red=bool(rr[0]['rms_log'] > 3 * r['rms_log'] + 0.02 or rr[0]['sD'] != 6.0))
    S_db = dict(S0, db=2000.0); syn = synth_patches(S_db, 6.0, 1); rr2 = fit(nps_of_patches(syn), S0, SDS0, pre0)
    C['P2_planted_db2000'] = dict(best=rr2[0], red=bool(rr2[0]['rms_log'] > 3 * r['rms_log'] + 0.02 or rr2[0]['sD'] != 6.0))
    for k, v in C.items(): print('CONTROL', k, {kk: vv for kk, vv in v.items() if kk != 'best'}, 'best sD', v['best']['sD'], 'axis', v['best']['axis_v'], 'rms_log', round(v['best']['rms_log'], 4))
    res['controls'] = C
    if '--controls-only' in sys.argv:
        json.dump(res, open(os.path.join(od, 'NPS_CONTROLS.json'), 'w'), indent=1); sys.exit(0)
    # ---------------- TR2 side (0211 protocol)
    sv = np.load(f'{CG}/sv_0.npy', mmap_mode='r'); st = json.load(open(f'{CG}/STORES.json'))['stores']; man = {w['win']: w for w in json.load(open(f'{CG}/MANIFEST_V5.json'))['windows']}
    for samp in ('PHerc0139', 'PHerc0814'):
        idx = sorted(v[1] for k, v in st.items() if v[0] == '0' and man[k]['sample'] == samp and man[k]['fold'] == 0 and man[k]['part'] == 'train')
        P = air_patches(sv, idx, 43.7)
        N = nps_of_patches(P); f = fit(N, S0, SDS0, pre0)
        res[f'TR2_{samp}'] = dict(windows=len(idx), patches=int(len(P)), air_mean=float(P.mean()), air_sd=float(P.std()), fit=f[:6])
        print(samp, 'windows', len(idx), 'patches', len(P), 'air mean/sd', round(float(P.mean()), 2), round(float(P.std()), 2), '| best', {k: f[0][k] for k in ('sD', 'axis_v', 'rms_log', 'axis_ratio_meas', 'axis_ratio_pred')})
        print('   meas shape', f[0]['shape_meas']); print('   pred shape', f[0]['shape_pred'])
        noU = fit(N, dict(S0, c=0.0), [6.0, 12.0])[0]; print('   same data, chain with unsharp OFF: rms_log', round(noU['rms_log'], 4), 'sD', noU['sD'])
        res[f'TR2_{samp}']['alt_unsharp_off'] = noU
    # ---------------- Paris4 P4B
    import csv
    half = {r['win']: r['half'] for r in csv.DictReader(open(PLACES), delimiter='\t')}
    svp = np.load(f'{P4}/sv_0.npy', mmap_mode='r'); stp = json.load(open(f'{P4}/STORES.json'))['stores']
    idxB = sorted(v[1] for k, v in stp.items() if half.get(k) == 'P4B')
    # air level for Paris4 SVs is not known a priori: take the mode of low-sd patch means in the outer layers of the first windows
    a = np.asarray(svp[idxB[0]][0]).astype(np.float32); Pq = a[:1024, :1024].reshape(32, NP, 32, NP).transpose(0, 2, 1, 3).reshape(-1, NP, NP)
    lo = Pq[((Pq == 0).sum((1, 2)) == 0) & (Pq.std((1, 2)) < 9)]
    airP = float(np.median(lo.mean((1, 2)))) if len(lo) else float('nan')
    preP = {(sD, av): windowed_expect(SP, sD, av) for sD in SDSP for av in (0, 1)}
    P = air_patches(svp, idxB, airP); N = nps_of_patches(P); f = fit(N, SP, SDSP, preP)
    res['P4B'] = dict(windows=len(idxB), patches=int(len(P)), air_level_used=airP, air_mean=float(P.mean()) if len(P) else None, fit=f[:6])
    print('P4B windows', len(idxB), 'patches', len(P), 'air level', round(airP, 2), '| best', {k: f[0][k] for k in ('sD', 'axis_v', 'rms_log', 'axis_ratio_meas', 'axis_ratio_pred')})
    print('   meas shape', f[0]['shape_meas']); print('   pred shape', f[0]['shape_pred'])
    # cross: TR2 data against the Paris4 chain (expected worse) = a natural planted difference
    N0 = nps_of_patches(air_patches(sv, sorted(v[1] for k, v in st.items() if v[0] == '0' and man[k]['sample'] == 'PHerc0139' and man[k]['fold'] == 0 and man[k]['part'] == 'train'), 43.7))
    x = fit(N0, SP, SDSP, preP)[0]; res['cross_TR2_on_P4chain'] = x; print('cross: 0139 air under the Paris4 chain: rms_log', round(x['rms_log'], 4), 'sD', x['sD'])
    json.dump(res, open(os.path.join(od, 'NPS.json'), 'w'), indent=1); print('wrote', os.path.join(od, 'NPS.json'))
