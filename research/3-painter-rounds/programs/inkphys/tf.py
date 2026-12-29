"""lab inkphys tf.py: object -> surface-volume transfer function per scan, from each volume's public metadata.json processing block (PF0_INKPHYS.md).
No data are read except the metadata copies in dl_meta_1220/. Units: um, cycles/um.
H(k) = D(k) * F(k) * P(k) * U(k) * S(k)
  P  nabu Paganin           1 / (1 + db * lam * z * pi * k^2)
  F  TIE propagation        1 + r * db * lam * z * pi * k^2       (r = delta/beta of the ink contrast / db used; r = 1 -> F P = 1)
  U  nabu unsharp gaussian  1 + c * (1 - exp(-2 pi^2 (sigma p)^2 k^2))   ((1 + c) img - c G_sigma img)
  D  detector               sinc(k p) * exp(-2 pi^2 sD^2 k^2) * sinc(k p)^2   (pixel aperture, scintillator blur sD, FBP linear interpolation)
  S  SV pipeline            0211 / TR2: trilinear at 9.362 um (sinc^2 both axes); Paris4: x-y 4x4 mean at 2.4 um + bilinear at 9.362; depth trilinear at 2.4 + 9.362 um box
"""
import json, sys, os
import numpy as np

HC = 12.39842  # keV * Angstrom
RE = 2.8179403262e-15  # m

def sigma_kn(E_keV):
    e = E_keV / 510.99895
    a = (1 + e) / e ** 2 * (2 * (1 + e) / (1 + 2 * e) - np.log(1 + 2 * e) / e) + np.log(1 + 2 * e) / (2 * e) - (1 + 3 * e) / (1 + 2 * e) ** 2
    return 2 * np.pi * RE ** 2 * a  # m^2 per electron

def db_compton(E_keV):
    """delta/beta of a light-element material if all attenuation were Compton (upper bound; photo + coherent lower it by ~3-6 % at 78-113 keV for C/O)"""
    lam = HC / E_keV * 1e-10
    return 2 * RE * lam / sigma_kn(E_keV)

SCANS = {
    # name: energy keV, z m, pixel at phase step um, db used, unsharp c, unsharp sigma px, scintillator blur sD um (nominal, unknown), SV pipeline
    '0211': dict(E=113.0, z=1.2, p=9.362, db=1000.0, c=4.0, sig=1.2, sD=3.0, sD_range=[0.0, 3.0, 6.0], pipe='trilinear9362',
                 src='PHerc0211 PLACE metadata.json; identical block in PHerc0139 PLACE and PHerc0814 PLACE (= TR2 (i) letters)'),
    'PARIS4': dict(E=78.0, z=0.22, p=2.4, db=1000.0, c=4.0, sig=1.2, sD=1.5, sD_range=[0.0, 1.5, 3.0], pipe='p4_resample',
                   src='PHercParis4 PLACE (2.4um_PHerc-Paris4_B_HA, the full-scroll volume = paris4_places source_zarr esrf/20260311/2.4um_PHerc-Paris4_masked.zarr); SV resample p4_resample.py ec2fd700'),
    'PARIS4_ROI1_137keV_beside': dict(E=137.0, z=0.22, p=2.4, db=2000.0, c=5.0, sig=2.5, sD=1.5, sD_range=[0.0, 1.5, 3.0], pipe='p4_resample',
                   src='PHercParis4 PLACE ROI1 (20 mm only; not the reader windows\' source; beside)'),
}
VS = 9.362

def sinc(x): return np.sinc(x)  # numpy sinc = sin(pi x)/(pi x)

def H_scan(k, S, r, sD=None, parts=False):
    lam = HC / S['E'] * 1e-10  # m
    a = S['db'] * lam * S['z'] * np.pi * 1e12  # um^2 (k in cycles/um)
    k2 = k ** 2
    P = 1.0 / (1.0 + a * k2)
    F = 1.0 + r * a * k2
    s_um = S['sig'] * S['p']
    U = 1.0 + S['c'] * (1.0 - np.exp(-2 * np.pi ** 2 * s_um ** 2 * k2))
    sD = S['sD'] if sD is None else sD
    D = sinc(k * S['p']) * np.exp(-2 * np.pi ** 2 * sD ** 2 * k2) * sinc(k * S['p']) ** 2
    H = D * F * P * U
    return (H, dict(P=P, F=F, U=U, D=D, a_um2=a)) if parts else H

def H_sv(k, S, axis):
    """SV pipeline factor along one axis ('xy' or 'z')"""
    if S['pipe'] == 'trilinear9362':
        return sinc(k * VS) ** 2
    if axis == 'xy':
        return sinc(k * 9.6) * sinc(k * VS) ** 2      # 4x4 mean at 2.4 um, then bilinear at 9.362
    return sinc(k * 2.4) ** 2 * sinc(k * VS)          # trilinear at 2.4 um along the normal, then a 9.362 um box mean

def H_total(k, S, r, axis, sD=None):
    return H_scan(np.abs(k), S, r, sD) * H_sv(np.abs(k), S, axis)

def psf1d(S, r, axis, sD=None, dx=0.1, L=2000.0):
    """line/plane spread on a fine grid (um): the response to a unit-integral sheet; returns x, h (integral 1 = DC gain)"""
    n = int(round(L / dx)); x = (np.arange(n) - n // 2) * dx
    k = np.fft.fftfreq(n, dx)
    h = np.real(np.fft.fftshift(np.fft.ifft(H_total(k, S, r, axis, sD)))) / dx
    return x, h

def summary(name, S, r_list=(0.3, 0.6, 1.0, 1.3, 1.7, 2.0)):
    lam = HC / S['E'] * 1e-10
    out = dict(scan=name, source=S['src'], energy_keV=S['E'], z_m=S['z'], pixel_um=S['p'], db_used=S['db'], unsharp_coeff=S['c'], unsharp_sigma_px=S['sig'],
               unsharp_sigma_um=S['sig'] * S['p'], lambda_m=lam, sD_nominal_um=S['sD'], sD_unknown_range_um=S['sD_range'], sv_pipeline=S['pipe'])
    a = S['db'] * lam * S['z'] * np.pi * 1e12
    out['paganin_a_um2'] = a
    out['paganin_half_amplitude_period_um'] = float(np.sqrt(a))
    out['paganin_half_amplitude_period_SVvox'] = float(np.sqrt(a) / VS)
    out['paganin_kernel_length_L_um'] = float(np.sqrt(a) / (2 * np.pi))   # 3D kernel exp(-d/L)/(4 pi L^2 d); a plane gives exp(-|z|/L)/(2L)
    out['paganin_kernel_length_L_SVvox'] = float(np.sqrt(a) / (2 * np.pi) / VS)
    dbC = float(db_compton(S['E'])); out['db_true_lightelement_compton_bound'] = dbC
    out['r_physics_estimate'] = [round(0.94 * dbC / S['db'], 3), round(dbC / S['db'], 3)]
    out['r_note'] = 'r = (delta/beta of the ink-vs-papyrus contrast) / db_used. C/H/O contrast at these energies is Compton-dominated: r in the printed range (lower end = 6 % photo + coherent). A dense high-Z ink would give r < 1 (unproven either way for this ink).'
    kN = 0.5 / VS
    rows = []
    for r in r_list:
        k = np.linspace(0, kN, 2001)
        Hz = H_total(k, S, r, 'z'); Hxy = H_total(k, S, r, 'xy')
        Hs, parts = H_scan(k, S, r, parts=True)
        x, hz = psf1d(S, r, 'z'); _, hx = psf1d(S, r, 'xy')
        def lobes(xh, h):
            c = h.max(); i0 = np.argmax(h); neg = h.copy(); neg[np.abs(xh) < 1e-9] = 0
            j = np.argmin(h); fwhm = float(np.sum(h >= c / 2) * (xh[1] - xh[0]))
            return dict(peak_per_um=float(c), fwhm_um=fwhm, fwhm_SVvox=fwhm / VS, min_lobe_per_um=float(h[j]), min_lobe_at_um=float(abs(xh[j])), min_lobe_at_SVvox=float(abs(xh[j]) / VS),
                        neg_area=float(h[h < 0].sum() * (xh[1] - xh[0])))
        rows.append(dict(r=r, H_scan_max=float(Hs.max()), H_scan_argmax_cyc_per_SVvox=float(k[np.argmax(Hs)] * VS),
                         H_z_at=[[f, float(np.interp(f / VS, k, Hz))] for f in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)],
                         H_xy_at=[[f, float(np.interp(f / VS, k, Hxy))] for f in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)],
                         depth_psf=lobes(x, hz), inplane_lsf=lobes(x, hx)))
    out['by_r'] = rows
    out['freq_unit'] = 'cycles per SV voxel (9.362 um); 0.5 = SV Nyquist'
    return out

if __name__ == '__main__':
    od = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(od, exist_ok=True)
    for name, fn in (('0211', 'TF_0211.json'), ('PARIS4', 'TF_PARIS4.json'), ('PARIS4_ROI1_137keV_beside', 'TF_PARIS4_ROI1_beside.json')):
        s = summary(name, SCANS[name])
        json.dump(s, open(os.path.join(od, fn), 'w'), indent=1)
        print(name, 'a', round(s['paganin_a_um2']), 'um2; half-amp period', round(s['paganin_half_amplitude_period_um'], 1), 'um =', round(s['paganin_half_amplitude_period_SVvox'], 2), 'SV vox; L',
              round(s['paganin_kernel_length_L_um'], 2), 'um; db_true(C/H/O, Compton bound)', round(s['db_true_lightelement_compton_bound']), 'r', s['r_physics_estimate'])
        for row in s['by_r']:
            dz, dx = row['depth_psf'], row['inplane_lsf']
            print(f"  r {row['r']:.1f}: Hscan max {row['H_scan_max']:.2f} at {row['H_scan_argmax_cyc_per_SVvox']:.3f} c/vox | Hz@.05/.1/.2/.3 " +
                  ' '.join(f"{v:.2f}" for f, v in row['H_z_at'] if f in (0.05, 0.1, 0.2, 0.3)) +
                  f" | depth PSF fwhm {dz['fwhm_SVvox']:.2f} vox, min lobe {dz['min_lobe_per_um']/dz['peak_per_um']:+.3f} of peak at {dz['min_lobe_at_SVvox']:.2f} vox, neg area {dz['neg_area']:+.3f}" +
                  f" | xy fwhm {dx['fwhm_SVvox']:.2f} vox, lobe {dx['min_lobe_per_um']/dx['peak_per_um']:+.3f} at {dx['min_lobe_at_SVvox']:.2f}")
