"""quick checks of inkphys_sf / inkphys_tx through the hook signatures (synthetic O like fe3's; one real TR2 host for B)"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkphys_sf as SF, inkphys_tx as TX, inkphys_dials as IP
CG = 'LABS/first_painters/data/cgen5/pack'
Y, X = np.mgrid[:160, :160]; K = (Y - 80) ** 2 + (X - 80) ** 2 < 22 ** 2; K &= ~((Y - 80) ** 2 + (X - 80) ** 2 < 10 ** 2)
w = IP.halo_weight(K); O = np.zeros((17, 160, 160))
for o, A in zip((-1, 0, 1, 2), (0.0647, 0.1040, 0.1243, 0.1040)): O[8 + o] = 20 * A * w
R = {}
G = SF.apply(O, K=K, s=8, scan='PARIS4'); R['sf_dose_conserved'] = float(G.sum() / O.sum())
R['sf_noB_peak_layer'] = int(np.argmax(G[:, K].mean(1))); R['sf_in_profile'] = O[:, K].mean(1).round(3).tolist(); R['sf_out_profile'] = G[:, K].mean(1).round(3).tolist()
sv = np.load(f'{CG}/sv_0.npy', mmap_mode='r'); B = np.asarray(sv[40])[:, 300:460, 300:460].astype(float)
s_, flip = IP.surface_map(B); G2 = SF.apply(O, K=K, s=8, B=B, scan='0211'); R['sfB_peak_layer'] = int(np.argmax(G2[:, K].mean(1))); R['host_surface_median_in_K'] = float(np.nanmedian(s_[K])); R['sfB_dose'] = float(G2.sum() / O.sum())
R['tx_off_bitwise'] = bool(TX.apply(O, K=K, sup=w > 0, seed=5) is O)
T = TX.apply(O, K=K, sup=w > 0, seed=5, z=.3, n_cracks=2, n_pits=2, flake=.1); R['tx_loss'] = float(1 - T.sum() / O.sum()); R['tx_deterministic'] = bool(np.array_equal(T, TX.apply(O, K=K, sup=w > 0, seed=5, z=.3, n_cracks=2, n_pits=2, flake=.1)))
R['green'] = bool(abs(R['sf_dose_conserved'] - 1) < .02 and abs(R['sfB_dose'] - 1) < .05 and R['tx_off_bitwise'] and R['tx_deterministic'] and abs(R['sfB_peak_layer'] - (R['host_surface_median_in_K'] + 1)) <= 1.5)
print(json.dumps(R)); json.dump(R, open(os.path.join(sys.argv[1], 'CONTROLS_HOOKS.json'), 'w'), indent=1)
