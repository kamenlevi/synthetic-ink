"""predict.py's depth and edge readouts with the EFFECTIVE 0211-protocol TF fitted on bare 0139 papyrus (r 1.0, sD 15 um; SURFSTEP). Same filed real rows."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as TF, predict as PR
S0 = TF.SCANS['0211']; out = {}
for t in (4.7, 9.4, 18.7, 28.1):
    for sa in (0.0, 1.0, 1.5):
        fn = lambda o, t=t, sa=sa: np.interp(o, *PR.depth_profile(S0, 1.0, t, sa, 15.0)[::-1])
        res, a, sh = PR.fit_amp_shift(fn, PR.TR2_DEPTH['off'], PR.TR2_DEPTH['val'])
        m = a * fn(np.asarray(PR.TR2_DEPTH['off']) - sh); out[f'depth_t{t}_sa{sa}'] = dict(rms=res, amp=a, shift=sh, model=m.round(4).tolist())
        print(f'DEPTH eff t {t:5.1f} sigma_a {sa}: rms {res:.4f} | ' + ' '.join(f'{v:+.3f}' for v in m))
print('real                         ' + ' '.join(f'{v:+.3f}' for v in PR.TR2_DEPTH['val']))
for sL in (0, 2, 4, 6, 8):
    sd, prof = PR.edge_curve(S0, 1.0, 9.4, 24, sL, 15.0); e = PR.edge_stats(sd, prof)
    rms = float(np.sqrt(np.mean((np.array(e['curve_at_TR2_sd']) - np.array(PR.TR2_EDGE['val'])) ** 2))); out[f'edge_sL{sL}'] = dict(e, rms_vs_TR2=rms)
    print(f'EDGE eff sigma_L {sL}: ' + ' '.join(f'{v:.2f}' for v in e['curve_at_TR2_sd']) + f' | ring {e["ring_8_20_over_deep"]:+.3f} under {e["undershoot_over_deep"]:+.3f} | rms {rms:.3f}')
print('real TR2       ' + ' '.join(f'{v:.2f}' for v in PR.TR2_EDGE['val']) + ' | ring +0.120')
json.dump(out, open('out/PREDICT_EFF.json', 'w'), indent=1)
