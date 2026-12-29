"""POST HOC (decides nothing): why PLANT P1 moved D_host by +1.33 instead of ~+2. Per-site rint(E4_sh) - rint(E4) and the same for E3_host, by E4 depth."""
import json, numpy as np
H = [h for h in json.load(open('LABS/depth2/out/DEPTH2.json'))['hosts'] if not h['small'] and not h['empty'] and h['E4'] is not None and h['E3h'] is not None]
e4 = np.array([h['E4'] for h in H]); d4 = np.rint([h['E4_sh'] for h in H]) - np.rint(e4); d3 = np.rint([h['E3h_sh'] for h in H]) - np.rint([h['E3h'] for h in H])
print(f'n {len(H)}; E4 shift response rint(E4_sh)-rint(E4): mean {d4.mean():+.3f}, share ==2 {np.mean(d4 == 2):.3f}, share in [1,3] {np.mean(np.abs(d4 - 2) <= 1):.3f}; values {dict(zip(*np.unique(d4, return_counts=True)))}')
print(f'E3_host shift response: mean {d3.mean():+.3f}, share ==2 {np.mean(d3 == 2):.3f}; values {dict(zip(*np.unique(d3, return_counts=True)))}')
for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 17)):
    s = (e4 >= lo) & (e4 < hi); print(f'E4 in [{lo},{hi}): n {s.sum()}, E4 response mean {d4[s].mean() if s.any() else np.nan:+.3f}, share ==2 {np.mean(d4[s] == 2) if s.any() else np.nan:.3f}')
ok = np.abs(d4 - 2) <= 1; print(f'sites whose E4 responded within 1 of +2: {ok.sum()}; among them mean rint(E4)-rint(E3h) {np.mean(np.rint(e4[ok]) - np.rint([h["E3h"] for h, o in zip(H, ok) if o])):+.3f} vs all {np.mean(np.rint(e4) - np.rint([h["E3h"] for h in H])):+.3f} (unweighted)')
