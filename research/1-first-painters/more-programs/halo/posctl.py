"""lab halo positive control (report-only, post hoc, after MASKX): could the EXACT-MASK comparison have seen an ink-specific halo spread?
Inject an extra between-letter halo spread s (independent N(0, s^2) per letter) into the REAL halo 2-8 values, keep the bare exact-mask
values (MASKX BOTH) as they are, and read Delta = var REAL - var EXACT-MASK with the same places-redrawn bootstrap (2,000 draws, seed 7870).
The halo is linear in the image (mean over ring pixels minus mean over the far ring), so a letter-level offset in the image is exactly an additive
offset here: this checks the statistics' power, not the measurement. Detected = Delta's lower end > 0 (the filed SMALLER condition).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC
SS, REPS = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30), 200
J = dict(code=HC.md5f(os.path.abspath(__file__)), s=SS, reps=REPS, cells={}); T = []
def P(*a): print(*a, flush=True); T.append(' '.join(map(str, a)))
for pair in sys.argv[2:]:
    h, x = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(x)); assert (Z['item'] == X['item']).all(); c = str(Z['cell'])
    hR, hB = Z['REAL'][:, 4], Z['BLANK'][:, 4]; arr = np.concatenate([X['near'][:, :, 4], X['any'][:, :, 4]], 1)
    ok = ~np.isnan(hR) & ~np.isnan(hB) & (~np.isnan(arr)).any(1); W = HC.draws(Z['place'][ok], 2000, 7870); _, vX = HC.wstats(arr[ok], W)
    _, vR0 = HC.wstats(hR[ok][:, None], W); sR = float(np.sqrt(max(vR0[0], 0))); J['cells'][c] = C = dict(n=int(ok.sum()), sd_REAL=sR, rows=[])
    P(f'=== {c}: n {int(ok.sum())} letters on {len(np.unique(Z["place"][ok]))} places; REAL halo sd {sR:.3f}; {REPS} injections per s')
    rng = np.random.default_rng([7880, ['0B', '1A', '1B'].index(c)])
    for s in SS:
        lo, mid = [], []
        for k in range(REPS if s > 0 else 1):
            y = hR[ok] + (rng.normal(0, s, ok.sum()) if s > 0 else 0.); _, vR = HC.wstats(y[:, None], W); d = vR - vX
            lo.append(float(np.nanpercentile(d[1:], 2.5))); mid.append(float(d[0]))
        lo, mid = np.array(lo), np.array(mid); row = dict(s=s, detected=float((lo > 0).mean()), delta_median=float(np.median(mid)), lower_median=float(np.median(lo)))
        C['rows'].append(row); P(f'  s {s:.2f}: detected (Delta lower end > 0) in {100 * row["detected"]:.0f} % | median Delta {row["delta_median"]:+.3f}, median lower end {row["lower_median"]:+.3f}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
