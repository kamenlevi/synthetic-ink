"""lab halo positive control, NULL-CENTRED (report-only, post hoc; replaces posctl.py's power numbers after the skeptic review found that posctl.py injects on top
of the observed REAL, so its detection rates include the observed Delta). Here the truth is known: for each letter ONE random exact-mask spot plays REAL (same pixels,
same window, no ink), the letter's other spots are the control, and an extra between-letter spread s (N(0, s^2) per letter) is injected into the pseudo-REAL.
Detected = Delta's lower end > 0 (places redrawn, 2,000 draws, seed 7870). s = 0 gives the false-detection rate (should be about 2.5 %).
Also prints the REAL halo of the letters with no exact-mask spot (left out of every MASKX line).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC
SS, REPS = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40), 200
J = dict(code=HC.md5f(os.path.abspath(__file__)), s=SS, reps=REPS, cells={}); T = []
def P(*a): print(*a, flush=True); T.append(' '.join(map(str, a)))
for pair in sys.argv[2:]:
    h, x = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(x)); assert (Z['item'] == X['item']).all(); c = str(Z['cell'])
    hR, hB = Z['REAL'][:, 4], Z['BLANK'][:, 4]; arr = np.concatenate([X['near'][:, :, 4], X['any'][:, :, 4]], 1); nv = (~np.isnan(arr)).sum(1)
    base = ~np.isnan(hR) & ~np.isnan(hB); none = base & (nv == 0); ok = base & (nv >= 2); J['cells'][c] = C = dict(n=int(ok.sum()), rows=[])
    W = HC.draws(Z['place'][ok], 2000, 7870); A = arr[ok]; rng = np.random.default_rng([7895, ['0B', '1A', '1B'].index(c)])
    P(f'=== {c}: {int(ok.sum())} letters with >= 2 exact-mask spots on {len(np.unique(Z["place"][ok]))} places; REAL sd there {np.nanstd(hR[ok]):.3f} | letters with NO spot: {int(none.sum())}, their REAL halo sd {np.nanstd(hR[none]) if none.sum() > 1 else float("nan"):.3f}, values {np.round(np.sort(hR[none]), 2).tolist() if none.sum() <= 8 else "(many)"}, ring px median {int(np.median(Z["n_real"][none, 0])) if none.sum() else -1} (all letters {int(np.median(Z["n_real"][base, 0]))})')
    C['no_spot'] = dict(n=int(none.sum()), sd_REAL=float(np.nanstd(hR[none])) if none.sum() > 1 else None, ring_px_median=int(np.median(Z['n_real'][none, 0])) if none.sum() else None)
    for s in SS:
        lo = []
        for k in range(REPS):
            pick = np.array([rng.choice(np.flatnonzero(~np.isnan(a))) for a in A]); y = A[np.arange(len(A)), pick] + (rng.normal(0, s, len(A)) if s > 0 else 0.)
            ctl = A.copy(); ctl[np.arange(len(A)), pick] = np.nan; _, vR = HC.wstats(y[:, None], W); _, vX = HC.wstats(ctl, W); lo.append(float(np.nanpercentile((vR - vX)[1:], 2.5)))
        row = dict(s=s, detected=float((np.array(lo) > 0).mean())); C['rows'].append(row); P(f'  s {s:.2f}: detected in {100 * row["detected"]:.0f} % of {REPS}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
