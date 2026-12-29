"""lab diverse diag_neutral.py: why (a') differs. Same pair rng, Round 2 path (dials off) vs forced on path with neutral dials: per pair, compare Da / Db / s4 / paint params / k. Diagnostic only."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_measure as DM
dv = DM.dv; P = DM.Painter('A', 'DIALS_A_BASE.json'); X15 = P.X15; ink = P.ink; s = P.pool
def run(on, k, i):
    info = dv.install(s, ink, P.px, X15, dict(dv.OFF)); info['off'] = not on; return P.pair(k, i)
nd = 0
for k in range(40):
    U = run(False, 90000 + k, 0); N = run(True, 90000 + k, 0)
    same_y = np.array_equal(U['ea'], N['ea']) and np.array_equal(U['eb'], N['eb']); da = np.abs(U['Ea'] - N['Ea']).max(); db = np.abs(U['Eb'] - N['Eb']).max()
    sup = np.abs(U['Eb']) > 0; rb = float(np.median(N['Eb'][sup] / U['Eb'][sup])) if sup.any() else np.nan
    supa = np.abs(U['Ea']) > 0; ra = float(np.median(N['Ea'][supa] / U['Ea'][supa])) if supa.any() else np.nan
    i, (j, dy, dx) = int(U['i']), U['key']; w = U['w']
    mb0 = np.unpackbits(ink.M[j]).reshape(160, 160).astype(bool); crop = int(mb0.sum() - np.asarray(U['mb']).sum())
    print(f'k {k}: y same {same_y}; s {U["s"]}/{N["s"]} sb {U["sb"]}/{N["sb"]}; max|dDa| {da:.4g} ratio {ra:.6f}; max|dDb| {db:.4g} ratio {rb:.6f}; halo cropped by move {crop} px; '
          f'host ink.w[i] {ink.w[i]} s.w[w] {w}; pa {N["dv"]["pa"]}; ka {N["dv"]["ka"]} kb {N["dv"]["kb"]}', flush=True); nd += (da > 0 or db > 0)
print('pairs differing', nd, 'of 40')
