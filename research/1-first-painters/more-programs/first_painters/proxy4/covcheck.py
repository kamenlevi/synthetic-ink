"""
Per painter and scroll: added ink s of each letter's saved delta at the base w, in absink's unit (pooled B's mean ink, (28) 0), before and after the filed depth law; then the smallest top factor f at which SOME law meets (26) A1 / (28) 2's four bars.
"""
import sys, json; sys.path.insert(0, 'LABS/first_painters/code/cgen4'); sys.argv = ['x']; import numpy as np, dial, hashlib
S = dial.S; R = np.load(f'{S}/data/cgen51/power/REF51.npz'); assert hashlib.md5(open(f'{S}/data/cgen51/power/REF51.npz', 'rb').read()).hexdigest() == '3a93c7809b4f55a1c18c2109852d949e'
pl, ix = np.unique(R['place'], return_inverse=True); real = R['kind'] == 'real'; mean = lambda k: R['prof'][k].astype(float).mean(0); q = mean(real); ink = q - mean(~real); unit = lambda P: P @ q / (ink @ q)
LAWA = 3.75; B = {'PHerc0139': (3.20, .485, .2425), 'PHerc0814': (2.44, .375, .1875), 'PHerc0500P2': (2.42, .175, .0875)}; LAW = {}
for m, p in ((0, 'DIAL_CALIB.json'), (1, 'DIAL_CALIB_M1.json')): LAW[m] = json.load(open(f'{S}/data/cgen51/{p}'))['cells']
def cell(m, sc):
    C = LAW[m]; k = [c for c in (C if isinstance(C, dict) else range(len(C))) if f'{m}' in str(c) and sc[-4:] in str(c)]; return C[k[0]] if k else None
def ok(s, b): t, lo, fl = b; return np.percentile(s, 90) >= t and np.percentile(s, 10) <= lo and np.percentile(s, 5) >= fl and ((s >= lo) & (s <= t)).mean() >= 1 / 3
def need(s, b, fmin, rg):
    u = rg.random((20, len(s)))
    for fm in np.arange(1., 12.01, .1):
        for lo in (.25, .3, .35, .4, .45):
            for hi in (2.5, 3, 3.5, 4, 5, 6, 8):
                t = np.exp(np.log(lo) + u * np.log(hi / lo)); x = np.clip(t / s, fmin, fm) * s
                if np.mean([ok(y, b) for y in x]) >= .8: return round(float(fm), 1), lo, hi
    return None
if __name__ == '__main__':
    print('covcheck', dial.m5(__file__)); rg = np.random.default_rng(160)
    for m, f, w, fr, nm in ((0, 0, 'w 1', (.5, 2.45), 'PROFILES.npz'), (1, 1, 'w 2.5', (.2, 1.), 'PROFILES_M1.npz')):
        Z = np.load(f'{dial.RUN}/PROFILES.npz' if m == 0 else f'DISK/prizes_renders/PAINTERS/cgen5_dial1/{nm}')
        for sc in B:
            k = (Z['setting'] == w) & (Z['scroll'] == sc) & ((Z['fold'] == f) | (Z['part'] == 'unseen')); P = Z['prof'][k]; n = int(k.sum())
            if n < 8: print(f'painter {m} {sc}: {n} letters, not read'); continue
            c, a = {(0, 'PHerc0139'): (-2.25, 2.), (1, "PHerc0139"): (-3.5, LAWA)}.get((m, sc), (0., 2. if m == 0 else LAWA)); s0 = unit(P); s1 = np.concatenate([unit(np.array([dial.mv(x, int(j)) for x, j in zip(P, dial.law(c, a, rg, n))])) for _ in range(20)])
            g = lambda s: ' / '.join(f'{v:.2f}' for v in np.percentile(s, [5, 10, 50, 90])); pos = s1 > .02
            print(f'painter {m} {sc}: {n} letters, {len(np.unique(Z["comp"][k]))} comp., parts {sorted(set(Z["part"][k].tolist()))} | s at base {w}, 5/10/50/90 %: {g(s0)} | with the depth law (c {c}, a {a}): {g(s1)}, share <= .02: {(~pos).mean():.3f} | TOP needs {B[sc][0]}: best P90 in the allowed range {fr[1] * np.percentile(s1, 90):.2f} | smallest top factor that meets all four bars: {need(np.maximum(s1[:n * 10], 1e-3), B[sc], fr[0], rg)} (allowed {fr[0]}-{fr[1]})')
