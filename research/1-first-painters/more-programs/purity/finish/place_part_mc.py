"""lab finish, report-only: is the place-part gap between my closed form (indep59) and rule59 Monte Carlo noise? My own exact-ratio bootstrap of the
'places' level with 50,000 place redraws (multinomial, my own rng 4242) against the closed form, on the fixtures where rule59 and the closed form differ most.
"""
import sys, json, numpy as np
sys.path.insert(0, 'LABS/LAB_PURITY_0211/finish/code'); import indep59 as I
F = 'LABS/LAB_PURITY_0211/finish'; g = np.random.default_rng(4242)
def only0814(Z):
    """the letters finish_score's PHerc0814 block decides on (these fixtures: every reader scores every letter, so = scroll PHerc0814)"""
    L = len(Z['letter']); m = Z['scroll'].astype(str) == 'PHerc0814'; return {k: (v[:, m] if v.ndim == 2 and v.shape[1] == L else v[m] if k in ('letter', 'place', 'cls', 'scroll', 'source') else v) for k, v in Z.items()}
def boot_vp(Z, line, nb=50000):
    kR = [str(x) for x in Z['R_key']]; kP = [str(x) for x in Z['P_key']]; oP = [kP.index(k) for k in kR]; pl = np.asarray(Z['place']).astype(str)
    VR = Z['R_paste'] - Z['R_seam']; VP = (Z['P_paste'] - Z['P_seam'])[oP]; V = dict(R=VR, P=VP, T=VP - .8 * VR, D=VP - VR)[line]
    u = sorted(set(pl.tolist())); gi = np.array([u.index(x) for x in pl]); n = np.bincount(gi, minlength=len(u)).astype(float); w = np.sqrt(n)
    y = np.bincount(gi, V.mean(0), minlength=len(u)) / n                                    # complete readers, equal seeds per cell: the reader mean = cell-then-seed mean
    B = g.multinomial(len(u), np.full(len(u), 1 / len(u)), nb).astype(float); lev = (B @ (w * y)) / (B @ w); me = 1 / ((w / w.sum()) ** 2).sum()
    return float(lev.var() * me / (me - 1))
for nm, fin, o in (('away3d-format', f'{F}/dry/away_synth/FINISH_IN.npz', f'{F}/dry/away_synth/OUT_DECLARE.json'), ('made-up P = R, 8 places', f'{F}/dry/cross_proof3d/d0_c0_FINISH_IN.npz', f'{F}/dry/cross_proof3d/d0_c0_OUT.json')):
    Z = only0814({k: np.asarray(v) for k, v in np.load(fin).items()}); O = I.lines(Z)
    for k in ('R', 'P', 'T'):
        vb = boot_vp(Z, k); print(f"{nm:24s} {k}: place part closed form {O[k]['vp']:.3e} | my exact-ratio bootstrap, 50,000 redraws {vb:.3e} ({vb / O[k]['vp'] - 1:+.1%})")
# rule59's own draw scheme, re-made here (seed 59, 2,000 redraws, bincount of m integers, row 0 = all places; variance over rows 1..), then 200 other seeds
def scheme_vp(Z, line, seed, nb=2000):
    kR = [str(x) for x in Z['R_key']]; kP = [str(x) for x in Z['P_key']]; oP = [kP.index(k) for k in kR]; pl = np.asarray(Z['place']).astype(str)
    VR = Z['R_paste'] - Z['R_seam']; VP = (Z['P_paste'] - Z['P_seam'])[oP]; V = dict(R=VR, P=VP, T=VP - .8 * VR, D=VP - VR)[line]
    u = sorted(set(pl.tolist())); m = len(u); gi = np.array([u.index(x) for x in pl]); n = np.bincount(gi, minlength=m).astype(float); w = np.sqrt(n); y = np.bincount(gi, V.mean(0), minlength=m) / n
    r = np.random.default_rng(seed); B = np.stack([np.bincount(r.integers(0, m, m), minlength=m) for _ in range(nb)]).astype(float); lev = (B @ (w * y)) / (B @ w); me = 1 / ((w / w.sum()) ** 2).sum()
    return float(lev.var() * me / (me - 1))
print('--- rule59-style draws:')
for nm, fin, o in (('away3d-format', f'{F}/dry/away_synth/FINISH_IN.npz', f'{F}/dry/away_synth/OUT_DECLARE.json'),):
    Z = only0814({k: np.asarray(v) for k, v in np.load(fin).items()}); O = I.lines(Z); A = json.load(open(o))['blocks']['PHerc0814']['places']['addc']['ADDC']; from scipy import stats
    for k, kk in (('P', 'P'), ('T', 'P_minus_08R')):
        v59 = scheme_vp(Z, k, 59); hw = lambda vp: float(np.sqrt(stats.t.ppf(.975, O[k]['me'] - 1) ** 2 * vp + stats.t.ppf(.975, O[k]['df2']) ** 2 * O[k]['s2']))
        rr = np.array([scheme_vp(Z, k, s) / O[k]['vp'] for s in range(1000, 1200)])
        print(f"{nm} {k}: seed 59 x 2,000 -> half-width {hw(v59):.4f} (rule59 in finish: {(A[kk][2] - A[kk][1]) / 2:.4f}; closed form {hw(O[k]['vp']):.4f}); over 200 other seeds the 2,000-draw place part / closed form: median {np.median(rr):.3f}, 2.5-97.5 % [{np.percentile(rr, 2.5):.3f}, {np.percentile(rr, 97.5):.3f}], share at or below seed 59's {v59 / O[k]['vp']:.3f}: {np.mean(rr <= v59 / O[k]['vp']):.1%}")

# skeptic2 REQUIRED 1: all fixtures x all 4 lines, closed form against my own 100,000-draw place redraw (rng 5959; no the painter lab code)
print('--- all fixtures, all 4 lines: redraw (100,000 draws) / closed form, place-part variance -> half-width ratio')
from scipy import stats
fx = [(f'made-up {t}', f'{F}/dry/cross_proof3d/{t}_FINISH_IN.npz') for t in [f'd{a}_c{b}' for a in (0, 1) for b in range(5)]] + [('away3d-format', f'{F}/dry/away_synth/FINISH_IN.npz'), ('D2 gate4', f'{F}/dry/D2_GATE4.npz')]
worst = (0, '')
for nm, fin in fx:
    Z = only0814({k: np.asarray(v) for k, v in np.load(fin).items()}); O = I.lines(Z); out = []
    for k in 'RPTD':
        vb = boot_vp(Z, k, nb=100000); o = O[k]; hw = lambda vp: np.sqrt(stats.t.ppf(.975, o['me'] - 1) ** 2 * vp + stats.t.ppf(.975, o['df2']) ** 2 * o['s2']); r = hw(vb) / hw(o['vp']) - 1
        out.append(f"{k} var {vb / o['vp']:.3f} hw {r:+.1%}"); worst = max(worst, (r, f'{nm} {k}'))
    print(f"{nm:20s} me {O['R']['me']:5.2f}: " + ' | '.join(out))
print(f"largest half-width shortfall of the closed form: {worst[0]:+.1%} ({worst[1]})")
