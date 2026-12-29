"""lab readereye: the judge the test rules part (B) beside the filed reading (no role in READEREYE's own words). From the saved out/<TAG>__<reader>.npz only.
R = (paint - BARE) / (MOVED - BARE), readers averaged per host, place-resampled 95 % percentile interval (4000 draws, seed 196), ratio of host means per draw.
Measure 1 (primary): the HUG harness score on K (SC). Measure 2 (beside): part-insertion FULL (mean sigmoid on K).
Control: MOVED - PLACM > 0 at 95 % (same bootstrap) on the same measure, else READERS BLIND.
Words ((196)(B)): SAME AS REAL = interval includes 1 and lower end >= .5; WEAKER THAN REAL = upper end < 1; STRONGER THAN REAL = lower end > 1; else UNRESOLVED.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lines_readereye as L
np = L.np
def boot_ratio(num, den, place, nb=4000, seed=196, lv=.975):
    ok = np.isfinite(num) & np.isfinite(den); num, den, pl = num[ok], den[ok], place[ok]; P_ = sorted(set(pl)); g = np.searchsorted(P_, pl)
    sn, sd = np.bincount(g, weights=num, minlength=len(P_)), np.bincount(g, weights=den, minlength=len(P_)); W = np.random.default_rng(seed).multinomial(len(P_), np.ones(len(P_)) / len(P_), nb).astype(float)
    B = (W @ sn) / (W @ sd); r = sn.sum() / sd.sum(); return r, np.quantile(B, 1 - lv), np.quantile(B, lv), int(ok.sum()), len(P_)
def boot_mean(x, place, nb=4000, seed=196, lv=.975):
    m, lo, hi, _ = L.boot(x, place, nb=nb, lv=lv, seed=seed); return m[0], lo[0], hi[0]
def word(lo, hi): return 'SAME AS REAL' if lo <= 1 <= hi and lo >= .5 else 'WEAKER THAN REAL' if hi < 1 else 'STRONGER THAN REAL' if lo > 1 else 'UNRESOLVED'
def main(tag, arms):
    Z, mt = L.load(tag); rd = sorted(Z); z0 = Z[rd[0]]; todo = z0['todo']; VERS = list(z0['vers']); IGV = list(z0['igv']); PN = mt[rd[0]]['pn']
    _, _, zi, place, half = L.R.load(); kp = np.zeros(len(place), bool); kp[todo] = True
    SC = np.stack([Z[r]['SC'] for r in rd]).mean(0); PA = np.stack([Z[r]['PA'] for r in rd]).mean(0)          # readers averaged per host (NaN if any reader lacks it)
    meas = dict(SCORE=lambda v: SC[VERS.index(v)] - SC[VERS.index('BARE')], FULL=lambda v: PA[IGV.index(v), :, PN.index('FULL')])
    print(f'(196)(B) beside, {tag}: {int(kp.sum())} hosts, {len(set(place[kp]))} places, {len(rd)} readers averaged; 95 % place bootstrap', flush=True)
    for nm, f in meas.items():
        c = boot_mean((f('MOVED') - f('PLACM'))[kp], place[kp]); blind = not c[1] > 0
        print(f'  [{nm}] control MOVED - PLACM {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] -> {"READERS BLIND" if blind else "PASS"}; MOVED - BARE ' + '{:+.4f} [{:+.4f}, {:+.4f}]'.format(*boot_mean(f('MOVED')[kp], place[kp])))
        for a in arms:
            r, lo, hi, n, npl = boot_ratio(f(a)[kp], f('MOVED')[kp], place[kp]); pb = boot_mean(f(a)[kp], place[kp])
            print(f'  [{nm}] {a}: {a} - BARE {pb[0]:+.4f} [{pb[1]:+.4f}, {pb[2]:+.4f}]; R {r:.2f} [{lo:.2f}, {hi:.2f}] ({n} hosts, {npl} places) -> ' + ('no word (READERS BLIND)' if blind else word(lo, hi)), flush=True)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:] or ['FS', 'FM', 'FE'])
