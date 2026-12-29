""""""
import json, sys, numpy as np; sys.path.insert(0, 'LABS/fe3host'); import meas_targets as M, fit_rules as F
print('(237) 8, beside, no word: fold 1 - fold 0 = mean(1A, 1B) - mean(0A, 0B). FILED interval: +-1.96 sqrt(sum se^2), se = each cell 95 % half-width / 1.96 (as PREFILE 5; it ignores the 1/2 of a mean of two cells, so it is 2x the variance-correct width, shown second)')
for tag, sfx in (('V2-inclusive (primary set)', '_v2in'), ('tr2-faithful (V2-excluded)', '')):
    for sc in ('PHerc0139', 'PHerc0814', 'PHerc0500P2'):
        TT = {c: M.targets(json.load(open(f'out/T_{c}_all{sfx}.json')), [sc]) for c in ('0A', '0B', '1A', '1B')}; T = {c: F.flat(v) for c, v in TT.items()}
        row = []
        for k in F.TG:
            m0 = np.mean([T[c][k][0] for c in ('0A', '0B')]); m1 = np.mean([T[c][k][0] for c in ('1A', '1B')]); se = [(T[c][k][1][1] - T[c][k][1][0]) / 2 / 1.96 for c in T]
            h = 1.96 * np.sqrt(sum(s ** 2 for s in se)); d = m1 - m0; row.append(f'{k} {d:+.4g} filed [{d - h:+.4g}, {d + h:+.4g}] (var-correct +-{h / 2:.3g})')
        print(f'{tag} {sc} (places 0A/0B/1A/1B {"/".join(str(TT[c]["n_places"]) for c in TT)}): ' + '; '.join(row))
