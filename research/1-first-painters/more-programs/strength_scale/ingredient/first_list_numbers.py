"""Prints, from a look-1 reading (OUT/READ_P1.json), the numbers the lead's FIRST LIST line needs: controls (C5, C0, C1, C2 per band, C4),
the 0139 finding, and the three bands ranked by share of BASE (own - ownfill) with the word (99.58 %), the share's 97.5 % and 99.58 % ranges
"""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import read_ingredient as RI
R = json.load(open(f'{sys.argv[1]}/READ_P1.json')); f3 = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
print('controls: C5', 'PASS' if R['C5'] else 'FAIL', '| C0', 'PASS' if R['C0']['pass'] else 'FAIL', '| C1 base', f3(R['C1_base']),
      '| C2', {p: ('PASS' if v['pass_'] else 'FAIL') + ' ' + f3(v['bare_twin']) for p, v in R['C2'].items()},
      '| C4', ('seen ' + ('PASS' if R['C4']['pass_'] else 'FAIL') + ' ' + str({q: f3(v) for q, v in R['C4']['shares'].items()})) if R['C4']['seen'] else 'PLANT NOT SEEN', f3(R['C4']['base']),
      '| instrument', 'OK' if R['instrument_ok'] else 'NOT OK')
F = R['F0139']; print(f"0139 finding ({F['letters']} letters, {F['places']} places): base {f3(F['base'])} | " + ', '.join(f"{q} share {f3(F[q]['share_975'])}" for q in ('bright', 'fine', 'mid', 'coarse')))
rk = sorted(RI.BANDS, key=lambda p: -R['words'][p]['share_975'][0])
for p in rk:
    w = R['words'][p]; print(f"{RI.BN[p]}: {w['word']}{w['note']} | share {f3(w['share_975'])} (97.5 %), {f3(w['share'])} (99.58 %) | NEC-BT {f3(w['nec_minus_bt'])} | smallest seen half / 80 %: {R['smallest_visible'][p][0]:.2f} / {R['smallest_visible'][p][1]:.2f} | paint: {RI.PAINT[p]}")
print('band sum', f3(R['band_sum']), '| leak', R['leak'] if isinstance(R['leak'], str) else R['leak'].get('summary'))
