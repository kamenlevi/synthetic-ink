"""lab fitfix R0 (PREREG ef2c21ff): with the masks set back to the old ones, fit_paintv_sm.py must reproduce the painter lab's filed fit_c.log and LAW_c.json EXACTLY.
(a) letters / places / FIT / CHECK / scrolls line without the seconds, (b) the grain line, (c) the law line + the law dict float for float, (d) every table row.
"""
import json, re, sys
c, ml, mj = sys.argv[1:4]; F = sys.argv[4] if len(sys.argv) > 4 else 'LABS/first_painters/data/teach/paintv'
mine = open(ml).read().splitlines(); i0 = mine.index('=== CONFIG mask=old ref=host scroll=all'); blk = []
for l in mine[i0 + 1:]:
    if l.startswith('=== CONFIG'): break
    blk.append(l)
fac = open(f'{F}/fit_{c}.log').read().splitlines(); strip = lambda s: re.sub(r', \d+ s$', '', s)
blk = [l for l in blk if not re.fullmatch(r'   \d+ s', l)]; fac_t = [l for l in fac if not re.fullmatch(r'   \d+ s', l)]
ok = {}
ok['a letters/places/FIT/CHECK/scrolls'] = strip(blk[0]) == strip(fac_t[0])
ok['b grain line'] = blk[1] == fac_t[1]
law_m = json.load(open(mj))['laws']['old|host|all']['law']; law_f = json.load(open(f'{F}/LAW_{c}.json'))['law']
ok['c law line'] = blk[2] == fac_t[2]; ok['c law dict float for float'] = law_m == law_f
ok['d table rows'] = blk[3:] == fac_t[3:]
bad = 0
for k, v in ok.items():
    print(f'{c} R0 {k}: {"PASS" if v else "FAIL"}'); bad += not v
if not ok['c law dict float for float']:
    for k in law_f: print(f'   {k}: filed {law_f[k]} | mine {law_m.get(k)}')
for j, (x, y) in enumerate(zip(blk, fac_t)):
    if x != y and not (j == 0 and strip(x) == strip(y)): print(f'   first differing line {j}:\n     mine  {x}\n     filed {y}'); break
if len(blk) != len(fac_t): print(f'   line counts differ: mine {len(blk)}, filed {len(fac_t)}')
sys.exit(1 if bad else 0)
