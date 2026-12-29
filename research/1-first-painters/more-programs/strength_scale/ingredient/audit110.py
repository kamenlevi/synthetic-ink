"""lab ingredient: the judge the test rules, the audit from both looks' saved scores, run once after look 2 is read and before its write-up.
Report-only. It reads only the saved score files (no reader runs) with read_look2.py's own loader and resampling:
  (i)  the bare-for-bare whole-patch swap takes in 0:    target - tgtfill
  (ii) a one-band swap on bare papyrus drops below bare:  target - bt_<band> above 0, for FINE and MIDDLE (COARSE beside)
Look 1 = cell 0 alone (ingstats.Boot(places, 4), as read_ingredient.py); look 2 = both cells, stratified by cell (read_look2.Look2,
seeds (9402, k)); each cell beside. Ranges at 97.5 % (judged) and 99.58 % (printed beside).
(110) 4: if (i) and (ii) hold for a band, its filed 'no word, operation artefact' is written 'UNTESTED BY THIS OPERATION', never
'not necessary'; if not, audit both ways first. Tag: A's test letters (A scored them; A's faint hint came from them).
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, ingstats as ST, read_look2 as RL
def main(out1, out1a):
    pr = lambda *a: print(*a, flush=True)
    F0, Z0, M0, S0, c0 = RL.load_cell(f'{out1}/P1__T3__RP__1B__s13*.npz', 'h1a'); F1, Z1, M1, S1, c1 = RL.load_cell(f'{out1a}/P1A__*.npz', 'h1b')
    not (set(c0) & set(c1)) or sys.exit('a place is in both cells')
    B0, LK = ST.Boot(c0, 4), RL.Look2([c0, c1]); R = {'test rules': 'the judge the test rules', 'tag': RL.TAG, 'files': {os.path.basename(f): RL.RI.md5(f) for f in F0 + F1}, 'lines': {}}
    pr(f'lab ingredient (110) 4 audit from saved scores (report-only; judged at 97.5 %, 99.58 % beside) | {RL.TAG}')
    for f in F0 + F1: pr(f'  {os.path.basename(f)} md5 {RL.RI.md5(f)}')
    held = {}
    for key, a, b in [('i', 'target', 'tgtfill')] + [(f'ii_{p}', 'target', f'bt_{p}') for p in RL.BANDS]:
        l0, l1 = ST.line(S0, a, b), ST.line(S1, a, b); v1 = B0.level(l0); v2, vc = LK.level([l0, l1])
        o = dict(look1=ST.rng_(v1, .975), look1_9958=ST.rng_(v1, RL.LV), look2=ST.rng_(v2, .975), look2_9958=ST.rng_(v2, RL.LV), cells=[ST.rng_(v, .975) for v in vc])
        ok = [(o[k][1] <= 0 <= o[k][2]) if key == 'i' else (o[k][1] > 0) for k in ('look1', 'look2')]; o['holds'] = dict(look1=bool(ok[0]), look2=bool(ok[1])); R['lines'][key] = o; held[key] = ok
        nm = '(i) target - tgtfill (takes in 0?)' if key == 'i' else f'(ii) target - bt_{key[3:]} ({RL.BN[key[3:]]}: drops below bare?)'
        pr(f'  {nm}: look 1 {ST.fmt(o["look1"])} (99.58 % {ST.fmt(o["look1_9958"])}) -> {"holds" if ok[0] else "does NOT hold"} | look 2 {ST.fmt(o["look2"])} '
           f'(99.58 % {ST.fmt(o["look2_9958"])}) -> {"holds" if ok[1] else "does NOT hold"} | cells ' + ' / '.join(ST.fmt(c) for c in o['cells']))
    R['words'] = {}
    for p in ('fine', 'mid'):
        for j, lk in enumerate(('look1', 'look2')):
            w = 'UNTESTED BY THIS OPERATION' if held['i'][j] and held[f'ii_{p}'][j] else 'AUDIT BOTH WAYS FIRST ((110) 4: (i) or (ii) does not hold)'; R['words'][f'{p}_{lk}'] = w
        pr(f'  -> {RL.BN[p]}: look 1 {R["words"][f"{p}_look1"]} | look 2 {R["words"][f"{p}_look2"]} (where the filed word reads no word, operation artefact)')
    f = f'{out1a}/AUDIT110.json'; json.dump(R, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); pr(f'saved {f} md5 {RL.RI.md5(f)}')
if __name__ == '__main__': main(*sys.argv[1:3])
