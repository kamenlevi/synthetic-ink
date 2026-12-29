"""lab sim2 POST-HOC BASELINE (named AFTER F1's judgement, on the skeptic review's point 1; NOT a candidate, decides nothing): the realised paint strength of the read paint
(per crop: letter_ds = q . (letter profile painted - unpainted), the 'strength_realised' of observer.py) run through the SAME judge (judge2.py's load with these keys, lab sim's analyze.py main()).
"""
import sys, io, contextlib, hashlib, os
import numpy as np
sys.path.insert(0, 'LABS/LAB_SIM_0211'); import analyze as AZ
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import judge2 as J
KEYS = {('dose', 'L'): 'letter_ds L', ('dose', 'H'): 'letter_ds H', ('dose', 'PL'): 'letter_ds L', ('dose', 'PH'): 'letter_ds H', ('dose', 'M'): 'letter_ds L', ('gate4', 'W'): 'letter_ds W', ('gate4', 'B'): 'letter_ds B'}
def make_load(od):
    def load(rd, ck):
        R = {}
        for cell in ('0B', '1B'):
            Z, ZB = J.arrays(od, cell)
            for (fam, arm), key in list(KEYS.items()) + [(('gate4', 'S'), 'letter_ds H' if cell == '0B' else 'letter_ds L')]:
                src = ZB if arm == 'B' else Z
                for fold in (0, 1):
                    ix = np.flatnonzero(src['part'] == fold); g = src[key][ix]; ok = np.isfinite(g)
                    R[fam, arm, cell, fold, 0] = dict(g=g[ok], place=[f'{cell}:{p}' for p in src['place'][ix][ok]], fold=fold, cell=cell, md5='-', name=f'{cell}:{key}:fold{fold}', sec=0, world=0, grp='B' if arm == 'B' else '1')
        return R
    return load
od, out = sys.argv[1], sys.argv[2]
AZ.load = make_load(od); AZ.diff = J.diff; sys.argv = ['analyze.py', od, out + '_az']
with contextlib.redirect_stdout(io.StringIO()): AZ.main()
L = [l for l in open(out + '_az.txt').read().splitlines() if not l.startswith('SPEED')]
L[0] = 'lab sim2 POST-HOC BASELINE, realised paint strength only (NOT a candidate; named after F1\'s judgement), judged by lab sim analyze.py functions (PASS_RULE.md 53f1211b + amendment 1)'
L.append('code: baseline_strength.py ' + hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest() + ', judge2.py ' + hashlib.md5(open(J.__file__, 'rb').read()).hexdigest())
open(out + '.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
