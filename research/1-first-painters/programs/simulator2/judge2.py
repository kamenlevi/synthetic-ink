"""lab sim2: judge F1 (linear ideal observer, C3) and the frozen-encoder probe (C2) with lab sim's OWN analyze.py functions (PASS_RULE.md cb827127 + amendment 1),
imported read-only from LABS/LAB_SIM_0211. Only load() is replaced (my per-crop records instead of SIM__*__n1200.json), and diff() falls back to UNPAIRED
(se = sqrt(se_v^2 + se_r^2)) when version and reference are not the same crops (my B draws its own letters); every such case is printed.
Records: (family, arm, cell, fold, seed 0); fold = the place part a crop was READ on (the observer was fitted on the other part).
  dose L / H = 'held L usual' / 'held H usual'; PL / PH = 'held L paired' / 'held H paired'; M = 'cross fit M read L' (mixed fitted, read on .068 as MIX_READ);
  gate4 W = 'held W usual'; S = 0B 'held H usual', 1B 'held L usual' (V2 strength = dose4's H / L paint); B = 'held B usual' (own letters, unpaired with W).
"""
import os, sys, json, glob, hashlib, argparse, io, contextlib
import numpy as np
sys.path.insert(0, 'LABS/LAB_SIM_0211'); import analyze as AZ
AZMD5 = hashlib.md5(open(AZ.__file__, 'rb').read()).hexdigest()
MAP = {('dose', 'L'): 'held L usual', ('dose', 'H'): 'held H usual', ('dose', 'PL'): 'held L paired', ('dose', 'PH'): 'held H paired', ('dose', 'M'): 'cross fit M read L',
       ('gate4', 'W'): 'held W usual', ('gate4', 'B'): 'held B usual'}
def arrays(od, cell):
    Z = dict(np.load(f'{od}/obs_{cell}_percrop.npz', allow_pickle=False)); ZB = dict(np.load(f'{od}/obs_{cell}_B_percrop.npz', allow_pickle=False)) if os.path.exists(f'{od}/obs_{cell}_B_percrop.npz') else None
    return Z, ZB
def make_load(od, sec):
    def load(rd, ck):
        R = {}
        for cell in ('0B', '1B'):
            if not os.path.exists(f'{od}/obs_{cell}_percrop.npz'): continue
            Z, ZB = arrays(od, cell)
            for (fam, arm), key in list(MAP.items()) + [(('gate4', 'S'), 'held H usual' if cell == '0B' else 'held L usual')]:
                src = ZB if arm == 'B' else Z
                if src is None or key not in src: continue
                for fold in (0, 1):
                    ix = np.flatnonzero(src['part'] == fold); g = src[key][ix]; ok = np.isfinite(g)
                    R[fam, arm, cell, fold, 0] = dict(g=g[ok], place=[f'{cell}:{p}' for p in src['place'][ix][ok]], fold=fold, cell=cell, md5=hashlib.md5(open(f'{od}/obs_{cell}{"_B" if arm == "B" else ""}_percrop.npz', 'rb').read()).hexdigest(),
                                                      name=f'obs_{cell}{"_B" if arm == "B" else ""}:{key}:fold{fold}', sec=sec.get(cell, 0), world=sec.get('world', 0), grp='B' if arm == 'B' else '1')
        return R
    return load
_diff = AZ.diff
UNPAIRED = []
def diff(Rv, Rr, B=2000, seed=12):
    if all(a.get('grp') == b.get('grp') and len(a['g']) == len(b['g']) for a, b in zip(Rv, Rr)) and len(Rv) == len(Rr): return _diff(Rv, Rr, B, seed)
    sv, sr = AZ.stat(Rv), AZ.stat(Rr); UNPAIRED.append((Rv[0]['name'], Rr[0]['name'])); return sv[0] - sr[0], float(np.hypot(sv[1], sr[1]))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('od'); ap.add_argument('out'); a = ap.parse_args()
    sec = {}
    for cell in ('0B', '1B'):
        j = f'{a.od}/obs_{cell}.json'
        if os.path.exists(j): sec[cell] = json.load(open(j))['sec']
    AZ.load = make_load(a.od, sec); AZ.diff = diff; sys.argv = ['analyze.py', a.od, a.out + '_az']
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): AZ.main()
    L = open(a.out + '_az.txt').read().splitlines(); J = json.load(open(a.out + '_az.json'))
    L = [l.replace('lab sim C1 JUDGEMENT', 'lab sim2 F1 (linear ideal observer, C3) JUDGED BY lab sim analyze.py ' + AZMD5[:8] + ' functions').replace('checkpoint 1200 steps', 'no training (signal-level proxy)') for l in L if not l.startswith('SPEED')]
    L.append(f'UNPAIRED comparisons (not the same crops; se = sqrt(se_v^2 + se_r^2)): {UNPAIRED if UNPAIRED else "none"}')
    L.append('SPEED: ' + ', '.join(f'{c}: {s / 60:.1f} min for all 6 variants of one cell (CPU, background QoS, 1 thread)' for c, s in sec.items()) + '; plus the crop bank (the painter lab world ~10-13 min a cell, then crops)')
    open(a.out + '.txt', 'w').write('\n'.join(L) + '\n'); J['unpaired'] = UNPAIRED; J['analyze_md5'] = AZMD5; J['judge2_md5'] = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(); json.dump(J, open(a.out + '.json', 'w'), indent=1, default=float); print('\n'.join(L))
if __name__ == '__main__': main()
