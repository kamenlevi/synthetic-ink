import json, numpy as np, sys; sys.path.insert(0, 'LABS/proximity'); import common as K
J, pl, sc, n = K.load_meta(); I = {a: K.load_it(a) for a in ('MB', 'RH', 'RQ')}; dec = np.isin(sc, K.DEC)
ref = {'MB - RH': ('RHCPU.json', 'MB - RH (ii) all faint letters'), 'MB - RQ': ('case3/CASE3CPU.json', None)}
out = []
for tag, b in (('MB - RH', 'RH'), ('MB - RQ', 'RQ')):
    d = I['MB'] - I[b]; k = dec & np.isfinite(d).all(0); v, lo, hi, npl = K.est(d[:, k], pl[k]); out.append(f'{tag} (ii): {v:+.6f} [{lo:+.6f}, {hi:+.6f}] {int(k.sum())} letters on {npl} places')
JR = json.load(open(f'{K.T}/RHCPU.json'))['lines']['MB - RH (ii) all faint letters']; JQ = json.load(open(f'{K.T}/case3/CASE3CPU.json'))['x']['DECIDER: MB - RQ (ii) all faint letters']
out.append(f"RHCPU.json  MB - RH (ii): {JR['value']:+.6f} [{JR['lo']:+.6f}, {JR['hi']:+.6f}] {JR['letters']} letters on {JR['places']} places")
out.append(f"CASE3CPU.json MB - RQ (ii): {JQ['value']:+.6f} [{JQ['lo']:+.6f}, {JQ['hi']:+.6f}] {JQ['letters']} letters on {JQ['places']} places")
print('\n'.join(out)); open('LABS/proximity/REPRO.txt', 'w').write('\n'.join(out) + '\n')
