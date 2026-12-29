"""lab sim2 POST-HOC table (not pre-registered; the probe was never named as a C4 feature): probe gains per published cell beside F1, with the same cell mapping as judge2
(M = the mixed-fitted probe read on .068 crops; G4-S = mean of 0B H and 1B L; G4-W = mean of the cells' W). Probe has no paired recipe and no B: PL / PH / G4-B are missing. Prints only."""
import json, numpy as np
from scipy.stats import spearmanr
L2 = 'LABS/LAB_SIM2_0211'
T = {}
for l in open('LABS/LAB_SIM_0211/CALIB.tsv'):
    if l.startswith('#') or l.startswith('cal_id'): continue
    f = l.rstrip('\n').split('\t'); T[f[0]] = float(f[9])
F1 = {l.split('\t')[0]: float(l.split('\t')[1]) for l in open(f'{L2}/FEATURES.tsv') if not l.startswith('#') and not l.startswith('cal_id')}
PR = {c: json.load(open(f'{L2}/out/probe/probe_{c}.json')) for c in ('0B', '1B')}; ENC = {'0B': {'RAND': 'RAND', 'R': 'R71'}, '1B': {'RAND': 'RAND', 'R': 'R81'}}
def g(c, e, v, key='heldout'): return PR[c]['enc'][ENC[c][e]][v][key][0]
MAP = {'L-0B': lambda e: g('0B', e, 'L'), 'H-0B': lambda e: g('0B', e, 'H'), 'L-1B': lambda e: g('1B', e, 'L'), 'H-1B': lambda e: g('1B', e, 'H'),
       'M-0B': lambda e: g('0B', e, 'M', 'read_on_L'), 'M-1B': lambda e: g('1B', e, 'M', 'read_on_L'), 'G4-W': lambda e: (g('0B', e, 'W') + g('1B', e, 'W')) / 2, 'G4-S': lambda e: (g('0B', e, 'H') + g('1B', e, 'L')) / 2}
ids = list(MAP); y = [T[i] for i in ids]
print('cal_id | published | F1 | probe RAND | probe R (own cell real-ink reader)')
for i in ids: print(f'  {i:6s} | {T[i]:+.3f} | {F1[i]:+.4f} | {MAP[i]("RAND"):+.4f} | {MAP[i]("R"):+.4f}')
for name, xs in (('F1', [F1[i] for i in ids]), ('probe RAND', [MAP[i]('RAND') for i in ids]), ('probe R', [MAP[i]('R') for i in ids])):
    print(f'  Spearman vs published over these {len(ids)} cells: {name} {spearmanr(xs, y).correlation:+.3f}')
print('  ratio H-0B / H-1B (0139 vs 0814 at .170): published %.1f | F1 %.1f | probe RAND %.1f | probe R %s' % (T['H-0B'] / T['H-1B'], F1['H-0B'] / F1['H-1B'], MAP['H-0B']('RAND') / MAP['H-1B']('RAND'), 'n/a (1B below 0)' if MAP['H-1B']('R') <= 0 else '%.1f' % (MAP['H-0B']('R') / MAP['H-1B']('R'))))
import os
if os.path.exists(f'{L2}/out/probe/probe_0B_seeds.json') and os.path.exists(f'{L2}/out/probe/probe_1B_seeds.json'):
    SD = {c: json.load(open(f'{L2}/out/probe/probe_{c}_seeds.json')) for c in ('0B', '1B')}; rows = [('9917', PR['0B']['enc']['RAND'], PR['1B']['enc']['RAND'])] + [(e[4:], SD['0B']['enc'][e], SD['1B']['enc'][e]) for e in SD['0B']['enc']]
    print('  REPLICATION of the random net (torch seeds; L and H only):')
    rr = []
    for sd, a0, a1 in rows:
        h0, h1 = a0['H']['heldout'], a1['H']['heldout']; rr.append(h0[0] / h1[0])
        print(f"    seed {sd}: .068 0B {a0['L']['heldout'][0]:+.4f} 1B {a1['L']['heldout'][0]:+.4f} | .170 0B {h0[0]:+.4f} [{h0[1]:+.4f}, {h0[2]:+.4f}] 1B {h1[0]:+.4f} [{h1[1]:+.4f}, {h1[2]:+.4f}] | ratio {h0[0] / h1[0]:.2f}")
    print(f'    ratio H-0B / H-1B over {len(rr)} random nets: mean {np.mean(rr):.2f}, range {min(rr):.2f}-{max(rr):.2f} (published 3.2, F1 1.0)')
