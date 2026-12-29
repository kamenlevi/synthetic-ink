"""the painter lab round-6 bank widening (report-only until the checker acks): admit READERWORK8's salvaged D1b pm windows (READ-ONLY source) into data/d1merged2

d1merged: role D1 / D1b, SPLIT TRAIN, segment not in LIST_b0c (md5 asserted) nor in the 10 DEV segments (parsed from d1_fetch.py, as obs),

sv (28, H, W) uint8, truth / pap (H, W); no duplicate of a d1merged window (same name, or same sample + segment with an overlapping
[y0, y0 + H) x [x0, x0 + W) area). Reports overlap with READERWORK8 data_oos/OOS_WINDOWS.json, the painter lab oos_root / oos_root65 and the NONMEMBER
"""
import os, glob, json, hashlib, ast, re, sys
import numpy as np
S = 'LABS/first_painters/'; A8 = 'LABS/READERWORK'; DS = f'{A8}/ds'
PM = f'{A8}/data_d1b/a8-d1b-pm/out/d1data/D1b'; M1 = f'{S}/data/d1merged'; M2 = f'{S}/data/d1merged2'
rb = open(f'{DS}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; assert len(RES) == 15
DEVSEGS = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{DS}/d1_fetch.py').read(), re.S).group(1))); assert len(DEVSEGS) == 10
SPL = {s['seg']: s['split'] for s in json.load(open(f'{DS}/SPLIT.json'))['segments']}
EL = set(ast.literal_eval(open(f'{A8}/inv/rv2idx/NONMEMBER.txt').read().split('with teacher):')[1].split(' ', 2)[2].strip()))   # oos_list.py rule
OOSA = {os.path.basename(r['path']) for r in json.load(open(f'{A8}/data_oos/OOS_WINDOWS.json'))['rows']}
OOSF = {k: set(os.listdir(f'DISK/prizes_renders/PAINTERS/{k}')) for k in ('oos_root', 'oos_root65')}   # read-only listing
def info(wd):
    j = json.load(open(f'{wd}/win.json')); sv = np.load(f'{wd}/sv.npy', mmap_mode='r'); t = np.load(f'{wd}/truth.npy', mmap_mode='r'); p = np.load(f'{wd}/pap.npy', mmap_mode='r')
    return j, sv.shape, sv.dtype, t.shape, p.shape
old = {}
for wd in sorted(glob.glob(f'{M1}/a8_*')):
    j, shp, *_ = info(wd); old[os.path.basename(wd)] = (j['sample'], j['seg'], j['y0'], j['x0'], shp[1], shp[2])
admit, refuse = [], []
for wd in sorted(glob.glob(f'{PM}/a8_*')):
    n = os.path.basename(wd); why = []
    if not all(os.path.exists(f'{wd}/{f}') for f in ('win.json', 'sv.npy', 'truth.npy', 'pap.npy')): refuse.append(dict(win=n, why=['files missing'])); continue
    j, shp, dt, tsh, psh = info(wd); seg = j['seg']; rp = os.path.realpath(wd)
    if j['role'] not in ('D1', 'D1b'): why.append(f"role {j['role']}")
    if SPL.get(seg) != 'TRAIN': why.append(f'split {SPL.get(seg)}')
    if seg in RES: why.append('LIST_83c segment')
    if seg in DEVSEGS: why.append('DEV segment')
    if any(x in rp for x in ('LIST_9f7', 'LIST_ec5', 'LIST_153', 'devdata')) or any(x in n or x in j.get('sample', '') or x in rp.replace('_WORK', '') for x in ('0841', '0211', 'TEST', 'LIST_9f7')): why.append('path / name rule')
    if not (len(shp) == 3 and shp[0] == 28 and dt == np.uint8 and tsh == shp[1:] and psh == shp[1:]): why.append(f'shape {shp} {dt} {tsh} {psh}')
    if n in old: why.append('same name as a d1merged window')
    for on, (sa, sg, y0, x0, H, W) in old.items():
        if sa == j['sample'] and sg == seg and y0 < j['y0'] + shp[1] and j['y0'] < y0 + H and x0 < j['x0'] + shp[2] and j['x0'] < x0 + W: why.append(f'overlaps d1merged {on}')
    r = dict(win=n, sample=j['sample'], seg=seg, y0=j['y0'], x0=j['x0'], H=shp[1], W=shp[2], oos_atra8_list=n in OOSA, oos_segment=seg in EL,
             **{k: n in v for k, v in OOSF.items()})
    (refuse if why else admit).append(dict(r, why=why) if why else r)
os.makedirs(M2, exist_ok=True)
for wd in sorted(glob.glob(f'{M1}/a8_*')):
    l = f'{M2}/{os.path.basename(wd)}'
    if not os.path.islink(l): os.symlink(os.readlink(wd), l)
for r in admit:
    l = f"{M2}/{r['win']}"
    if not os.path.islink(l): os.symlink(f"{PM}/{r['win']}", l)
assert len(os.listdir(M2)) == len(old) + len(admit)
from collections import Counter
rep = dict(doc=__doc__, pm_dir=PM, n_pm=len(admit) + len(refuse), n_admitted=len(admit), n_refused=len(refuse), d1merged=len(old), d1merged2=len(old) + len(admit),
           refusals=refuse, admitted=admit, oos_overlap=dict(atra8_list=[r['win'] for r in admit if r['oos_atra8_list']], nonmember_segment=[r['win'] for r in admit if r['oos_segment']],
           **{k: [r['win'] for r in admit if r[k]] for k in OOSF}), samples=Counter(r['sample'] for r in admit), segments=len({r['seg'] for r in admit}),
           new_segments=sorted({r['seg'] for r in admit} - {v[1] for v in old.values()}))
json.dump(rep, open(f'{S}/data/d1merged2_ADMIT.json', 'w'), indent=1)
print('pm', rep['n_pm'], 'admitted', len(admit), 'refused', len(refuse)); print('refusals:', [(r['win'], r['why']) for r in refuse])
print('OOS overlap:', {k: len(v) for k, v in rep['oos_overlap'].items()}); print('samples', dict(rep['samples']), 'segments', rep['segments'], 'new segments', len(rep['new_segments']))
