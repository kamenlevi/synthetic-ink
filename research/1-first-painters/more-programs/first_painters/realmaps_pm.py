"""Real argus3 maps for ALL 240 admitted TRAIN windows (data/d1merged2), for place.py. Uses r2.py 7753aff8 check_seg + run_maps UNCHANGED (imported).
The 62 old maps are symlinked (byte-equal); 178 new ones are written to data/real_maps_pm. First re-makes 3 old windows on this device and reports the difference."""
import sys, os, json, glob, hashlib, numpy as np
S = 'LABS/first_painters/'; OUT = f'{S}/data/real_maps_pm'; DEV = sys.argv[1]; sys.path.insert(0, f'{S}/code')
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); assert md5(f'{S}/code/r2.py').startswith('7753aff8'); import r2
OLD = f'{r2.BASE}/real_d1_maps'; W = sorted(glob.glob(f'{S}/data/d1merged2/a8_*')); assert len(W) == 240; new = []; n_old = 0
def link(wd, od):
    os.makedirs(od, exist_ok=True)
    for f in ('sv.npy', 'truth.npy', 'pap.npy', 'win.json'):
        if not os.path.lexists(f'{od}/{f}'): os.symlink(os.path.realpath(f'{wd}/{f}'), f'{od}/{f}')
for wd in W:
    n = os.path.basename(wd); j = json.load(open(f'{wd}/win.json')); assert j['role'] in ('D1', 'D1b'); r2.check_seg(j['seg'], n); od = f'{OUT}/{n}'; link(wd, od)
    if os.path.exists(f'{OLD}/{n}/{r2.MAP}'):
        n_old += 1
        if not os.path.lexists(f'{od}/{r2.MAP}'): os.symlink(f'{OLD}/{n}/{r2.MAP}', f'{od}/{r2.MAP}')
    else: new.append(od)
assert n_old == 62 and len(new) == 178; chk = []
for n in sorted(os.path.basename(d) for d in glob.glob(f'{OLD}/a8_*'))[::25][:3]:
    od = f'{S}/data/place/devcheck/{n}'; link(f'{S}/data/d1merged2/{n}', od); chk.append(od)
r2.run_maps(chk, DEV, 4, f'{S}/logs/realmaps_pm.log', 'devcheck')
for od in chk: d = np.abs(np.load(f'{od}/{r2.MAP}').astype(np.float32) - np.load(f'{OLD}/{os.path.basename(od)}/{r2.MAP}').astype(np.float32)); print('devcheck', os.path.basename(od), 'max', float(d.max()), 'mean', float(d.mean()), flush=True)
r2.run_maps(new, DEV, 4, f'{S}/logs/realmaps_pm.log', 'realmaps_pm')
L = {os.path.basename(wd): md5(f'{OUT}/{os.path.basename(wd)}/{r2.MAP}') for wd in W}; assert all(L[os.path.basename(d)] == md5(f'{d}/{r2.MAP}') for d in glob.glob(f'{OLD}/a8_*'))
json.dump(dict(device_new=DEV, n_old=n_old, n_new=len(new), map_md5=L), open(f'{OUT}/MD5LIST.json', 'w'), indent=1); print('DONE', md5(f'{OUT}/MD5LIST.json'))
