"""lab purity explore_orient.py (exploration for addendum A2; mid/strong letters ONLY, no faint letter is read): per window, the direction of slowest decay of the
mid/strong ink mask's autocorrelation (lags 100-300 px, 36 directions) and its strength (max / min mean autocorrelation over directions), per scroll and cell."""
import os, sys, json, pickle
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
FS = 'LABS/first_painters/data'; HW = 1024
M = json.load(open(f'{FS}/cgen5/pack/MANIFEST_V5.json')); Q = {q['win']: q for q in M['windows']}; SP = json.load(open(f'{FS}/proxy4/grounds/full255/SPLIT3.json'))
TH = np.deg2rad(np.arange(0, 180, 5)); LAGS = np.arange(100, 301, 10); out = {}
for fold, cells in ((1, ('1A', '1B')), (0, ('0B',))):
    # pickle = the painter lab's own units file (md5 1b803e85 / 76974e4e, checked by feat.py runs), not an outside source
    U = pickle.load(open(f'{FS}/proxy4/grounds/full255/units3_f{fold}.pkl', 'rb'))
    for cell in cells:
        for w in SP['cells'][cell]['train']:
            q = Q[w]
            if q['sample'] not in ('PHerc0139', 'PHerc0814') or U[w] is None or U[w]['n'] == 0: continue
            o = U[w]; b = (o['tmed'] >= 208).astype(int); ms = np.zeros(HW * HW); ms[o['ii'][b[o['iu']] >= 1]] = 1; ms = ms.reshape(HW, HW)
            if ms.sum() < 2000: out[w] = dict(scroll=q['sample'], cell=cell, ms_px=int(ms.sum()), note='too little mid/strong ink'); continue
            f = np.fft.rfft2(ms - ms.mean(), s=(2 * HW, 2 * HW)); ac = np.fft.irfft2(np.abs(f) ** 2); ac /= ac[0, 0]
            prof = []
            for t in TH:
                dy = np.rint(LAGS * np.sin(t)).astype(int); dx = np.rint(LAGS * np.cos(t)).astype(int); prof.append(float(ac[dy % (2 * HW), dx % (2 * HW)].mean()))
            prof = np.array(prof); k = int(np.argmax(prof))
            out[w] = dict(scroll=q['sample'], cell=cell, ms_px=int(ms.sum()), theta_deg=float(np.rad2deg(TH[k])), ac_max=float(prof.max()), ac_min=float(prof.min()), ac_horizontal=float(prof[0]), ac_vertical=float(prof[18]))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for sc in ('PHerc0814', 'PHerc0139'):
    for cell in ('1A', '1B', '0B'):
        W = [v for v in out.values() if v['scroll'] == sc and v['cell'] == cell and 'theta_deg' in v]
        if not W: continue
        th = np.array([v['theta_deg'] for v in W]); a = np.array([v['ac_max'] for v in W]); h = np.array([v['ac_horizontal'] for v in W]); mn = np.array([v['ac_min'] for v in W])
        dev = np.minimum(th, 180 - th)
        print(f'{sc} {cell}: windows {len(W)} | best direction within 10 deg of horizontal: {np.mean(dev <= 10):.2f}, within 20: {np.mean(dev <= 20):.2f} | median |dev| {np.median(dev):.0f} deg | median ac best {np.median(a):.3f} horizontal {np.median(h):.3f} worst {np.median(mn):.3f}')
        print('   directions:', ' '.join(f'{d:.0f}' for d in sorted(th)))
