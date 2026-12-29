"""lab purity explore_lines.py (exploration, mid/strong letters ONLY; no faint letter is read): mean autocorrelation of each window's
mid/strong ink mask, per scroll and fold, to see whether lines have one orientation and a regular pitch at this scale."""
import os, sys, json, pickle
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
FS = 'LABS/first_painters/data'; HW = 1024
M = json.load(open(f'{FS}/cgen5/pack/MANIFEST_V5.json')); Q = {q['win']: q for q in M['windows']}; SP = json.load(open(f'{FS}/proxy4/grounds/full255/SPLIT3.json'))
out = {}
for fold, cells in ((1, ('1A', '1B')), (0, ('0B',))):
    # pickle = the painter lab's own units file (md5 1b803e85 / 76974e4e, checked by feat.py runs), not an outside source
    U = pickle.load(open(f'{FS}/proxy4/grounds/full255/units3_f{fold}.pkl', 'rb'))
    for cell in cells:
        for sc in ('PHerc0139', 'PHerc0814'):
            acc = np.zeros((HW, HW)); nw = 0
            for w in SP['cells'][cell]['train']:
                if Q[w]['sample'] != sc or U[w] is None or U[w]['n'] == 0: continue
                o = U[w]; b = (o['tmed'] >= 208).astype(int); ms = np.zeros(HW * HW); ms[o['ii'][b[o['iu']] >= 1]] = 1; ms = ms.reshape(HW, HW)
                if ms.sum() < 2000: continue
                f = np.fft.rfft2(ms - ms.mean(), s=(2 * HW, 2 * HW)); ac = np.fft.irfft2(np.abs(f) ** 2)[:HW, :HW]; acc += ac / ac[0, 0]; nw += 1
            if not nw: continue
            ac = acc / nw; key = f'{sc} {cell}'
            out[key] = dict(windows=nw, along_y=[round(float(ac[l, 0]), 3) for l in range(0, 700, 25)], along_x=[round(float(ac[0, l]), 3) for l in range(0, 700, 25)])
            print(key, 'windows', nw); print('  lag  ', ' '.join(f'{l:5d}' for l in range(0, 700, 50)))
            print('  y-dir', ' '.join(f'{ac[l, 0]:5.2f}' for l in range(0, 700, 50))); print('  x-dir', ' '.join(f'{ac[0, l]:5.2f}' for l in range(0, 700, 50)))
json.dump(out, open('out/EXPLORE_LINES.json', 'w'), indent=1)
