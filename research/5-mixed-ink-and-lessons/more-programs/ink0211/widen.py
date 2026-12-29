"""lab ink0211 widen.py: LOOK139_<H>.json -> LOOK139_<H>_v2.json: a letter's own depth shift 2 layers (sd) instead of 1, as the checker advised (01:41: half X is brightest at layer 7, half Y at 4 to 5), and the brightness scaled so that the MEAN over letters at layers 5-7 stays what it was."""
import json, numpy as np, os
H = 'LABS/ink0211/looks'; L = np.arange(17); g = np.random.default_rng(1).standard_normal(20000)
def mean(d, z): return np.mean([np.interp(L - z * a, L, d, left=d[0], right=d[-1]) for a in g[:4000]], 0)
for h in 'XYS':
    J = json.load(open(f'{H}/LOOK139_{h}.json')); d = np.array(J['d']); a, b = mean(d, 1.), mean(d, 2.); f = float(a[5:8].mean() / b[5:8].mean()); J['spread'] = dict(J['spread'], z=2.); J['d'] = [round(float(x * f), 3) for x in d]; J['version'] = '139h-2'; o = f'{H}/LOOK139_{h}_v2.json'; assert not os.path.exists(o); json.dump(J, open(o, 'w'), indent=1); print(h, 'factor', round(f, 3), '| mean over letters by layer, before', a[2:12].round(1).tolist(), '| after', (b * f)[2:12].round(1).tolist())
