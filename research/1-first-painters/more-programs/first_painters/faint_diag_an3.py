"""Report-only: cross-window amplitude a = spread(target window) / spread(source) for synthetic faint crops (src = first planted unit; approx)."""
import json, sys, numpy as np, importlib.util
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('g', 'code/gen_v04dev.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
from scipy import ndimage as ndi
from scipy.stats import spearmanr
cfg = g.public_variant(json.load(open('configs/v04dev_A.json')))
D = json.load(open('data/obs_dev/faintdiag_dev3_A.percrop.json'))['rows']; IDX = {i['name']: i for i in json.load(open('data/cbank/PLACE_Bll/INDEX.json'))['items']}
F = [r for r in D if r['st'] == 'faint']; sy = [r for r in F if r['kind'] == 'synth']; re = [r for r in F if r['kind'] == 'real']
SP = {}
for w in sorted({r['win'] for r in F}):
    t = np.load(f'data/d1merged/{w}/truth.npy').astype(np.float32); pap = np.load(f'data/d1merged/{w}/pap.npy').astype(bool)
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; allow = (t <= 64) & ~near & pap; SP[w] = g.spread(np.load(f'data/d1merged/{w}/sv.npy'), allow, cfg)
la = np.array([np.log(SP[r['win']] / IDX[r['src']]['spread']) for r in sy]); sc = np.array([r['sc_pc'] for r in sy])
print('synth log a: mean %.3f sd %.3f p10/50/90 %s  a>1 frac %.2f' % (la.mean(), la.std(), np.round(np.exp(np.percentile(la, [10, 50, 90])), 2), (la > 0).mean()))
print('spearman(log a, sc_pc) synth %.2f' % spearmanr(la, sc)[0])
for lo, hi in ((-9, -.1), (-.1, .1), (.1, 9)):
    m = (la > lo) & (la <= hi); print(f' log a in ({lo},{hi}]: n {m.sum()} mean sc {sc[m].mean():.2f}')
# population: target spread vs spread of real faint units' own windows (a for real == 1)
print('target window spread mean %.1f ; bank faint src spread mean (used) %.1f ; real faint crops own-window spread %.1f' % (np.mean([SP[r['win']] for r in sy]), np.mean([IDX[r['src']]['spread'] for r in sy]), np.mean([SP[r['win']] for r in re])))
