""""""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgen_d as C, cgen_d_check as K
from cgen_check import segboot
V = C.PackD(f'{C.DATA}/pack_val.npz'); net = C.load_net(sys.argv[1]); it, zok = K.collect(V, net)
seg = np.array([d['meta']['seg'] for d in it]); stp = np.array([d['meta']['strength'] for d in it]); core = [d['w'] >= .5 for d in it]
PG = np.stack([(d['out'].astype(np.float32) - d['Bt'])[:, c].mean(1) for d, c in zip(it, core)]); PB = np.stack([(d['xb'].astype(np.float32) - d['Bt'])[:, c].mean(1) for d, c in zip(it, core)])
PR = np.stack([(d['xr'].astype(np.float32) - d['Br'])[:, c].mean(1) for d, c in zip(it, core)])
far = [~C.dil(d['w'] > .02, 8) for d in it]
e = np.array([[K.dog_e(d['out'], c, .5, 1), K.dog_e(d['out'], f & d['okb'], .5, 1), K.dog_e(d['xr'], c, .5, 1), K.dog_e(d['xr'], f & d['okr'], .5, 1), K.dog_e(d['xb'], c, .5, 1), K.dog_e(d['xb'], f & d['okb'], .5, 1)] for d, c, f in zip(it, core, far)])
print('zero-dose identical', zok, 'n', len(it))
print('fine band in/out gen %.3f real %.3f blank %.3f' % (e[:, 0].mean() / e[:, 1].mean(), e[:, 2].mean() / e[:, 3].mean(), e[:, 4].mean() / e[:, 5].mean()))
for st in ('faint', 'mid', 'strong'):
    j = stp == st; mr = PR[j].mean(0)
    print(st, j.sum(), 'real', PR[j].mean(0).round(1).tolist()); print('   gen ', PG[j].mean(0).round(1).tolist()); print('   blank', PB[j].mean(0).round(1).tolist())
    print('   amp gen %.2f blank %.2f  |wD| rms grey %.2f' % (PG[j].mean(0) @ mr / (mr @ mr), PB[j].mean(0) @ mr / (mr @ mr), np.sqrt(np.mean([((d['out'].astype(np.float32) - d['xb'])[:, c] ** 2).mean() for d, c, jj in zip(it, core, j) if jj]))))
