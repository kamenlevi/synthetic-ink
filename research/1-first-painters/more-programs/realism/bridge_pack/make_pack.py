"""lab realism2: numeric bridge pack for the painter lab (made-up data only). paircritic.crossval with seeds (0,) on made-up crops; saves inputs, all folds' margins / correctness, fold 0 seed 0 state and its scores on all A / B crops."""
import importlib.util as IU, json, sys, numpy as np, torch
sp = IU.spec_from_file_location('paircritic', 'LABS/LAB_REALISM_0211/paircritic.py'); CR = IU.module_from_spec(sp); sp.loader.exec_module(CR)
R = dict(CR.RECIPE, seeds=(0,), threads=1); torch.set_num_threads(1)
g = np.random.default_rng(20261218); n, L, H = 60, 12, 80; place = np.repeat([f'P{i:02d}' for i in range(10)], 6)
XB = g.normal(0, 1, (n, L, H, H)).astype(np.float16); XA = (XB.astype(np.float32) + g.normal(0, .3, (n, L, H, H)) + .25 * (np.arange(L) == 4)[None, :, None, None]).astype(np.float16)
yy, xx = np.mgrid[:H, :H]; M = np.broadcast_to(((yy - 40) ** 2 + (xx - 40) ** 2 < 15 ** 2), (n, H, H)).copy(); S = np.broadcast_to(((yy - 40) ** 2 + (xx - 40) ** 2 < 23 ** 2), (n, H, H)).copy()
r = CR.crossval(XA, XB, M, S, place, R); st = r['states'][(0, 0)]; sA = CR.score([st], XA, M, S, R); sB = CR.score([st], XB, M, S, R)
f = 'LABS/LAB_REALISM_0211/bridge_pack/BRIDGE_PACK.npz'
np.savez(f, XA=XA, XB=XB, M=M, S=S, place=place, fold=r['fold'], margin=r['margin'][:, 0], correct=r['correct'][:, 0], scoreA_f0s0=sA, scoreB_f0s0=sB,
         **{f'state_f0s0::{k}': v.numpy() for k, v in st.items()}, epochs=json.dumps({str(k): v for k, v in r['epochs'].items()}), recipe=json.dumps(R), torch=torch.__version__, critic_md5=CR.md5f(CR.__file__))
print('accuracy', np.mean(r['correct']), 'epochs', r['epochs'], 'md5', CR.md5f(f), 'critic', CR.md5f(CR.__file__))
