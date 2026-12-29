import sys; sys.argv=['cuts','none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]); import json as js, importlib.util as u
S=side(); M=np.load(f'{C2.OUT}/FM_clearB.npz'); print({k:M[k].shape for k in M.files}); print(S.n, len(S.J), len(set(S.place)), len(set(S.win)))
a=(S.sd<=0).mean((1,2)); print('ink share of 128 crop', np.quantile(a,(0,.1,.5,.9,1)).round(3)); print('deepest px', np.quantile([-s.min() for s in S.sd],(0,.1,.25,.5,.75,.9,1)).round(1)); print('sd range', S.sd.min(), S.sd.max(), S.sd.dtype)
kit=f'{C2.KITS}/{C2.SIDE["B"][0]}'; st=js.load(open(f'{kit}/STORES.json'))['stores']; print(kit, list(st.items())[0]); [print(k, np.load(f'{kit}/{k}_0.npy',mmap_mode='r').shape) for k in ('sv','pap','t')]
print([ (n, bool(u.find_spec(n))) for n in ('maxflow','scipy','skimage','numba','torch')]); print(M['yx'][:2])
import inspect, proof as P; print(P.__file__); print(inspect.getsource(P.reader))
