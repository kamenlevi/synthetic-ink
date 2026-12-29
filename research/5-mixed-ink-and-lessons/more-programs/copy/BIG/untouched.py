"""untouched.py OUT NET.npy .. (lab copy): the middle answer on UNTOUCHED px of all kept windows together, by distance from the nearest px a maker changed. Sums only"""
import sys,numpy as np; from scipy import ndimage as nd
o,F=sys.argv[1],sys.argv[2:]; n=200; ch=np.unpackbits(np.load(o+'/PLACES.npz')['ch'][-n:],axis=3).any(1); d=np.stack([nd.distance_transform_edt(~c) for c in ch])[:,16:112,16:112]; kv=np.load(o+'/kv.npy',mmap_mode='r'); ok=np.stack([(np.asarray(v[:16])>0).all(0) for v in kv])[:,16:112,16:112]
for f in F:
    a=np.load(f); print(f.split('/')[-1],' | '.join(f'{lo} to {hi} px: middle {np.median(a[m]):.3f}, .5 or more {np.mean(a[m]>=.5):.3f} ({m.mean():.2f} of all)' for lo,hi in ((1,6),(6,16),(16,32),(32,999)) for m in [ok&(d>=lo)&(d<hi)]))
