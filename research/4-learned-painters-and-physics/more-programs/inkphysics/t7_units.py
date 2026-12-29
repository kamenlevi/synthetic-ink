"""units: does -log of the raw frames equal the sum of the volume along the beam? (volume level 4 = 16 px of 9.362 um, plain means)"""
import sys; sys.path.insert(0,'code'); import pub,json,numpy as np
p='PHerc0139/volumes/PLACE-9.362um-1.2m-113keV-masked.zarr/4'; z=json.loads(pub.web(p+'/.zarray')); sh=z['shape']; print(sh,z['chunks'],z.get('dimension_separator')); zc=4
def ch(a): d=pub.web(f'{p}/{zc}/{a[0]}/{a[1]}'); return a,(None if d is None else np.frombuffer(d,np.uint8).reshape(z['chunks']))
n=-(-sh[1]//128); V=np.zeros((128,n*128,n*128),np.uint8)
for (a,b),v in pub.EX.map(ch,[(a,b) for a in range(n) for b in range(n)]):
    if v is not None: V[:,a*128:a*128+128,b*128:b*128+128]=v
s=V[64,:sh[1],:sh[2]].astype(float); mu=np.where(s>0,s*.175/255-.03,0); L=16*9.362e-4
print('slice',zc*128+64,'x16 =',(zc*128+64)*16,'mean grey inside',s[s>0].mean().round(1),'share inside',(s>0).mean().round(3)); print('sum along lines (if 1/cm): through the middle',(mu.sum(0)*L)[sh[2]//2-20:sh[2]//2+21:10].round(3),(mu.sum(1)*L)[sh[1]//2-20:sh[1]//2+21:10].round(3),'widest',(mu.sum(0)*L).max().round(3)); print(pub.flush())
np.save('out/SLICE_L4.npy',s.astype(np.uint8))
