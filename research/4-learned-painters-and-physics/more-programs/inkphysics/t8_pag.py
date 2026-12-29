"""t8_pag: the filter between the scan without phase filter (pag0), the weak one (pag50) and the usual one (pag1000), measured on the same raw blocks: same frames, so same noise; the ratio of spectra IS the filter."""
import sys; sys.path.insert(0,'code'); import pub,json,numpy as np,noise as NZ
V={'1000':'PLACE-9.362um-1.2m-113keV-masked','0':'PLACE-9.362um-1.2m-113keV-pag0-masked','50':'PLACE-9.362um-1.2m-113keV-pag50-masked'}
def ch(k,z,y,x): d=pub.web(f'PHerc0139/volumes/{V[k]}.zarr/0/{z}/{y}/{x}'); return None if d is None else np.frombuffer(d,np.uint8).reshape(128,128,128).astype(np.float32)
s=np.load('out/SLICE_L4.npy'); rng=np.random.default_rng(3); g=[(y,x) for y in range(6,46) for x in range(6,46) if s[y*8:y*8+8,x*8:x*8+8].min()>0]; P=[g[i] for i in rng.permutation(len(g))[:4]]; Z=[40,72,100,130]; D={}
for (y,x),z in zip(P,Z):
    D[z,y,x]={k:ch(k,z,y,x) for k in V}; q=D[z,y,x]; print((z,y,x),{k:(None if v is None else (round(float(v.mean()),1),round(float(v.std()),1),'at 0: %.3f, at 255: %.3f'%((v==0).mean(),(v==255).mean()))) for k,v in q.items()},flush=True)
np.savez('out/PAG.npz',**{f'{k}_{z}_{y}_{x}':v for (z,y,x),q in D.items() for k,v in q.items() if v is not None}); print(pub.flush())
