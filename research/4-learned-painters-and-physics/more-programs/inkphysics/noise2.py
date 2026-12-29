"""noise2.py: the coarse scan's noise in a layer by formula from the raw flats, now in the volumes' own units (stored = true / 2.19) and with the interpolations on the way (undistortion of the frames, backprojection, height of the helix, cutting of the layers); against the noise found in air tiles (t13)."""
import sys; sys.path.insert(0,'code'); import numpy as np,noise as NZ,pickle; from mach import BANDS
W=lambda v:(2+np.cos(2*np.pi*v))/3; c,P=NZ.nps2d(); n=128; g=(np.arange(n)-n//2)/n; vz,vt=np.meshgrid(g,g,indexing='ij')
def bands(T,N,u,k):          # u: how many linear interpolations across (s) and along (z) the frames before the volume
    out=np.zeros((n,n))
    for vn in g: r=np.hypot(vt,vn); f=np.hypot(r,vz); out+=np.where(r<=.5,np.pi/N*r*NZ.filt(f)**2*np.interp(f,c,P)/T*W(r)**u*W(vz)**u,0)*W(vn)/n
    out*=W(vz)*W(vt)/(NZ.D*100)**2/NZ.GREY**2/k**2; rr=np.hypot(vz,vt); return np.array([out[(rr>=a)&(rr<b)].sum()/n**2 for _,a,b in BANDS]),out.sum()/n**2
R=pickle.load(open('out/T13.pkl','rb')); w=np.array([q[3] for q in R['both']],float); air=np.nansum([q[0]*x for q,x in zip(R['both'],w) if np.isfinite(q[0]).all()],0)/sum(x for q,x in zip(R['both'],w) if np.isfinite(q[0]).all()); print('band            ',[b[0] for b in BANDS[:4]]); print('air (measured)  ',air.round(2))
for u in (0,1,2): b,t=bands(.25,5250,u,2.19); print(f'formula, {u} interpolations each way',b[:4].round(2),'swing of a layer %.1f grey'%t**.5)
