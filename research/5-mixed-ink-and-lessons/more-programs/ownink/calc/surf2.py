"""two functions of INKPHYSICS surf.py (72fd5c9b), word for word; surf.py itself runs an old test when imported"""
import numpy as np; from scipy import ndimage as ndi
def binned(F,step=2): L,a,b=F.shape; a,b=a//step*step,b//step*step; return F[:,:a,:b].reshape(L,a//step,step,b//step,step).mean((2,4),dtype=np.float32)
def faces(V,thr,mid,reach=16,blur=(1.2,1.,1.)):
    """V [layers, y, x] -> top, bottom (layer, float; nan where there is no sheet within reach of the middle)"""
    S=ndi.gaussian_filter(V,blur); m=S>thr; L=len(V); z=np.arange(L)[:,None,None]; dist=np.where(m,np.abs(z-mid),1e9); c=dist.argmin(0); ok=np.take_along_axis(dist,c[None],0)[0]<=reach
    idx=np.where(~m,z,-1); up=np.maximum.accumulate(np.where(z<=c[None],idx,-1),0)[-1]; idx=np.where(~m,z,L); dn=np.minimum.accumulate(np.where(z>=c[None],idx,L)[::-1],0)[-1]; ok&=(up>=0)&(dn<L)
    u,dn2=np.clip(up,0,L-2),np.clip(dn,1,L-1); g=lambda k:np.take_along_axis(S,k[None],0)[0]; a,b=g(u),g(u+1); top=u+(thr-a)/np.maximum(b-a,1e-3); a,b=g(dn2-1),g(dn2); bot=dn2-1+(a-thr)/np.maximum(a-b,1e-3); return np.where(ok,top,np.nan),np.where(ok,bot,np.nan)
