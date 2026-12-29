"""surf.py: the sheet's two faces, column by column, in a fine stack, and mean grey against depth below each face, ink against bare."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import json,numpy as np,mach as M,reg as G,patch as P,t13_bands as T,os; from scipy import ndimage as ndi
def labels_at(l,o,d,k,step=2):
    """label (nearest px of the coarse canvas) at every step-th px of the fine stack"""
    lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; at=d['at']; F=d[k]; ny,nx=F.shape[1]//step,F.shape[2]//step; p=P.PX[k][0]; sh=o[k+'sh'][:3]
    y=P.f2c((np.arange(ny)+.5)*step-.5+d[k+'at'][0],k)-sh[1]-at[0]; x=P.f2c((np.arange(nx)+.5)*step-.5+d[k+'at'][1],k)-sh[2]-at[1]; Y,X=np.round(y).astype(int),np.round(x).astype(int); out=np.full((ny,nx),255,np.uint8); ok=(Y>=0)&(Y<176); okx=(X>=0)&(X<176); out[np.ix_(ok,okx)]=lab[np.ix_(Y[ok],X[okx])]; return out
def binned(F,step=2): L,a,b=F.shape; a,b=a//step*step,b//step*step; return F[:,:a,:b].reshape(L,a//step,step,b//step,step).mean((2,4),dtype=np.float32)
def faces(V,thr,mid,reach=16,blur=(1.2,1.,1.)):
    """V [layers, y, x] -> top, bottom (layer, float; nan where there is no sheet within reach of the middle)"""
    S=ndi.gaussian_filter(V,blur); m=S>thr; L=len(V); z=np.arange(L)[:,None,None]; dist=np.where(m,np.abs(z-mid),1e9); c=dist.argmin(0); ok=np.take_along_axis(dist,c[None],0)[0]<=reach
    idx=np.where(~m,z,-1); up=np.maximum.accumulate(np.where(z<=c[None],idx,-1),0)[-1]; idx=np.where(~m,z,L); dn=np.minimum.accumulate(np.where(z>=c[None],idx,L)[::-1],0)[-1]; ok&=(up>=0)&(dn<L)
    u,dn2=np.clip(up,0,L-2),np.clip(dn,1,L-1); g=lambda k:np.take_along_axis(S,k[None],0)[0]; a,b=g(u),g(u+1); top=u+(thr-a)/np.maximum(b-a,1e-3); a,b=g(dn2-1),g(dn2); bot=dn2-1+(a-thr)/np.maximum(a-b,1e-3); return np.where(ok,top,np.nan),np.where(ok,bot,np.nan)
def profile(V,z0,sel,rel,sign=1):
    """mean grey at z0 + sign*rel over the columns in sel"""
    y,x=np.nonzero(sel); z=z0[y,x][:,None]+sign*rel[None]; ok=(z>=0)&(z<=len(V)-1); f=np.clip(np.floor(z).astype(int),0,len(V)-2); w=np.clip(z-f,0,1); v=V[f,y[:,None],x[:,None]]*(1-w)+V[f+1,y[:,None],x[:,None]]*w; return np.where(ok,v,0).sum(0)/np.maximum(ok.sum(0),1)
if __name__=='__main__':
    k=sys.argv[1]; thr={'F2':68.,'F1':74.}[k]; S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(M.pf(l))]; rel=np.arange(-12,33,1.); R=[]
    for l in S:
        d=np.load(M.pf(l)); o=T.load(l); V=binned(d[k]); lab=labels_at(l,o,d,k); mid=P.PX[k][2]-o[k+'sh'][0]*9.362/G.STEP[k]; top,bot=faces(V,thr,mid); ok=np.isfinite(top)&(bot-top>8); a,b=ok&(lab==1),ok&(lab==0); r=[[profile(V,top,s,rel),profile(V,bot,s,rel,-1)] for s in (a,b)]; R.append(np.array(r)); th=(bot-top)*G.STEP[k]; print(l[0],'columns ink',a.sum(),'bare',b.sum(),'thickness um ink %.0f bare %.0f'%(np.median(th[a]),np.median(th[b])),flush=True)
    R=np.array(R); np.savez(f'out/PROF_{k}.npz',R=R,rel=rel); D=R[:,0]-R[:,1]; se=D.std(0,ddof=1)/len(D)**.5; m=D.mean(0)
    for q,nm in ((0,'TOP face (low layer numbers)'),(1,'BOTTOM face')): print(nm,'\n depth um ',*[f'{v*G.STEP[k]:6.0f}' for v in rel[::2]],'\n ink      ',*[f'{v:6.1f}' for v in R[:,0,q].mean(0)[::2]],'\n bare     ',*[f'{v:6.1f}' for v in R[:,1,q].mean(0)[::2]],'\n ink-bare ',*[f'{v:6.1f}' for v in m[q][::2]],'\n error    ',*[f'{v:6.1f}' for v in se[q][::2]])
