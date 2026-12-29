""""""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,fineink as FI,mach as M,patch as P,surf as SF,probe as PB,net as NN,reg as G,ink; from scipy import ndimage as ndi,signal
H=P.H; L=json.load(open(f'{H}/out/BARE92.json')); os.makedirs(f'{H}/big/PRICE',exist_ok=True); UB=np.arange(-20.4,31.2,2.4); RB=np.array([-99,55,80,105,999.]); t=time.time(); KC=ink.kern('physics')
def grad(V,fu):
    g=np.zeros(V.shape,np.float32); v=0.; k=np.zeros((11,11))
    for a,b in PB.OFF: k[a//16+1:a//16+7,b//16+1:b//16+7]+=1
    w=np.where(fu,1/np.maximum(k,1),0)/fu.sum()/len(PB.NET); off=[(a,b) for a,b in PB.OFF if w[a//16+1:a//16+7,b//16+1:b//16+7].any()]; q=np.zeros((len(off),8,8),np.float32)
    for i,(a,b) in enumerate(off): q[i,1:7,1:7]=w[a//16+1:a//16+7,b//16+1:b//16+7]
    x=torch.from_numpy(np.stack([V[:,a:a+128,b:b+128] for a,b in off]).astype(np.float32)).requires_grad_(True); s=sum((n(NN.norm(x))*torch.from_numpy(q)).sum() for n in PB.NET); s.backward()
    for i,(a,b) in enumerate(off): g[:,a:a+128,b:b+128]+=x.grad[i].numpy()
    return g,float(s)
for j in [int(k) for k in sys.argv[1].split(',')]:
    if os.path.exists(f'{H}/big/PRICE/{j}.npz'): continue
    z=np.load(f'{H}/big/HOST/{j}.npz')
    if 'bad' in z.files: continue
    d=np.load(M.pf(L[j])); F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; sh=z['sh'][:3]; Fb=SF.binned(F.astype(np.float32)); mid=54.-sh[0]*9.362/2.399; _,bot=SF.faces(Fb,68.,mid); ok=np.isfinite(bot); f0=np.where(ok,bot,0); fs=FI.smooth_nan(f0,ok,20/FI.PX/2); Fb=Fb/2 if Fb.max()>300 else Fb; C=z['C'].astype(np.float32); at,fat=d['at'],d['F2at']; zz,yy,xx=G.coords(at,fat,'F2',sh,range(6,23)); hb,wb=bot.shape; gy=np.interp(np.arange(hb)*2+.5,yy,np.arange(176)); gx=np.interp(np.arange(wb)*2+.5,xx,np.arange(176)); gz=np.interp(np.arange(F.shape[0]),zz,np.arange(17),left=-9,right=99); iy,ix=np.clip(np.round(gy).astype(int),0,175),np.clip(np.round(gx).astype(int),0,175); nu=len(UB)-1; T=np.zeros((2,nu,4)); Nn=np.zeros((nu,4)); HR=np.zeros((nu,3)); HN=np.zeros((nu,3)); ck=[]; O={s:np.load(f'{H}/big/{s}/{j}.npz') if os.path.exists(f'{H}/big/{s}/{j}.npz') else None for s in ('HOST3','HOST4')}
    base=PB.ask(z['C'])
    for v in range(3):
        m=z[f'm{v}']; fu=m.reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
        if fu.sum()<3: continue
        dV=z[f'V{v}'].astype(np.float32)-C; g0,_=grad(C,fu); g1,_=grad(C+.5*dV,fu); row=[float(z[f'share{v}']),float((g0*dV).sum()),float((g1*dV).sum()),float((PB.ask(z[f'V{v}'])-base)[:,fu].mean())]
        for s in ('HOST3','HOST4'):
            o=O[s]; row+=[np.nan,np.nan] if o is None or 'bad' in o.files or (o[f'm{v}']!=m).any() else [float((g0*(o[f'V{v}'].astype(np.float32)-C)).sum()),float((PB.ask(o[f'V{v}'])-base)[:,fu].mean())]
        ck.append(row); mk=m[np.ix_(iy,ix)]&ok; py,px=np.nonzero(mk)
        if len(py)>30000: s=np.random.default_rng(v).choice(len(py),30000,replace=False); w_=len(py)/30000; py,px=py[s],px[s]
        else: w_=1.
        for q,g in enumerate((g0,g1)):
            pc=signal.fftconvolve(np.pad(g,((7,7),(0,0),(0,0))),KC,mode='same')[7:24]*.944/(9.362/FI.PX)**3; lay=np.round(fs[py,px][:,None]-(UB[:-1]+1.2)[None]/FI.PX).astype(int); good=(lay>=0)&(lay<F.shape[0]); lay=np.clip(lay,0,F.shape[0]-1); cz=gz[lay]; good&=(cz>-.5)&(cz<16.5); val=ndi.map_coordinates(pc,[np.clip(cz,0,16),np.repeat(gy[py][:,None],nu,1),np.repeat(gx[px][:,None],nu,1)],order=1,mode='nearest')*good*4*w_; r=np.digitize(Fb[lay,py[:,None],px[:,None]],RB)-1; b=np.repeat(np.arange(nu)[None],len(py),0); T[q]+=np.bincount((b*4+r).ravel(),val.ravel(),nu*4).reshape(nu,4)
            if q==0: Nn+=np.bincount((b*4+r).ravel(),minlength=nu*4).reshape(nu,4)*w_; e=(f0-fs)[py,px]*FI.PX; c=np.repeat(np.digitize(e,(-3,3))[:,None],nu,1); HR+=np.bincount((b*3+c).ravel(),val.ravel(),nu*3).reshape(nu,3); HN+=np.bincount((b*3+c).ravel(),minlength=nu*3).reshape(nu,3)*w_
    np.savez(f'{H}/big/PRICE/{j}.npz',T=T,N=Nn,HR=HR,HN=HN,ck=np.array(ck)); print(j,len(ck),'strokes',f'{time.time()-t:.0f}s',flush=True)
