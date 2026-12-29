import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np, form3 as F; from scipy import fft as sf
K,N=F.K,F.N; f4=np.float32; z=np.load(F.FS); at=[4,8,16,24,31]; keep=F.DD<=32; near=F.DD<=3; hp=lambda C:sf.irfft2(np.where(F.RR>=F.KMIN,sf.rfft2(C),0),s=(N,N)).astype(f4)
def psd(X):
    S=np.moveaxis(sf.rfft2(X.astype(f4)),(0,1),(2,3)); S=.5*(S+np.swapaxes(S,-1,-2).conj()); w,v=np.linalg.eigh(S); w=np.where((F.RR>=F.KMIN)[...,None],np.maximum(w,0),0); return sf.irfft2(np.moveaxis((v*w[...,None,:])@np.swapaxes(v,-1,-2).conj(),(2,3),(0,1)),s=(N,N))
for nm,C in (('ink',z['ink']),('bare',z['bare']),('twice',2*z['ink']-z['bare'])):
    t=time.process_time(); C=hp(C); v0=np.sqrt(np.einsum('kk->k',C[:,:,0,0])); V=(v0[:,None]*v0[None])[...,None,None]; print(nm,'measured'); 
    for k in (3,5): print('   depth',F.U[k],'along',(C[k,k][0,at]/C[k,k][0,0]).round(2),'across',(C[k,k][at,0]/C[k,k][0,0]).round(2),'grey',v0[k].round(1))
    tau=.02; X=np.where(near,C,np.sign(C)*np.maximum(np.abs(C)-tau*V,0))
    for j in range(10):
        Y=psd(X); X=np.where(keep,np.clip(Y,np.where(near,C-.003*V,C-1.5*tau*V),np.where(near,C+.003*V,C+1.5*tau*V)),Y)
        if j in (0,9): e=(np.abs(Y-C)/V)[:,:,keep]; print(f'   round {j+1}: depth 0 along',(Y[3,3][0,at]/Y[3,3][0,0]).round(2),'across',(Y[3,3][at,0]/Y[3,3][0,0]).round(2),'grey',np.sqrt(Y[3,3][0,0]).round(1),f'| miss middle {np.median(e):.3f}, 99 % {np.quantile(e,.99):.3f}, worst {e.max():.3f}, {time.process_time()-t:.0f}s',flush=True)
