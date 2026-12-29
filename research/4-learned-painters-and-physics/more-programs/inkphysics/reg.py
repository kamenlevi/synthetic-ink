"""reg.py: lie a fine stack on the coarse one. sample(F,k,at,grid,shift,zstep): the fine stack, low-passed, read at the coarse px centres."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P; from scipy import ndimage as ndi, fft as sf
VC=9.362; STEP={'F2':2.399,'F1':1.129}          # layer step of the fine stacks in um (F1-t2: measured below, 1.129)
def lowpass(F,k,sig_um):
    """Gaussian of sig_um in all three directions (in the fine stack's own px and layer steps); float32"""
    p=P.PX[k][0]; return ndi.gaussian_filter(F.astype(np.float32),(sig_um/STEP[k],sig_um/p,sig_um/p),mode='nearest',truncate=4)
def coords(at,fat,k,shift=(0,0,0),layers=range(28),lin=None):
    """fine indices of the coarse px centres; shift in coarse px (z,y,x) added to the coarse position"""
    a,b,N,m=[int(v) for v in at]; p,q,mid=P.PX[k]; z=(np.asarray(list(layers),float)-13.5+shift[0])*VC/STEP[k]+mid; y=P.c2f(np.arange(a,a+N)+shift[1],k)-fat[0]; x=P.c2f(np.arange(b,b+N)+shift[2],k)-fat[1]; return z,y,x
def read(S,z,y,x,order=3):
    """separable positions -> tri-cubic read of spline coefficients S"""
    Z,Y,X=np.meshgrid(z,y,x,indexing='ij'); return ndi.map_coordinates(S,[Z,Y,X],order=order,prefilter=False,mode='nearest').astype(np.float32)
def spline(F): return ndi.spline_filter(F,3,output=np.float32,mode='nearest')
def hp(a,s=6): return a-ndi.gaussian_filter(a,(0,s,s),mode='nearest')
def corr(a,b,m=None):
    a,b=a[m] if m is not None else a.ravel(),b[m] if m is not None else b.ravel(); a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9))
def find(C,S,at,fat,k,start=(0,0,0),lay=range(4,24),it=6):
    """shift (z,y,x) in coarse px by Gauss-Newton on the band-passed grey, after a coarse search"""
    lay=list(lay); c=hp(C[lay].astype(np.float32)); inn=np.s_[:,12:-12,12:-12]; best=(-9,None)
    z,y,x=coords(at,fat,k,start,range(-6,34)); f=hp(read(S,z,y,x,1))
    for dz in range(-4,5):                       # whole-px search through FFT in the plane
        g=f[[l+6+dz for l in lay]]; A=np.fft.rfft2(c-c.mean((1,2),keepdims=True)); B=np.fft.rfft2(g-g.mean((1,2),keepdims=True)); r=np.fft.irfft2((np.conj(A)*B).sum(0),s=c.shape[1:]); r=r/np.sqrt((c**2).sum()*(g**2).sum()); i=np.unravel_index(r.argmax(),r.shape); d=[(v+n//2)%n-n//2 for v,n in zip(i,r.shape)]
        if r.max()>best[0]: best=(float(r.max()),(dz,*d))
    s=np.array(start,float)+np.array(best[1],float); hist=[best]
    for _ in range(it):
        e=.25; q=lambda d:hp(read(S,*coords(at,fat,k,tuple(s+np.array(d)),lay)))[inn].ravel(); g=q((0,0,0)); J=np.stack([(q((e,0,0))-q((-e,0,0)))/(2*e),(q((0,e,0))-q((0,-e,0)))/(2*e),(q((0,0,e))-q((0,0,-e)))/(2*e),g,np.ones(g.size,np.float32)],1).astype(np.float64); t=c[inn].ravel().astype(np.float64); sol=np.linalg.lstsq(J.T@J,J.T@t,rcond=None)[0]; st=np.clip(sol[:3]/sol[3],-1,1); s=s+st; hist.append((corr(g,t),tuple(np.round(s,3))))
        if np.abs(st).max()<.005: break
    return s,hist[-1][0],hist
