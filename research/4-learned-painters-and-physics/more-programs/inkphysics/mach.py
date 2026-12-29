"""mach.py: the machine as one linear filter, fine -> coarse. H = sum of isotropic Gaussians (widths SIG um) times weights a_j, fitted by least squares on the coarse px of some patches, judged on others."""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,reg as G,patch as P; from scipy import ndimage as ndi
G.STEP['F1']=2.258; SIG=(3.,4.5,6.,8.,11.,16.,25.,45.); VC=9.362; LAY=range(3,25); EDGE=10
def pf(l,n=128): return f'{P.H}/big/P_{l[0]}_{int(l[1])+int(l[3])}_{int(l[2])+int(l[4])}_{n}.npz'
def basis(d,k,sh,sig=SIG,lay=LAY):
    """B[j, layers, N, N]: the fine stack blurred by each Gaussian, read at the coarse px (after the shift). After the first blur (3 um) every second px is enough: 8 times less work, same numbers (test_basis)"""
    out=[]; cur=ndi.gaussian_filter(d[k].astype(np.float32),(sig[0]/G.STEP[k],sig[0]/P.PX[k][0],sig[0]/P.PX[k][0]),mode='nearest',truncate=3.5)[::2,::2,::2]; prev=sig[0]; p=2*P.PX[k][0]; st=2*G.STEP[k]; z,y,x=(v/2 for v in G.coords(d['at'],d[k+'at'],k,sh,lay))
    for s in sig:
        if s>prev: e=(s*s-prev*prev)**.5; cur=ndi.gaussian_filter(cur,(e/st,e/p,e/p),mode='nearest',truncate=3.5); prev=s
        out.append(G.read(G.spline(cur),z,y,x))
    return np.stack(out)
def rough(d,k,sh0,s=6.,lay=range(4,24)):
    """shift found on the decimated stack"""
    cur=ndi.gaussian_filter(d[k].astype(np.float32),(s/G.STEP[k],s/P.PX[k][0],s/P.PX[k][0]),mode='nearest',truncate=3.5)[::2,::2,::2]; S=G.spline(cur); q=dict(P.PX); st=G.STEP[k]
    class R:          # reads in full-px coordinates on the decimated stack
        pass
    old=G.read; G.read=lambda S_,z,y,x,order=3: old(S_,np.asarray(z)/2,np.asarray(y)/2,np.asarray(x)/2,order)
    try: S.shape; r=G.find(d['C'],S,d['at'],d[k+'at'],k,start=sh0,lay=lay)
    finally: G.read=old
    return r
def inner(a): return a[...,EDGE:-EDGE,EDGE:-EDGE]
def normal(B,C):
    """normal equations (with a constant) over the inner px"""
    X=np.concatenate([inner(B).reshape(len(B),-1),np.ones((1,inner(C).size),np.float32)]).astype(np.float64); y=inner(C).ravel().astype(np.float64); return X@X.T,X@y,y@y,y.size
def solve(N,ridge=1e-7): A=sum(n[0] for n in N); b=sum(n[1] for n in N); return np.linalg.solve(A+ridge*np.trace(A)/len(A)*np.eye(len(A)),b)
def predict(B,a): return np.tensordot(a[:-1],B,1)+a[-1]
BANDS=(('w2-3',1/3.2,1/2.),('w3-4.5',1/4.5,1/3.2),('w4.5-7',1/7.,1/4.5),('w7-12',1/12.,1/7.),('w12-25',1/25.,1/12.))
def power(x,layers=None):
    """mean power in the plane by band (coarse px waves), Hann window, per layer: [layers, bands], in grey^2 per px"""
    n=x.shape[-1]; w=np.hanning(n+2)[1:-1]; w=np.outer(w,w); w/=np.sqrt((w**2).mean()); q=np.abs(np.fft.fft2((x-x.mean((1,2),keepdims=True))*w))**2/n**2; f=np.fft.fftfreq(n); r=np.hypot(f[:,None],f[None]); return np.stack([(q*((r>=a)&(r<b))).sum((1,2))/n**2 for _,a,b in BANDS],1)
def cross(x,y):
    n=x.shape[-1]; w=np.hanning(n+2)[1:-1]; w=np.outer(w,w); w/=np.sqrt((w**2).mean()); g=lambda v:np.fft.fft2((v-v.mean((1,2),keepdims=True))*w)/n; q=(g(x)*np.conj(g(y))).real; f=np.fft.fftfreq(n); r=np.hypot(f[:,None],f[None]); return np.stack([(q*((r>=a)&(r<b))).sum((1,2))/n**2 for _,a,b in BANDS],1)
def gain(a,f,sig=SIG): return sum(c*np.exp(-2*np.pi**2*s*s*(f/VC)**2) for c,s in zip(a[:-1],sig))      # f in cycles per coarse px
