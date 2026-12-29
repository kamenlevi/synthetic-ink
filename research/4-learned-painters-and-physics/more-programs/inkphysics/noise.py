"""noise.py: the coarse scan's own noise in a flattened layer, CALCULATED from the raw flat fields: photon noise behind the sample (flat noise / T), Paganin (delta/beta 1000, 113 keV, 1.192 m) x unsharp (4 at 1.2 px), ramp, N views a half turn, trilinear cut of the layers.
S3(nu_r, nu_z) = (pi/N) nu_r |H|^2 P(nu_r, nu_z) in value per px; grey = value / (9.362e-4 cm) / (.175/255). Returned: grey^2 by wave band as mach.power gives it."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np
from mach import BANDS
D=9.362e-6; GREY=.175/255
def filt(f,db=1000.,E=113.,z=1.192,uc=4.,us=1.2,D=D): lam=12.39842/E*1e-10; return (1+uc-uc*np.exp(-2*np.pi**2*us**2*f**2))/(1+np.pi*lam*z*db*f**2/D**2)
def nps2d(): 
    z=np.load(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/out/RAWNOISE.npz'); S=z['flat'].mean(0); n=S.shape[0]; f=np.fft.fftfreq(n); r=np.hypot(f[:,None],f[None]); e=np.linspace(0,.72,37); i=np.digitize(r.ravel(),e)-1; m=np.array([np.median(S.ravel()[i==k]) if (i==k).any() else np.nan for k in range(36)]); c=(e[1:]+e[:-1])/2; ok=np.isfinite(m); return c[ok],m[ok]
def bands(T=.25,N=5250,H=filt,n=128):
    c,P=nps2d(); g=(np.arange(n)-n//2)/n; vz,vt=np.meshgrid(g,g,indexing='ij'); out=np.zeros((n,n)); W=lambda v:(2+np.cos(2*np.pi*v))/3
    for vn in g: r=np.hypot(vt,vn); f=np.hypot(r,vz); ok=(r<=.5); out+=np.where(ok,np.pi/N*r*H(f)**2*np.interp(np.hypot(r,vz),c,P)/T,0)*W(vn)/n
    out*=W(vz)*W(vt)/(D*100)**2/GREY**2; rr=np.hypot(vz,vt); return np.array([out[(rr>=a)&(rr<b)].sum()/n**2 for _,a,b in BANDS]),out.sum()/n**2
if __name__=='__main__':
    b,t=bands(); print('calculated noise of a layer, grey^2 by band',dict(zip([q[0] for q in BANDS],b.round(3))),'whole swing %.2f grey'%t**.5); b0,t0=bands(H=lambda f:np.ones_like(f)); print('without the phase filter (pag0), same grey scale',b0.round(1),'swing %.1f grey'%t0**.5)
    f=np.array([.05,.1,.2,.3,.4,.5]); print('filter',filt(f).round(4))
