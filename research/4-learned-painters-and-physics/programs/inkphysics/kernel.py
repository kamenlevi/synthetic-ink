"""kernel.py: what the coarse scan (9.362 um, 113 keV, 1.2 m, Paganin 1000, unsharp 4 at 1.2 px) makes of a point of matter, absolute (its sum is 1: mass is kept). K(f) = unsharp x phase left by Paganin x blur of detector, turning and cutting (one Gaussian, SB px).
SB is the one number taken from the data: K / (what the 2.4 um scan itself does to a point) must be the filter measured between the two scans (mach.py)."""
import numpy as np
LAM=lambda E:12.39842/E*1e-10
def unsharp(f,s=1.2,c=4.): return 1+c-c*np.exp(-2*np.pi**2*s*s*f*f)          # f in cycles a px of that scan
def phase(f,D,E,z,db,true): x=np.pi*LAM(E)*z*(f/D)**2; return (1+true*x)/(1+db*x)
SB=1.05; DB113=1265.; DB78=1645.
def Kc(f,sb=SB,D=9.362e-6,z=1.192,E=113.,db=1000.,true=DB113,c=4.,s=1.2): return unsharp(f,s,c)*phase(f,D,E,z,db,true)*np.exp(-2*np.pi**2*sb*sb*f*f)
def Kf2(f_coarse,sb=1.15): f=f_coarse*2.399/9.362; return unsharp(f)*phase(f,2.399e-6,78.,.2197,1000.,DB78)*np.exp(-2*np.pi**2*sb*sb*f*f)
def grid(K,r=8,over=4):
    """K as numbers on a (2r+1)^3 grid of coarse px (made on a wider grid, then cut and set to sum 1)"""
    n=4*r*2; f=np.fft.fftfreq(n); R=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2); k=np.fft.fftshift(np.fft.ifftn(K(R)*(R<=.75)).real); c=n//2; k=k[c-r:c+r+1,c-r:c+r+1,c-r:c+r+1]; return (k/k.sum()).astype(np.float32)
def grid_p4(r=8):
    """Paris 4: the 2.4 um scan (78 keV, .22 m, Paganin 1000, unsharp 4 at 1.2 px of 2.4 um) averaged over 4 x 4 x 4 voxels to 9.6 um"""
    n=4*r*2; f=np.fft.fftfreq(n,1/4.); g=lambda a:np.sinc(a)/np.where(np.abs(np.sinc(a/4))<1e-6,1,np.sinc(a/4)); m=n*4 if False else n; f=np.fft.fftfreq(4*n)*4; k=np.zeros((2*r+1,)*3,np.float32); F=[f,f,f]; R=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2).astype(np.float32) if 4*n<=160 else None; b=np.sinc(f).astype(np.float32)
    if R is None: n2=128; f=np.fft.fftfreq(n2)*4; R=np.sqrt(f[:,None,None]**2+f[None,:,None]**2+f[None,None,:]**2).astype(np.float32); b=np.sinc(f).astype(np.float32); n4=n2
    else: n4=4*n
    X=Kf2(R*9.362/9.6)*(b[:,None,None]*b[None,:,None]*b[None,None,:]); q=np.fft.fftshift(np.fft.ifftn(X).real); c=n4//2; w=np.arange(-r,r+1)*4+c; w=w[(w>=0)&(w<n4)]; h=q[np.ix_(w,w,w)]; o=(2*r+1-len(w))//2; k[o:o+len(w),o:o+len(w),o:o+len(w)]=h; return (k/k.sum()).astype(np.float32)
def line(K,z):
    """response in depth to an endless flat film of unit mass, at distances z (px)"""
    f=np.linspace(-.75,.75,3001); return (K(np.abs(f))[None]*np.cos(2*np.pi*f[None]*np.asarray(z)[:,None])).sum(1)*(f[1]-f[0])
if __name__=='__main__':
    m={0.:.944,.05:1.082,.1:1.175,.15:1.154,.2:.97,.25:.69,.3:.435,.35:.254,.4:.141,.45:.074,.5:.035}; f=np.array(list(m)); h=np.array(list(m.values()))/.944; print('wave number      ',*[f'{v:6.2f}' for v in f]); print('measured C / F2  ',*[f'{v:6.3f}' for v in h])
    for sb in (.95,1.0,1.05,1.1,1.15): r=Kc(f,sb)/Kf2(f); print(f'by physics, blur {sb:.2f}',*[f'{v:6.3f}' for v in r],' misfit',round(float(np.sqrt(np.mean((r[:9]-h[:9])**2))),3))
    z=np.arange(-6,6.5,.5); print('film of mass 25 in depth (grey):',dict(zip(z.tolist(),(25*line(Kc,z)).round(2).tolist()))); print('sum',25*line(Kc,np.arange(-30,31)).sum())
