"""ink.py: THE GENERATOR. Any stack of layers of a coarse scan + a stroke's outline + a few physical numbers -> the same stack with ink.
  paint(V, outline, par, seed) -> uint8 stack.   V uint8 [layers, y, x] (0 = no data), outline float or bool [y, x].
Physics: ink is a film of mass M (grey x px, as the scan stores it) lying on the WRITTEN face of the sheet. The scan is a fixed linear blur of matter (kernel.py), so ink's share of the picture is  dV = K * film , and it is ADDED. No paste, no seam; where the film is nil the stack is unchanged bit for bit.
par: mass   mean film mass inside the outline, grey x px
     vary   spread of the mass inside a stroke, as a share of the mean;   grain  its correlation length (px, Gauss sigma)
     edge   softness of the outline (px, Gauss sigma);   grow  px the outline is widened by
     fill   share of the film that seeks the grooves of the face (0 = even film); depth  where the film's middle lies, px outward from the face (soaked in: negative); soak its spread in depth (px)
     pore   share of the free room that ink fills inside the sheet's skin; skin  how deep (px) below the face; sat  grey of a solid (room = sat less papyrus). The room is read from the coarse scan itself, taken back through the machine (what it shows; what it can't show is left out)
     level  how far the film levels out the face: its place follows the face smoothed over this many px (0 = follows every fibre)
     cover  share of the papyrus' own pattern that ink hides in the sheet's skin; own  strength of the pattern ink puts there instead, as a share of the papyrus' own as the coarse scan shows it; or ownb  its true strength in the four wave bands 2.1-4.3-8.5-17-34 px, grey x px; thick  thickness (px) of that skin. The pattern hidden is the host's, read from the coarse scan; ink's own has the same spectrum with new phases, drawn by lot
     side   +1: written face towards high layer numbers (0139 as the packs store it), -1: low
     thr    grey half-way between air and papyrus; mid, reach: which layer the sheet is sought at"""
import numpy as np; from scipy import ndimage as ndi, fft as sf; import kernel as KE
STD=dict(mass=25.,vary=.5,grain=3.,edge=1.5,grow=0.,fill=0.,depth=.15,soak=.3,pore=0.,skin=2.,sat=161.,cover=0.,own=0.,thick=1.,ownb=(),level=0.,side=1,thr=78.,mid=7.5,reach=5,K='physics')
_K={}
def kern(name,r=7):
    """name: 'physics', or a tuple of changes to kernel.Kc as ((key, value), ..)"""
    if (name,r) not in _K: _K[name,r]=KE.grid(KE.Kc if name=='physics' else (lambda f:KE.Kc(f,**dict(name))),r)
    return _K[name,r]
def face(V,thr=78.,mid=7.5,reach=5,side=1,blur=(.5,.6,.6)):
    """layer (float) of the written face, column by column: the end of the sheet lying nearest to layer mid; nan where there is none"""
    S=ndi.gaussian_filter(V.astype(np.float32),blur); 
    if side<0: S=S[::-1]; mid=len(V)-1-mid
    m=S>thr; L=len(V); z=np.arange(L)[:,None,None]; dist=np.where(m,np.abs(z-mid),1e9); c=dist.argmin(0); ok=dist.min(0)<=reach; dn=np.where(~m&(z>=c[None]),z,L).min(0); ok&=dn<L; d=np.clip(dn,1,L-1); a=np.take_along_axis(S,(d-1)[None],0)[0]; b=np.take_along_axis(S,d[None],0)[0]; f=d-1+(a-thr)/np.maximum(a-b,1e-3); f=np.where(ok,f,np.nan); return f if side>0 else L-1-f
def field(shape,sig,rng):
    """smooth random picture, mean 0, spread 1"""
    g=rng.standard_normal(shape).astype(np.float32); g=ndi.gaussian_filter(g,sig,mode='wrap') if sig>0 else g; return g/g.std()
def film(f,outline,p,rng):
    """mass a column"""
    m=outline.astype(np.float32)
    if p['grow']: d=ndi.distance_transform_edt(m<.5)-ndi.distance_transform_edt(m>=.5); m=(d<=p['grow']).astype(np.float32)
    if p['edge']: m=ndi.gaussian_filter(m,p['edge'])
    M=p['mass']*m
    if p['vary']: s=np.sqrt(np.log(1+p['vary']**2)); M=M*np.exp(s*field(m.shape,p['grain'],rng)-s*s/2)
    if p['fill']:          # grooves: where the face lies below its own mean over 6 px; share 'fill' of the film goes there in proportion to their depth
        ok=np.isfinite(f); g=np.where(ok,f,0); w=ndi.gaussian_filter(ok*1.,6)+1e-3; h=(ndi.gaussian_filter(g,6)/w-g)*p['side']; h=np.where(ok,np.clip(h,0,None),0); mh=ndi.gaussian_filter(h,12)/(ndi.gaussian_filter(ok*1.,12)+1e-3)+1e-3; M=M*((1-p['fill'])+p['fill']*h/mh)
    return np.where(np.isfinite(f),M,0)
_I={}
def matter(V,name,air=45.):
    """the coarse stack taken back through the machine as far as it can be seen (waves over 4 px): grey of matter without sharpening and blur"""
    L,h,w=V.shape; pad=8; P=np.pad(V.astype(np.float32),((pad,pad),(0,0),(0,0)),mode='edge'); s=[sf.next_fast_len(k,real=True) for k in P.shape]; f=[np.fft.fftfreq(k) for k in s[:2]]+[np.fft.rfftfreq(s[2])]; R=np.sqrt(f[0][:,None,None]**2+f[1][None,:,None]**2+f[2][None,None,:]**2).astype(np.float32); T=1/(1+(R/.27)**8); K=KE.Kc(R) if name=='physics' else KE.Kc(R,**dict(name)); return sf.irfftn(sf.rfftn(P,s)*(T/np.maximum(K,.2)).astype(np.float32),s)[pad:pad+L,:h,:w].astype(np.float32)
def skinmap(V,f,p):
    """the papyrus' own pattern in the skin (grey of matter, waves under about 25 px) at depth p['depth'] from the face, and where it is known"""
    R=matter(V,p['K']); ok=np.isfinite(f)&(V.min(0)>0); z=np.clip(np.where(ok,f,0)+p['side']*p['depth'],0,len(V)-1.001); i=z.astype(int); y,x=np.indices(ok.shape); H=R[i,y,x]*(1-z+i)+R[i+1,y,x]*(z-i); w=lambda s:ndi.gaussian_filter(np.where(ok,H,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); return np.where(ok,H-w(6),0).astype(np.float32),ok
def change(V,outline,par=None,seed=0,r=7,f=None):
    """-> dV float32 (what the ink adds), the film's mass a column, the face"""
    p=dict(STD,**(par or {})); rng=np.random.default_rng(seed); f=face(V,p['thr'],p['mid'],p['reach'],p['side']) if f is None else f; M=film(f,outline,p,rng); L=len(V); pad=r; D=np.zeros((L+2*pad,)+M.shape,np.float32); y,x=np.nonzero(M>1e-3)
    if (p['cover'] or p['own'] or p['ownb']) and outline.any() and np.isfinite(f).any():
        q=np.nonzero(outline); g=40; y0,y1,x0,x1=max(q[0].min()-g,0),min(q[0].max()+g+1,M.shape[0]),max(q[1].min()-g,0),min(q[1].max()+g+1,M.shape[1]); H,ok=skinmap(V[:,y0:y1,x0:x1],f[y0:y1,x0:x1],p); a=np.abs(sf.rfft2(H)); e=sf.rfft2(rng.standard_normal(H.shape).astype(np.float32)); N=sf.irfft2(a*e/np.maximum(np.abs(e),1e-6),H.shape); N*=(np.sqrt((H[ok]**2).mean())/max(np.sqrt((N[ok]**2).mean()),1e-6) if ok.any() else 0); N=p['own']*N
        for (u,v),a in zip(((2.1,4.3),(4.3,8.5),(8.5,17.),(17.,34.)),p['ownb']):
            if a: e=rng.standard_normal(H.shape).astype(np.float32); e=(ndi.gaussian_filter(e,u*.187,mode='wrap') if u>2.2 else e)-ndi.gaussian_filter(e,v*.187,mode='wrap'); N=N+a/p['thick']*e/e.std()
        o=outline[y0:y1,x0:x1].astype(np.float32); o=ndi.gaussian_filter(o,p['edge']) if p['edge'] else o; M=M.copy(); M[y0:y1,x0:x1]+=np.where(ok,o*p['thick']*(N-p['cover']*H),0); y,x=np.nonzero(np.abs(M)>1e-3)
    if p['pore'] and np.isfinite(f).any():
        y0,y1,x0,x1=(lambda q:(q[0].min(),q[0].max()+1,q[1].min(),q[1].max()+1))(np.nonzero(outline)) if outline.any() else (0,0,0,0)
        if y1>y0:
            g=16; y0,y1,x0,x1=max(y0-g,0),min(y1+g,M.shape[0]),max(x0-g,0),min(x1+g,M.shape[1]); q=dict(p,mass=p['pore']); ph=np.clip(film(f[y0:y1,x0:x1],outline[y0:y1,x0:x1],q,rng),0,1); R=matter(V[:,y0:y1,x0:x1],p['K']); l=np.arange(L)[:,None,None]; d=(np.nan_to_num(f[y0:y1,x0:x1],nan=-99)[None]-l)*p['side']; win=1/(1+np.exp(-(d+.15)/.15))*1/(1+np.exp((d-p['skin'])/.25)); S=ph[None]*win*np.clip(p['sat']-R,0,None); D[pad:pad+L,y0:y1,x0:x1]+=S; ys,xs=np.nonzero(S.sum(0)>1e-3)
            if len(ys): y,x=np.r_[y,ys+y0],np.r_[x,xs+x0]; n0=len(y)-len(ys)
            else: n0=len(y)
        else: n0=len(y)
    else: n0=len(y)
    if not len(y): return np.zeros(V.shape,np.float32),M,f
    yy,xx=y[:n0],x[:n0]; fl=f
    if p['level']: ok_=np.isfinite(f); fl=ndi.gaussian_filter(np.where(ok_,f,0),p['level'])/(ndi.gaussian_filter(ok_*1.,p['level'])+1e-3)
    z=fl[yy,xx]+p['side']*p['depth']; n=5 if p['soak'] else 1; q=np.linspace(-1.6,1.6,n) if n>1 else np.zeros(1); w=np.exp(-q*q/2); w/=w.sum()
    for a,b in zip(q,w): t=np.clip(z+a*p['soak'],-pad,L+pad-1.001); i=np.floor(t).astype(int); u=t-i; np.add.at(D,(i+pad,yy,xx),M[yy,xx]*b*(1-u)); np.add.at(D,(i+pad+1,yy,xx),M[yy,xx]*b*u)
    a0,a1,b0,b1=max(y.min()-r,0),y.max()+r+1,max(x.min()-r,0),x.max()+r+1; c=D[:,a0:a1,b0:b1]; k=kern(p['K'],r); s=[sf.next_fast_len(c.shape[i]+2*r,real=True) for i in range(3)]; o=sf.irfftn(sf.rfftn(c,s)*sf.rfftn(k,s),s)[r:r+c.shape[0],r:r+c.shape[1],r:r+c.shape[2]][pad:pad+L]; out=np.zeros(V.shape,np.float32); h=out[:,a0:a1,b0:b1]; h[...]=o[:,:h.shape[1],:h.shape[2]]; return out,D.sum(0),f
def paint(V,outline,par=None,seed=0): d,_,_=change(V,outline,par,seed); o=np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)); return np.where(V>0,o,0).astype(np.uint8)
def tests():
    """known answers"""
    rng=np.random.default_rng(0); V=np.full((17,96,96),45,np.uint8); V[4:10]=115; m=np.zeros((96,96)); m[30:66,30:66]=1; say=lambda t,ok:print('PASS' if ok else 'FAIL',t)
    d,M,f=change(V,m,dict(vary=0,edge=0,soak=0)); say(f'face found where the sheet ends: {np.nanmean(f):.2f} (9.5 expected for equal halves of 45 and 115 at threshold 78: {9+(115-78)/(115-45):.2f})',abs(np.nanmean(f)-(9+(115-78)/70))<.15); say(f'mass kept: {d.sum()/M.sum():.4f}',abs(d.sum()/M.sum()-1)<.02); say('nothing painted: bit for bit the same',(paint(V,np.zeros((96,96)))==V).all() and (paint(V,m,dict(mass=0.))==V).all()); q=paint(V,m); far=np.ones((96,96),bool); far[20:76,20:76]=0; say('papyrus 10 px beside the stroke: bit for bit the same',(q[:,far]==V[:,far]).all()); a=change(V,m,dict(vary=0,soak=0),1)[0]; b=change(V[::-1],m,dict(vary=0,soak=0,side=-1,mid=8.5),1)[0]; say('turned upside down with side -1: the same change upside down',np.abs(a-b[::-1]).max()<.05)
    c=change(V,m,dict(vary=0,edge=0,soak=0,mass=50.))[0]; e=change(V,m,dict(vary=0,edge=0,soak=0,mass=25.))[0]; say('twice the mass, twice the change',np.abs(c-2*e).max()<1e-3); print('change in the middle of the stroke by layer',e[:,48,48].round(1).tolist())
if __name__=='__main__': tests()
