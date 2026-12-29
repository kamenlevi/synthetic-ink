"""ink.py: THE GENERATOR. Any stack of layers of a coarse scan + a stroke's outline + a few physical numbers -> the same stack with ink.
  paint(V, outline, par, seed) -> uint8 stack.   V uint8 [layers, y, x] (0 = no data), outline float or bool [y, x].
Physics: ink is a film of mass M (grey x px, as the scan stores it) lying on the WRITTEN face of the sheet. The scan is a fixed linear blur of matter (kernel.py), so ink's share of the picture is  dV = K * film , and it is ADDED. No paste, no seam; where the film is nil the stack is unchanged bit for bit.
par: mass   mean film mass inside the outline, grey x px
     vary   spread of the mass inside a stroke, as a share of the mean;   grain  its correlation length (px, Gauss sigma)
     edge   softness of the outline (px, Gauss sigma);   grow  px the outline is widened by
     fill   share of the film that seeks the grooves of the face (0 = even film); depth  where the film's middle lies, px outward from the face (soaked in: negative); soak its spread in depth (px; over .9 it is built from more than five sheets, at most .4 px apart, or it would show as five thin films)
     pore   share of the free room that ink fills inside the sheet's skin; skin  how deep (px) below the face; sat  grey of a solid (room = sat less papyrus). The room is read from the coarse scan itself, taken back through the machine (what it shows; what it can't show is left out)
     massrange (lo, hi)  every stroke draws its own mass, log-even between the two (for a scroll whose ink nobody has weighed)
     soakrange (lo, hi)  every stroke draws its own thickness (soak), log-even between the two (for a scroll whose ink nobody has measured)
     platep  < 1: only this share of the strokes, by lot, is cracked into plates; the others carry a whole film whose mass varies by half
     loose  share of the height which the fibres 2-3 px beneath give the surface that is slid away under the stroke before the ink is laid (loosen.py: wet papyrus, no matter added; .738 leaves .68 of the coupling, as measured under real ink); looserange (lo, hi)  every stroke draws its own share, evenly;  looseroll > 0: CONTROL, the slide is moved aside by so many px and follows nothing
     spread  how much the strength (all of ink's marks together) differs from stroke to stroke (log-normal);   coat  matter as loose as papyrus itself that thickens the sheet under ink, laid outside the face, grey x px;   even  how far that coat levels the face: it is thicker by this share of how deep a place lies below the mean face (6 px), thinner on ridges
     bind   share by which ink weakens the pattern of matter AROUND the face, from 2.5 px outside to 1.5 px inside: loose fibres are glued down, relief is evened out. The scan's noise stays as it is
     patch  share of the stroke that carries the skin, in smooth spots of about plen px (Gauss sigma); 0 = the whole stroke evenly. mass, cover, own and bind then hold INSIDE the spots
     patchrange (lo, hi)  every stroke draws its own patch share, log-even between the two
     level  how far the film levels out the face: its place follows the face smoothed over this many px (0 = follows every fibre)
     cover  share of the papyrus' own pattern that ink hides in the sheet's skin; own  strength of the pattern ink puts there instead, as a share of the papyrus' own as the coarse scan shows it; or ownb  its true strength in the four wave bands 2.1-4.3-8.5-17-34 px, grey x px; thick  thickness (px) of that skin. The pattern hidden is the host's, read from the coarse scan; ink's own has the same spectrum with new phases, drawn by lot
     plate  > 0: the film has CRACKED into plates of about this size (px; mean distance of their middles); crack  width of the cracks (px); lost  share of the plates that have come off; pvar  spread of the plates' thickness over its mean; curl  how far (px) a plate's rim stands further out than its middle, as drying mud curls. The mass stays the mean over the whole stroke
     clear  share of the loose matter in the gap OUTSIDE the inked face (from .4 px outside to clearz px, but not beyond the middle of the gap to the next sheet) that is gone: ink binds the fibres that stand out, and an inked face does not fuse with the next sheet; air  grey of empty space
     side   +1: written face towards high layer numbers (0139 as the packs store it), -1: low
     thr    grey half-way between air and papyrus; mid, reach: which layer the sheet is sought at"""
import numpy as np; from scipy import ndimage as ndi, fft as sf; import kernel as KE
STD=dict(mass=25.,vary=.5,grain=3.,edge=1.5,grow=0.,fill=0.,depth=.15,soak=.3,pore=0.,skin=2.,sat=161.,cover=0.,own=0.,thick=1.,ownb=(),level=0.,spread=0.,strength=1.,massrange=(),soakrange=(),platep=1.,loose=0.,looserange=(),looseroll=0,coat=0.,even=0.,bind=0.,patch=0.,plen=8.,patchrange=(),plate=0.,crack=1.,lost=0.,pvar=.4,curl=0.,clear=0.,clearz=3.,air=45.,side=1,thr=78.,mid=7.5,reach=5,K='physics')
_K={}
def kern(name,r=7):
    """name: 'physics', or a tuple of changes to kernel.Kc as ((key, value), ..)"""
    if name=='p4' and (name,r) not in _K: _K[name,r]=KE.grid_p4(r)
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
def plates(shape,size,crack,lost,pvar,rng,q=4):
    """a cracked film: thickness of the plates (mean 1 over the area) and how far a place lies towards its plate's rim (0 middle, 1 rim), both a px; drawn on a grid q times finer"""
    from scipy.spatial import cKDTree
    h,w=shape; g=size*.93; ny,nx=int(h/(g*.866))+6,int(w/g)+6; i,j=np.indices((ny,nx)); P=np.stack([(i-2.5)*g*.866,(j-2.5+.5*(i%2))*g],-1).reshape(-1,2)+rng.normal(0,.22*g,(ny*nx,2)); y,x=np.meshgrid((np.arange(h*q)+.5)/q-.5,(np.arange(w*q)+.5)/q-.5,indexing='ij')
    a,b=(ndi.zoom(field((h//2+2,w//2+2),max(size/8,.6),rng),2*q,order=1)[:h*q,:w*q]*.1*size for _ in range(2)); d,k=cKDTree(P).query(np.stack([y+a,x+b],-1).reshape(-1,2),k=2); gap=(d[:,1]-d[:,0])/2; s=np.sqrt(np.log(1+pvar**2)); t=np.exp(s*rng.standard_normal(len(P))-s*s/2)*(rng.random(len(P))>=lost); c=crack/2*np.exp(.4*rng.standard_normal(len(P)))
    T=np.where(gap>(c[k[:,0]]+c[k[:,1]])/2,t[k[:,0]],0).reshape(h,q,w,q).mean((1,3)).astype(np.float32); e=(1-np.clip(2*gap/size,0,1)).reshape(h,q,w,q).mean((1,3)).astype(np.float32); return T/max(T.mean(),1e-3),e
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
    L,h,w=V.shape; pad=8; P=np.pad(V.astype(np.float32),((pad,pad),(0,0),(0,0)),mode='edge'); s=[sf.next_fast_len(k,real=True) for k in P.shape]; f=[np.fft.fftfreq(k) for k in s[:2]]+[np.fft.rfftfreq(s[2])]; R=np.sqrt(f[0][:,None,None]**2+f[1][None,:,None]**2+f[2][None,None,:]**2).astype(np.float32); T=1/(1+(R/.27)**8); K=KE.Kc(R) if name=='physics' else KE.Kf2(R*9.362/9.6) if name=='p4' else KE.Kc(R,**dict(name)); return sf.irfftn(sf.rfftn(P,s)*(T/np.maximum(K,.2)).astype(np.float32),s)[pad:pad+L,:h,:w].astype(np.float32)
def skinmap(V,f,p):
    """the papyrus' own pattern in the skin (grey of matter, waves under about 25 px) at depth p['depth'] from the face, and where it is known"""
    R=matter(V,p['K']); ok=np.isfinite(f)&(V.min(0)>0); z=np.clip(np.where(ok,f,0)+p['side']*p['depth'],0,len(V)-1.001); i=z.astype(int); y,x=np.indices(ok.shape); H=R[i,y,x]*(1-z+i)+R[i+1,y,x]*(z-i); w=lambda s:ndi.gaussian_filter(np.where(ok,H,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); return np.where(ok,H-w(6),0).astype(np.float32),ok
def _box(V,outline,par=None,seed=0,r=7,f=None):
    """-> dV float32 (what the ink adds), the film's mass a column, the face"""
    p=dict(STD,**(par or {})); g_=p['strength']; p.update(mass=p['mass']*g_,cover=min(p['cover']*g_,1.),ownb=tuple(a*g_ for a in p['ownb'])) if g_!=1 else None; rng=np.random.default_rng(seed); f=face(V,p['thr'],p['mid'],p['reach'],p['side']) if f is None else f
    rim=None
    if p['plate']: T_,rim=plates(outline.shape,p['plate'],p['crack'],p['lost'],p['pvar'],np.random.default_rng(rng.integers(2**32)))
    if p['patch']: g0=field(outline.shape,p['plen'],np.random.default_rng(rng.integers(2**32))); q0=g0[outline>0]; t0=np.quantile(q0,1-p['patch']) if q0.size else 0; outline=np.where(outline>0,outline,0)/(1+np.exp(-(g0-t0)/.15))
    M=film(f,outline,p,rng); M=M*T_ if rim is not None else M; L=len(V); pad=r; D=np.zeros((L+2*pad,)+M.shape,np.float32); y,x=np.nonzero(M>1e-3)
    if p['coat'] or p['even']:          # laid just outside the face, half its own thickness out (papyrus is 70 grey above air)
        o=outline.astype(np.float32); o=ndi.gaussian_filter(o,p['edge']) if p['edge'] else o; ok=np.isfinite(f)&(o>1e-3); T=np.full(f.shape,p['coat']/70.,np.float32)
        if p['even']: g=np.isfinite(f); w=ndi.gaussian_filter(g*1.,6)+1e-3; T=T+p['even']*np.where(g,(ndi.gaussian_filter(np.where(g,f,0),6)/w-np.where(g,f,0))*p['side'],0)
        T=np.clip(T,0,1.5)*o*g_; yy,xx=np.nonzero(ok&(T>1e-4)); h=T[yy,xx]; t=np.clip(f[yy,xx]+p['side']*h/2,-pad,L+pad-1.001); i=np.floor(t).astype(int); np.add.at(D,(i+pad,yy,xx),70*h*(1-t+i)); np.add.at(D,(i+pad+1,yy,xx),70*h*(t-i))
    if (p['cover'] or p['own'] or p['ownb']) and outline.any() and np.isfinite(f).any():
        q=np.nonzero(outline); g=40; y0,y1,x0,x1=max(q[0].min()-g,0),min(q[0].max()+g+1,M.shape[0]),max(q[1].min()-g,0),min(q[1].max()+g+1,M.shape[1]); H,ok=skinmap(V[:,y0:y1,x0:x1],f[y0:y1,x0:x1],p); a=np.abs(sf.rfft2(H)); e=sf.rfft2(rng.standard_normal(H.shape).astype(np.float32)); N=sf.irfft2(a*e/np.maximum(np.abs(e),1e-6),H.shape); N*=(np.sqrt((H[ok]**2).mean())/max(np.sqrt((N[ok]**2).mean()),1e-6) if ok.any() else 0); N=p['own']*N
        for (u,v),a in zip(((2.1,4.3),(4.3,8.5),(8.5,17.),(17.,34.)),p['ownb']):
            if a: e=rng.standard_normal(H.shape).astype(np.float32); e=(ndi.gaussian_filter(e,u*.187,mode='wrap') if u>2.2 else e)-ndi.gaussian_filter(e,v*.187,mode='wrap'); N=N+a/p['thick']*e/e.std()
        o=outline[y0:y1,x0:x1].astype(np.float32); o=ndi.gaussian_filter(o,p['edge']) if p['edge'] else o; M=M.copy(); M[y0:y1,x0:x1]+=np.where(ok,o*p['thick']*(N-p['cover']*H),0); y,x=np.nonzero(np.abs(M)>1e-3)
    if p['bind'] and outline.any() and np.isfinite(f).any():
        q=np.nonzero(outline); g=24; y0,y1,x0,x1=max(q[0].min()-g,0),min(q[0].max()+g+1,M.shape[0]),max(q[1].min()-g,0),min(q[1].max()+g+1,M.shape[1]); c=np.s_[y0:y1,x0:x1]; R=matter(V[:,y0:y1,x0:x1],p['K']); ok=np.isfinite(f[c]); fs=ndi.gaussian_filter(np.where(ok,f[c],0),3)/(ndi.gaussian_filter(ok*1.,3)+1e-3); d=(fs[None]-np.arange(L)[:,None,None])*p['side']; win=1/(1+np.exp(-(d+2.5)/.3))/(1+np.exp((d-1.5)/.3)); o=outline[c].astype(np.float32); o=ndi.gaussian_filter(o,p['edge']) if p['edge'] else o; o=np.where(ndi.gaussian_filter(ok*1.,3)>.3,o,0); S=-min(p['bind']*g_,1.)*win*o[None]*(R-ndi.gaussian_filter(R,(0,6,6))); D[pad:pad+L,y0:y1,x0:x1]+=S; extra=(y0,y1,x0,x1)
    else: extra=None
    if p['clear'] and outline.any() and np.isfinite(f).any():
        q=np.nonzero(outline); g=24; y0,y1,x0,x1=max(q[0].min()-g,0),min(q[0].max()+g+1,M.shape[0]),max(q[1].min()-g,0),min(q[1].max()+g+1,M.shape[1]); c=np.s_[y0:y1,x0:x1]; R=matter(V[:,y0:y1,x0:x1],p['K']); ok=np.isfinite(f[c]); f0=np.where(ok,f[c],0); Z=ndi.gaussian_filter(V[:,y0:y1,x0:x1].astype(np.float32),(.5,1.2,1.2)); l=np.arange(L)[:,None,None]; u=(l-f0[None])*p['side']; near=np.where((u>=0)&(u<=6),Z,1e9); d_=np.where(near.min(0)<1e8,np.take_along_axis(u,near.argmin(0)[None],0)[0],0); lim=np.minimum(p['clearz'],np.maximum(d_,.6)+.5); win=1/(1+np.exp(-(u-.4)/.2))/(1+np.exp((u-lim[None])/.25)); o=outline[c].astype(np.float32); o=ndi.gaussian_filter(o,p['edge']) if p['edge'] else o; o=np.where(ok,o,0); D[pad:pad+L,y0:y1,x0:x1]-=min(p['clear']*g_,1.)*win*o[None]*np.clip(R-p['air'],0,None); extra=(y0,y1,x0,x1) if extra is None else (min(y0,extra[0]),max(y1,extra[1]),min(x0,extra[2]),max(x1,extra[3]))
    if p['pore'] and np.isfinite(f).any():
        y0,y1,x0,x1=(lambda q:(q[0].min(),q[0].max()+1,q[1].min(),q[1].max()+1))(np.nonzero(outline)) if outline.any() else (0,0,0,0)
        if y1>y0:
            g=16; y0,y1,x0,x1=max(y0-g,0),min(y1+g,M.shape[0]),max(x0-g,0),min(x1+g,M.shape[1]); q=dict(p,mass=p['pore']); ph=np.clip(film(f[y0:y1,x0:x1],outline[y0:y1,x0:x1],q,rng),0,1); R=matter(V[:,y0:y1,x0:x1],p['K']); l=np.arange(L)[:,None,None]; d=(np.nan_to_num(f[y0:y1,x0:x1],nan=-99)[None]-l)*p['side']; win=1/(1+np.exp(-(d+.15)/.15))*1/(1+np.exp((d-p['skin'])/.25)); S=ph[None]*win*np.clip(p['sat']-R,0,None); D[pad:pad+L,y0:y1,x0:x1]+=S; ys,xs=np.nonzero(S.sum(0)>1e-3)
            if len(ys): y,x=np.r_[y,ys+y0],np.r_[x,xs+x0]; n0=len(y)-len(ys)
            else: n0=len(y)
        else: n0=len(y)
    else: n0=len(y)
    if not len(y):
        if extra is None: return np.zeros(V.shape,np.float32),M,f
        y,x=np.array([extra[0],extra[1]-1]),np.array([extra[2],extra[3]-1])
    yy,xx=y[:n0],x[:n0]; fl=f
    if p['level']: ok_=np.isfinite(f); fl=ndi.gaussian_filter(np.where(ok_,f,0),p['level'])/(ndi.gaussian_filter(ok_*1.,p['level'])+1e-3)
    z=fl[yy,xx]+p['side']*(p['depth']+(p['curl']*(rim[yy,xx]-.5) if rim is not None else 0)); n=(5 if p['soak']<=.9 else 2*int(np.ceil(1.6*p['soak']/.4))+1) if p['soak'] else 1; q=np.linspace(-1.6,1.6,n) if n>1 else np.zeros(1); w=np.exp(-q*q/2); w/=w.sum()
    for a,b in zip(q,w): t=np.clip(z+a*p['soak'],-pad,L+pad-1.001); i=np.floor(t).astype(int); u=t-i; np.add.at(D,(i+pad,yy,xx),M[yy,xx]*b*(1-u)); np.add.at(D,(i+pad+1,yy,xx),M[yy,xx]*b*u)
    a0,a1,b0,b1=max(y.min()-r,0),y.max()+r+1,max(x.min()-r,0),x.max()+r+1
    if extra: a0,a1,b0,b1=min(a0,extra[0]),max(a1,extra[1]),min(b0,extra[2]),max(b1,extra[3])
    c=D[:,a0:a1,b0:b1]; k=kern(p['K'],r); s=[sf.next_fast_len(c.shape[i]+2*r,real=True) for i in range(3)]; o=sf.irfftn(sf.rfftn(c,s)*sf.rfftn(k,s),s)[r:r+c.shape[0],r:r+c.shape[1],r:r+c.shape[2]][pad:pad+L]; out=np.zeros(V.shape,np.float32); h=out[:,a0:a1,b0:b1]; h[...]=o[:,:h.shape[1],:h.shape[2]]; return out,D.sum(0),f
def change(V,outline,par=None,seed=0,r=7,f=None,room=48):
    """every stroke in its own box (much faster than the whole window; each stroke draws its own lot and, with 'spread', its own strength) -> dV, film mass a column, face"""
    p=dict(STD,**(par or {})); lab,n=ndi.label(ndi.binary_dilation(outline>0,iterations=max(1,int(np.ceil(p['grow'])))) if p['grow'] else outline>0); H,W=outline.shape; box=ndi.find_objects(lab); area=sum((min(b[0].stop+room,H)-max(b[0].start-room,0))*(min(b[1].stop+room,W)-max(b[1].start-room,0)) for b in box); f=face(V,p['thr'],p['mid'],p['reach'],p['side']) if f is None else f
    if n==0: return np.zeros(V.shape,np.float32),np.zeros((H,W),np.float32),f
    if (n==1 and area>.6*H*W or area>1.2*H*W) and not (p['soakrange'] or p['platep']<1 or p['loose'] or p['looserange']): return _box(V,outline,par,seed,r,f)
    out=np.zeros(V.shape,np.float32); M=np.zeros((H,W),np.float32); ss=np.random.SeedSequence(seed).spawn(n)
    for i,b in enumerate(box):
        y0,y1,x0,x1=max(b[0].start-room,0),min(b[0].stop+room,H),max(b[1].start-room,0),min(b[1].stop+room,W); q=np.s_[y0:y1,x0:x1]; o=np.where(lab[q]==i+1,outline[q],0); k=dict(par or {})
        if p['massrange']: k['mass']=float(np.exp(np.random.default_rng(ss[i].spawn(1)[0]).uniform(*np.log(p['massrange']))))
        if p['patchrange']: k['patch']=min(float(np.exp(np.random.default_rng(ss[i].spawn(1)[0]).uniform(*np.log(p['patchrange'])))),.98)
        if p['spread']: k['strength']=float(np.exp(np.random.default_rng(ss[i].spawn(1)[0]).normal(-p['spread']**2/2,p['spread'])))
        if p['soakrange']: k['soak']=float(np.exp(np.random.default_rng(ss[i].spawn(1)[0]).uniform(*np.log(p['soakrange']))))
        if p['platep']<1 and p['plate'] and np.random.default_rng(ss[i].spawn(1)[0]).random()>=p['platep']: k.update(plate=0.,lost=0.,vary=.5)
        Vb,fb=V[:,y0:y1,x0:x1],f[q]; lo_=float(np.random.default_rng(ss[i].spawn(1)[0]).uniform(*p['looserange'])) if p['looserange'] else p['loose']
        if lo_: import loosen as LO; Vn,fb=LO.loosen(Vb,fb,ndi.gaussian_filter(o.astype(np.float32),2.),lo_,p['side'],None if not p['looseroll'] else (lambda a:(int(round(p['looseroll']*np.sin(a))),int(round(p['looseroll']*np.cos(a)))))(np.random.default_rng(ss[i].spawn(1)[0]).uniform(0,2*np.pi))); out[:,y0:y1,x0:x1]+=Vn-Vb; Vb=Vn
        d,m,_=_box(Vb,o,k,ss[i],r,fb); out[:,y0:y1,x0:x1]+=d; M[q]+=m
    return out,M,f
def paint(V,outline,par=None,seed=0): d,_,_=change(V,outline,par,seed); o=np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)); return np.where(V>0,o,0).astype(np.uint8)
def tests():
    """known answers"""
    rng=np.random.default_rng(0); V=np.full((17,96,96),45,np.uint8); V[4:10]=115; m=np.zeros((96,96)); m[30:66,30:66]=1; say=lambda t,ok:print('PASS' if ok else 'FAIL',t)
    d,M,f=change(V,m,dict(vary=0,edge=0,soak=0)); say(f'face found where the sheet ends: {np.nanmean(f):.2f} (9.5 expected for equal halves of 45 and 115 at threshold 78: {9+(115-78)/(115-45):.2f})',abs(np.nanmean(f)-(9+(115-78)/70))<.15); say(f'mass kept: {d.sum()/M.sum():.4f}',abs(d.sum()/M.sum()-1)<.02); say('nothing painted: bit for bit the same',(paint(V,np.zeros((96,96)))==V).all() and (paint(V,m,dict(mass=0.))==V).all()); q=paint(V,m); far=np.ones((96,96),bool); far[20:76,20:76]=0; say('papyrus 10 px beside the stroke: bit for bit the same',(q[:,far]==V[:,far]).all()); a=change(V,m,dict(vary=0,soak=0),1)[0]; b=change(V[::-1],m,dict(vary=0,soak=0,side=-1,mid=8.5),1)[0]; say('turned upside down with side -1: the same change upside down',np.abs(a-b[::-1]).max()<.05)
    c=change(V,m,dict(vary=0,edge=0,soak=0,mass=50.))[0]; e=change(V,m,dict(vary=0,edge=0,soak=0,mass=25.))[0]; say('twice the mass, twice the change',np.abs(c-2*e).max()<1e-3); print('change in the middle of the stroke by layer',e[:,48,48].round(1).tolist())
def paint_file(stack,outline,out,par='{}',seed='0'):
    """ink.py paint STACK.npy OUTLINE.npy OUT.npy ['{"mass": 10, ..}' or a json file] [seed]"""
    import json,os; V=np.load(stack); o=np.load(outline); p=json.load(open(par)) if os.path.exists(par) else json.loads(par); p={k:(tuple(tuple(x) if isinstance(x,list) else x for x in v) if isinstance(v,list) else v) for k,v in p.items()}
    if V.dtype!=np.uint8 or V.ndim!=3 or o.shape!=V.shape[1:]: raise SystemExit('need a uint8 stack [layers, y, x] and an outline [y, x] of the same size')
    if os.path.exists(out): raise SystemExit(out+' is there already')
    W=paint(V,o,p,int(seed)); np.save(out,W); d=W.astype(int)-V; print('painted',int((o>0).sum()),'px;',int((d!=0).any(0).sum()),'columns changed; mean change by layer inside',d[:,o>0].mean(1).round(1).tolist())
if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='paint': paint_file(*sys.argv[2:])
    else: tests()
