"""paint11.py : PAINTER 11. Ink that is in no scan. From the measured statistics alone (stats11.py) a new pattern is drawn by lot: noise, given real ink's full cross-spectrum (every wave length and direction in each of the 17 layers, and how each pair of layers hangs together), then its greys' spread (MARG rounds), its grey by depth and its strength; nothing of any scan's pattern goes in. Laid on real bare papyrus: under the stroke the papyrus keeps its coarse shape and gets the new fine pattern, over some 10 px at the edge the one passes into the other without a seam."""
import sys,os,glob; sys.path[:0]=['LABS/sameink/ink211','LABS/sameink']; import lay3n as L,numpy as np,cv2; S_,K,G,HO,f4=L.S,L.K,L.G,L.HO,np.float32; N,MG,Z0,SIG=24,192,9.8,6.; LEAN=float(os.environ.get('LEAN',.35)); A_='DISK/Prizes/SAMEINK/BANK_CLEAN/'; ST='DISK/Prizes/PAINTER11/'
dt=lambda m:cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); sd=lambda m:np.where(m,-dt(m),dt(~m)).astype(f4); step=lambda x:(lambda u:u*u*(3-2*u))(np.clip(x,0,1)); h_=np.hanning(N+2)[1:-1]; W2=np.outer(h_,h_).astype(f4); NW=float((W2**2).sum())
class Styles:
    """every measured ink crop is a kind of ink; a new kind lies between two of them, or a little beyond, and has a strength of its own"""
    def __init__(s,rolls=None):
        Z=[np.load(f) for f in sorted(glob.glob(ST+'stats_[0-9].npz'))]; s.z={k:np.concatenate([z[k] for z in Z]) for k in Z[0].files if k not in ('S','Sb')}; s.at=[(a,b) for a,z in enumerate(Z) for b in range(len(z['n']))]; s.S=[np.load(f'{ST}S_{a}.npy',mmap_mode='r') for a in range(len(Z))]; s.Sb=[np.load(f'{ST}Sb_{a}.npy',mmap_mode='r') for a in range(len(Z))]; s.ro=s.z['roll'].astype(str); s.ok=np.flatnonzero(np.isin(s.ro,rolls) if rolls else np.ones(len(s.ro),bool)); s.m={}
        s.m={r:tuple(np.load(f'{ST}mean_{r}.npy')) for r in np.unique(s.ro)}
        s.V=np.load(A_+'V.npy',mmap_mode='r'); s.R=np.load(A_+'R.npy',mmap_mode='r'); s.f=np.load(A_+'D.npz')['f']; s.lv={}
    def spec(s,k,bare): a,b=s.at[k]; own=(s.Sb if bare else s.S)[a][b]; n=float(s.z['nb' if bare else 'n'][k]); w=n/(n+25.); return w*own+(1-w)*s.m[s.ro[k]][int(bare)]
    def steps(s,k):
        """grey and grain of crop k's ink less those of the bare papyrus beside it, by depth (numbers only)"""
        if k not in s.lv:
            i=int(s.z['row'][k]); X=np.asarray(s.V[i]).astype(f4); R=np.asarray(s.R[i]); f=s.f[i]; full=(X>0).all(0)&(f>1); ff=HO.full(np.where(full,f,0),full,9.); P=K.sheet(np.clip(X,1,255),ff); a,b=L.about(P,(R==1)&full),L.about(P,(R==2)&full); s.lv[k]=(a[0]-b[0],a[1]-b[1])
        return s.lv[k]
    def one(s,k):
        """exactly the statistics of crop k (how far statistics alone can go)"""
        d,e=s.steps(k); return dict(S=s.spec(k,False),q=s.z['q'][k],dl=d,dE=e,who=(k,))
    def dial(s,ro,g):
        """the way from bare papyrus (0) over ordinary ink (1) to ink twice as far from it (2) and beyond: a step along the shortest road between the two measured sets of statistics"""
        if (ro,g) not in s.lv:
            ink,bare=(np.asarray(a,np.complex128) for a in s.m[ro]); w,U=np.linalg.eigh(bare); w=np.maximum(w,w.max(-1,keepdims=True)*1e-5); h=(U*np.sqrt(w)[...,None,:])@np.conj(np.swapaxes(U,-1,-2)); i=(U*(1/np.sqrt(w))[...,None,:])@np.conj(np.swapaxes(U,-1,-2)); e,V=np.linalg.eigh(i@ink@i); e=np.clip(e,.05,20.); s.lv[ro,g]=h@((V*(e**((g-1)/2))[...,None,:])@np.conj(np.swapaxes(V,-1,-2)))@i
        return s.lv[ro,g]
    def kind(s,k):
        """WHAT INK DOES TO PAPYRUS in crop k: the change from the statistics of the bare papyrus right beside it to those of the ink (its logarithm)"""
        i=_pow(s.spec(k,True).astype(np.complex128),-.5); return _log(i@s.spec(k,False).astype(np.complex128)@i)
    def mean_kind(s,ro):
        if ('K',ro) not in s.lv: b,i=np.asarray(s.m[ro][1],np.complex128),np.asarray(s.m[ro][0],np.complex128); q=_pow(b,-.5); s.lv['K',ro]=_log(q@i@q)
        return s.lv['K',ro]
    def mean_steps(s,ro):
        """grey and grain by depth, ink less the bare beside it, middle of 80 crops of a scroll"""
        f=f'{ST}steps_{ro}.npz'
        if ('s',ro) not in s.lv:
            if not os.path.exists(f): k=np.random.default_rng(1).permutation(np.flatnonzero(s.ro==ro))[:80]; a=[s.steps(int(q)) for q in k]; np.savez(f,d=np.median([q[0] for q in a],0),e=np.median([q[1] for q in a],0))
            z=np.load(f); s.lv['s',ro]=(z['d'],z['e'])
        return s.lv['s',ro]
    def lean(s,k,g): (d,e),(D_,E_)=s.steps(k),s.mean_steps(s.ro[k]); return g*D_+LEAN*(d-D_),g*E_+LEAN*(e-E_)
    def draw_rel(s,r,P0,ff,ok,home,dial=1.,strength=0.):
        """a kind of ink by lot (between two measured ones, any scroll), of its own strength, done to THIS papyrus: only the change is taken from elsewhere"""
        i,j=(int(q) for q in r.choice(s.ok,2)); w=float(r.uniform(0,1)); g=dial*float(np.exp(r.normal()*strength)); F=S_.slid(P0,(Z0-ff).astype(f4)); F=F-np.stack([G(a,SIG) for a in F]); H=host_spec(F,ok,np.asarray(s.m[home][1],np.complex128)); h=_pow(H,.5); own_=lambda k:s.kind(k)-s.mean_kind(s.ro[k]); S=h@_exp(g*(w*s.mean_kind(s.ro[i])+(1-w)*s.mean_kind(s.ro[j]))+LEAN*(w*own_(i)+(1-w)*own_(j)))@h          # the dial turns what ALL ink of a scroll does; what is special in one crop is half chance (few windows) and comes in part only, undialled
        (d1,e1),(d2,e2)=s.lean(i,g),s.lean(j,g); own=float(F[:,ok].std()); u=lambda k:float(np.clip(np.sqrt(np.einsum('yxaa->',H.real)/np.einsum('yxaa->',np.asarray(s.spec(k,True)).real)),.5,2.))
        q=np.linspace(0,1,41); return dict(S=S,q=np.quantile(F[:,ok],q,axis=1).T,dl=w*d1*u(i)+(1-w)*d2*u(j),dE=w*e1+(1-w)*e2,who=(i,j,round(w,2),round(g,2))),dict(S=H,q=np.quantile(F[:,ok],q,axis=1).T,dl=0*d1,dE=0*e1,who=('bare',))
    def draw(s,r,bare=False,beyond=0.,strength=0.,dial=1.):
        i,j=(int(q) for q in r.choice(s.ok,2)); w=float(r.uniform(0,1)); x=float(np.clip(w+r.uniform(-beyond,beyond),-.3,1.3)); g=float(np.exp(r.normal()*strength)); mix=lambda a,b:x*a+(1-x)*b; (d1,e1),(d2,e2)=s.steps(i),s.steps(j); q='qb' if bare else 'q'
        S=w*s.spec(i,bare)+(1-w)*s.spec(j,bare)
        if not bare and dial!=1.: A=s.dial(s.ro[i],dial); S=A@S@np.conj(np.swapaxes(A,-1,-2)); d1,d2,e1,e2=(dial*q_ for q_ in (d1,d2,e1,e2))
        return dict(S=S,q=mix(s.z[q][i],s.z[q][j]),dl=0*d1 if bare else g*mix(d1,d2),dE=0*e1 if bare else mix(e1,e2)+np.log(g)*2*(np.abs(mix(d1,d2)).max()>0)*0.,who=(i,j,round(w,2),round(g,2)))
def _pow(S,p,lo=1e-5):
    w,U=np.linalg.eigh(S); w=np.maximum(w,w.max(-1,keepdims=True)*lo); return (U*(w**p)[...,None,:])@np.conj(np.swapaxes(U,-1,-2))
def _log(S): w,U=np.linalg.eigh(S); return (U*np.log(np.clip(w,.02,50.))[...,None,:])@np.conj(np.swapaxes(U,-1,-2))
def _exp(S): w,U=np.linalg.eigh(S); return (U*np.exp(np.clip(w,-4,4))[...,None,:])@np.conj(np.swapaxes(U,-1,-2))
def host_spec(F,ok,mean):
    """the fine pattern's statistics of the very papyrus that is painted on (24 px windows of its whole frame), leaning on its scroll's mean"""
    m=cv2.boxFilter(ok.astype(f4),-1,(N,N),anchor=(0,0),normalize=True,borderType=cv2.BORDER_CONSTANT)[:160-N+1,:160-N+1]>.97; at=np.argwhere(m[::6,::6])*6
    if len(at)<20: return mean
    p=np.stack([F[:,y:y+N,x:x+N] for y,x in at]); p=p-p.mean((2,3),keepdims=True); f=np.fft.rfft2(p*W2); S=np.einsum('nayx,nbyx->yxab',f,f.conj())/len(at)/NW; w=len(at)/(len(at)+60.); return w*S+(1-w)*mean
def sqrtm(S): w,U=np.linalg.eigh(S); return (U*np.sqrt(np.maximum(w,0))[...,None,:])@np.conj(np.swapaxes(U,-1,-2))
def spread(A):
    """a matrix field on the 24 px frequency grid (half plane) read on the MG grid"""
    F=np.empty((N,N)+A.shape[2:],np.complex64); F[:,:N//2+1]=A; ky=(-np.arange(N))%N
    for kx in range(N//2+1,N): F[:,kx]=np.conj(A[ky,N-kx])
    fy,fx=np.fft.fftfreq(MG)*N,np.fft.rfftfreq(MG)*N; y0,x0=np.floor(fy).astype(int),np.floor(fx).astype(int); wy,wx=(fy-y0).astype(f4)[:,None,None,None],(fx-x0).astype(f4)[None,:,None,None]; g=lambda a,b:F[np.ix_((y0+a)%N,(x0+b)%N)]; return (1-wy)*((1-wx)*g(0,0)+wx*g(0,1))+wy*((1-wx)*g(1,0)+wx*g(1,1))
def colour(T,H): return np.fft.irfft2(np.einsum('yxab,byx->ayx',H,np.fft.rfft2(T)),s=(MG,MG)).astype(f4)
def measured(T,r,n=220): at=r.integers(0,MG-N,(n,2)); p=np.stack([T[:,y:y+N,x:x+N] for y,x in at]); p=p-p.mean((2,3),keepdims=True); f=np.fft.rfft2(p*W2); return np.einsum('nayx,nbyx->yxab',f,f.conj())/n/NW
def pattern(st,r,marg=3):
    """[17, 160, 160] : a pattern drawn by lot with the statistics st"""
    A=sqrtm(st['S']); T=colour(r.normal(size=(17,MG,MG)).astype(f4),spread(A.astype(np.complex64))); q=np.linspace(0,1,st['q'].shape[1])
    for _ in range(marg):
        U=np.empty_like(T)
        for l in range(17): o=np.argsort(np.argsort(T[l],None),kind='stable')/(MG*MG-1.); U[l]=np.interp(o,q,st['q'][l]).reshape(MG,MG)
        M=measured(U,r); M+=np.eye(17)*1e-3*np.trace(M,axis1=2,axis2=3).real[...,None,None]/17+1e-6*np.eye(17); w,V=np.linalg.eigh(M); iv=(V*(1/np.sqrt(np.maximum(w,1e-6)))[...,None,:])@np.conj(np.swapaxes(V,-1,-2)); T=colour(U,spread((A@iv).astype(np.complex64)))
    y,x=(int(a) for a in r.integers(0,MG-160+1,2)); return T[:,y:y+160,x:x+160]
def road(H,S):
    """the least change that turns a pattern with statistics H into one with statistics S (optimal transport between two Gaussian fields): it keeps every fibre where it lies"""
    h,i=_pow(H,.5),_pow(H,-.5); return i@_pow(h@S@h,.5,1e-12)@i
def paint_delta(P0,ff,m,ok,st,H,r,beta=0.,reach=(2.,12.)):
    """"""
    Q=np.where(ok[None],P0,P0[:,ok].mean(1)[:,None,None]).astype(f4); F=S_.slid(Q,(Z0-ff).astype(f4)); F=F-np.stack([G(a,SIG) for a in F]); p=MG-160; Fp=np.pad(F,((0,0),(0,p),(0,p)),mode='reflect'); A=road(H,st['S']).astype(np.complex64); T=np.sqrt(1-beta)*colour(Fp,spread(A))[:,:160,:160]
    if beta>0: T=T+np.sqrt(beta)*pattern(st,r,0)
    z=np.arange(17,dtype=f4); prof=np.interp(Z0-z,L.DS,st['dl']).astype(f4)[:,None,None]; g=1+.2*G(r.normal(size=m.shape).astype(f4),9.)*9*3.5; a=step((reach[1]-sd(m))/(reach[1]-reach[0])).astype(f4)[None]; return P0+a*S_.slid((prof*g[None]+T-F).astype(f4),(ff-Z0).astype(f4))
SHOWS=np.r_[np.full(9,.84),.92,np.ones(7)].astype(f4)          # under11.py, measured without any net: how much of the papyrus's own pattern runs on under real ink, layer by layer (0139 and 0009B: .84 in the front nine layers, all of it behind)
def edges(m,r):
    """where ink fades out: every stroke its own edge by lot (half way 2 to 12 px outside its mark, over 5 to 16 px); edge11.py: real ink's own edge can't be told from the papyrus's ups and downs, so no single one is claimed"""
    n,c=cv2.connectedComponents(m.astype(np.uint8)); a=np.zeros(m.shape,f4)
    for k in range(1,n): h,w=float(r.uniform(2,12)),float(r.uniform(5,16)); a=np.maximum(a,step((h+w/2-sd(c==k))/w))
    return a.astype(f4)
def paint12(P0,ff,m,ok,st,H,r):
    """PAINTER 12. The real papyrus stays with its fibres; in the front layers a small measured share of its fine pattern (1 - SHOWS^2) is drawn anew by lot, over the WHOLE window, so that nothing of the making tells ink from bare; then, only in the strokes, everything is changed the way ink changes papyrus (road, from H to st['S']) and gets ink's grey by depth. -> window with ink, the same window without"""
    Q=np.where(ok[None],P0,P0[:,ok].mean(1)[:,None,None]).astype(f4); F=S_.slid(Q,(Z0-ff).astype(f4)); F=F-np.stack([G(a,SIG) for a in F]); p=MG-160; Fp=np.pad(F,((0,0),(0,p),(0,p)),mode='reflect'); s=SHOWS[:,None,None]; N_=colour(r.normal(size=(17,MG,MG)).astype(f4),spread(sqrtm(H).astype(np.complex64))); B=s*Fp+np.sqrt(1-s*s)*N_; AB=colour(B,spread(road(H,st['S']).astype(np.complex64)))[:,:160,:160]; B=B[:,:160,:160]; z=np.arange(17,dtype=f4); prof=np.interp(Z0-z,L.DS,st['dl']).astype(f4)[:,None,None]; g=1+.2*G(r.normal(size=m.shape).astype(f4),9.)*9*3.5; a=edges(m,r)[None]; back=lambda T:S_.slid(T.astype(f4),(ff-Z0).astype(f4)); bare=P0+back(B-F); return P0+back(B-F+a*(AB-B+prof*g[None])),bare
def paint(P0,ff,m,lv,E,st,r,marg=3,reach=(2.,12.),T=None):
    """stroke m painted on the papyrus P0 (its face ff; lv, E the grey and grain by depth of the papyrus round the place)"""
    H=S_.slid(P0,(Z0-ff).astype(f4)); Hc=np.stack([G(a,SIG) for a in H]); T=pattern(st,r,marg) if T is None else T; z=np.arange(17,dtype=f4); prof=np.interp(Z0-z,L.DS,st['dl']).astype(f4)[:,None,None]; g=1+.2*G(r.normal(size=m.shape).astype(f4),9.)*9*3.5; I=S_.slid((Hc+prof*g[None]+T).astype(f4),(ff-Z0).astype(f4))
    for _ in range(2): l,e=L.about(K.sheet(np.clip(I,1,255),ff),m); I=L.refit(I,ff,l,e,lv+st['dl'],E+st['dE'])
    a=step((reach[1]-sd(m))/(reach[1]-reach[0])).astype(f4)[None]; c=lambda V:np.stack([G(q,SIG) for q in V]); Ic,Pc=c(I),c(P0); return (1-a)*Pc+a*Ic+np.cos(a*np.pi/2)*(P0-Pc)+np.sin(a*np.pi/2)*(I-Ic)
