"""plates.py (INKPHYSICS, 27 Dec 2026): KIND C for the lesson with made ink: calculated ink in even plates (the test page's form, PHerc 0139), laid from the COARSE scan alone. numpy and scipy only; nothing is read but SKIN27.npz beside this file.
    V2, laid = lay(V, outline, strength, rng, twin=False, grey=None, mid=9.5)
V uint8 [17, B, B], 0 = no data, written side = HIGH layers (as the winner's net reads it), the sheet's surface near layer 8; outline bool [B, B], one stroke, best 16 px clear of the rim; strength 1 = as real ink of 0139 measures, a third = a third of the whole change; rng numpy Generator, all lots come from it alone.
twin=True with an rng in the same state: the same plates by the same lots WITHOUT MATTER (what they add is taken off again as even matter, so the sum is nought); to be labelled bare. laid = the px that lie under a plate and 2 px or more inside the outline, by one rule for ink and twin; between the plates (about a quarter of a stroke) the papyrus is nearly as it was: no label there.
mid: the sheet is the peak nearest to layer mid - 1.5; 9.5 for the squares by lot, 7.5 for the packs of 0139, 0841, 0009B (atra9), whose sheets lie higher.
grey = numbers(squares of this roll): (its air, its papyrus). Without it the greys are taken as PHerc 0139's. The rule was learned on 0139 and is laid in 0139's greys, then brought back.
Plates lie only where the face is known; nothing at all is laid (V2 = V, laid empty: draw another place) where that is under half of the outline, or where the face lies more than 4.5 layers from layer 8. No px farther than 8 from the outline changes, empty px stay empty. Whole greys are drawn by lot between the two nearest (plain rounding would drop the many small losses beside a plate and leave a tenth of the ink's sum in the twin).
Chosen without any net, by the seven marks real ink leaves on 0139 (plates/calib.py, 27 Dec): density 98 to 118 and grain 9 to 21, by lot, stroke by stroke (on 0139 that makes the skin +3.5 brighter, real ink there +3.0; real ink of 0841 +1.4, of 0009B +5.3 by the same ruler). This version was never shown to a net; the same form laid with the fine scan's help had .44 [.28, .61] of real ink's answer from the winner's net, its twin .04 (the test page, 25 Dec).
What a plate does: 8 um of the outermost skin under the face smoothed over 20 um are exchanged for solid ink with a grain of its own; the scan's own blur (kernel) is laid over it. The skin that is taken away is not seen in a coarse scan; SKIN27.npz guesses it from the 11 x 5 x 5 greys round each px, learned from bare patches of 0139 that were scanned finely as well, no letter among them, none within 24 voxels of a closed sheet (plates/skin27.py)."""
import os,numpy as np; from scipy import ndimage as ndi,fft as sf; from scipy.spatial import cKDTree
HERE=os.path.dirname(os.path.abspath(__file__)); f4=np.float32; gs=ndi.gaussian_filter
MID=9.5          # the sheet = the peak nearest to layer mid - 1.5 = 8 (lab ownink's find of today: with 7.5 the strange rolls gave the neighbour on every third px)
VC=9.362; PX=2.399; LP=2*PX; AIR=37.; UX=np.arange(-4,7); UY=np.arange(-3,7); NY=len(UY); TOP=0.; THICK=8.; GAIN=.944; ROOM,DOWN,UPW=10,14,12          # room round the stroke's box (px of 4.8 um) and under and over its face (layers of 2.4 um)
FORM=dict(rho=(98.,118.),tex=(9.,21.),share=(.55,.85),patch=(260.,440.),cell=(220.,380.),crack=8.); GREY0=(26.42,130.69)          # 0139's air and papyrus by numbers(); PHerc 0841 28 132, 0009B 36 128
_R=None
def rule():
    global _R
    if _R is None: z=np.load(f'{HERE}/SKIN27.npz'); assert ('clean' in z.files and bool(z['clean'])) or os.environ.get('PLATES_TEST')=='1','only the clean skin rule may lay for a lesson; for trying the wiring set PLATES_TEST=1'; _R=z['B'].astype(np.float64)
    return _R
# ---- the scan (kernel.py): 9.362 um, 113 keV, 1.2 m, Paganin 1000, unsharp 4 at 1.2 px
def Kc(f): x=np.pi*12.39842/113.*1e-10*1.192*(f/9.362e-6)**2; return (5-4*np.exp(-2*np.pi**2*1.44*f*f))*(1+1265.*x)/(1+1000.*x)*np.exp(-2*np.pi**2*1.05**2*f*f)
c2f=lambda i:((i+10.5)*VC-24.)/PX-.5          # px of the coarse scan -> px of 2.4 um
f2c=lambda i:((i+.5)*PX+24.)/VC-10.5
# ---- the face: half way between the sheet's own peak and the dip beside it (face2.half), then slow (form3.flat)
def half(V,thr,mid=7.5,reach=5,drop=6.):
    S=gs(V.astype(f4),(.5,2.,2.)); L=len(V); z=np.arange(L)[:,None,None]; e=np.full((1,)+S.shape[1:],-1e9,f4); up=np.concatenate([e,S[:-1]]); dn=np.concatenate([S[1:],e]); pk=(S>=up)&(S>dn)&(S>thr-12); d=np.where(pk,np.abs(z-(mid-1.5))-.02*(S-thr),1e9); p=d.argmin(0); ok=d.min(0)<reach+1; P=np.take_along_axis(S,p[None],0)[0]
    out=z>=p[None]; mn=np.minimum.accumulate(np.where(out,S,1e9),0); rise=out&(S>mn+3.); r=np.where(rise.any(0),rise.argmax(0),L); lo=np.where(out&(z<=r[None]),S,1e9); D=lo.min(0); ok&=(P-D>=drop); h=(P+D)/2; below=(z>p[None])&(S<h[None]); c=np.where(below.any(0),below.argmax(0),L); ok&=c<L; c=np.clip(c,1,L-1); a=np.take_along_axis(S,(c-1)[None],0)[0]; b=np.take_along_axis(S,c[None],0)[0]; return np.where(ok&(V.min(0)>0),c-1+(a-h)/np.maximum(a-b,1e-3),np.nan),P,D
def slow(V,mid,thr=78.):
    """the face smoothed over 6 px, and where it is known"""
    f,_,_=half(V,thr,mid); hole=V.min(0)==0; ok=np.isfinite(f)&~hole; h,w=f.shape; q=np.where(ok,f,np.median(f[ok]) if ok.any() else 10.); med=np.repeat(np.repeat(ndi.median_filter(q[::3,::3],5),3,0),3,1)[:h,:w]; ok&=np.abs(q-med)<1.5; a=gs(ok*1.,6.); fs=np.where(a>.15,gs(np.where(ok,f,0),6.)/np.maximum(a,1e-3),np.nan); good=np.isfinite(fs)&~ndi.binary_dilation(hole,iterations=4)&(gs(ok*1.,4.)>.6); return np.where(np.isfinite(fs),fs,np.median(q)).astype(f4),good
def cubic(V,z):
    L=len(V); k=np.floor(z).astype(np.int16); t=(z-k).astype(f4); g=lambda j:np.take_along_axis(V,np.clip(k+j,0,L-1).astype(np.intp),0); return g(-1)*(-.5*t+t*t-.5*t**3)+g(0)*(1-2.5*t*t+1.5*t**3)+g(1)*(.5*t+2*t*t-1.5*t**3)+g(2)*(-.5*t*t+.5*t**3)
# ---- greys of a roll
def numbers(squares,n=40,seed=0,mid=MID):
    """squares: any number of stacks [17, h, w] of ONE roll -> (air, papyrus) by one and the same ruler: papyrus = the middle of the sheets' own peaks; air = the lowest twentieth of the dips beside them. Pieces of 192 px by lot"""
    r=np.random.default_rng(seed); P_=[];D_=[]
    for S in squares:
        h,w=S.shape[1:]
        for _ in range(max(1,n//max(len(squares),1))):
            y,x=int(r.integers(0,max(h-192,0)+1)),int(r.integers(0,max(w-192,0)+1)); V=np.asarray(S[:17,y:y+192,x:x+192]); v=V[V>0]
            if len(v)<.8*V.size: continue
            a,b=np.percentile(v,(5,80)); _,p,d=half(V,(a+b)/2,mid); k=(V.min(0)>0)&(p-d>=6)&(d<1e8); P_.append(p[k][::7]); D_.append(d[k][::7])
    p,d=np.concatenate(P_),np.concatenate(D_); return float(np.percentile(d,5)),float(np.median(p))
# ---- the plates on a grid of 2.4 um layers and 4.8 um px
def noise(sh,s,rng): g=gs(rng.standard_normal(sh).astype(f4),s/LP); return (g-g.mean())/g.std()
def patches(sh,L,share,rng,m): g=noise(sh,L/4.4,rng); t=np.quantile(g[m],1-share); return (1/(1+np.exp(-np.clip((g-t)/.02,-60,60)))).astype(f4)
def cracks(sh,L,rng): ny,nx=int(sh[0]*LP/L)+4,int(sh[1]*LP/L)+4; c=np.stack(np.meshgrid(np.arange(ny)-1.5,np.arange(nx)-1.5,indexing='ij'),-1).reshape(-1,2)*L+rng.uniform(0,L,(ny*nx,2)); y,x=np.indices(sh); d,i=cKDTree(c).query(np.stack([y.ravel()*LP,x.ravel()*LP],1),k=2); return ((d[:,1]**2-d[:,0]**2)/(2*np.hypot(*(c[i[:,1]]-c[i[:,0]]).T))).reshape(sh).astype(f4)
def slab(z,lo,up): e=lambda v:np.exp(np.clip(v,-60,60)); return (1/(1+e(-(z-lo)/.35))/(1+e((z-up)/.35))).astype(f4)
class Bed:
    """the scan's view of matter laid in the box b (z0, z1 layers of 2.4 um; y0, y1, x0, x1 px of 4.8 um)"""
    def __init__(s,b,N,o):
        s.b,s.N=b,N; q=s.q=14; sh=((b[1]-b[0])//2+2*q,b[3]-b[2]+2*q,b[5]-b[4]+2*q); s.s=[sf.next_fast_len(k,real=True) for k in sh]; s.sh=sh; fr=[np.fft.fftfreq(s.s[0]),np.fft.fftfreq(s.s[1]),np.fft.rfftfreq(s.s[2])]; k=np.sqrt(fr[0][:,None,None]**2+fr[1][None,:,None]**2+fr[2][None,None,:]**2)*(VC/PX/2); c=[np.cos(np.pi*np.minimum(np.abs(v),.35)/2) for v in fr]; s.K=(np.where(k<.75,Kc(k),0)/(c[0][:,None,None]*c[1][None,:,None]*c[2][None,None,:])).astype(f4)
        z=(np.arange(6,23)-13.5)*VC/PX+54.; y=c2f(np.arange(N))-o; y0,y1,x0,x1=(2*v for v in b[2:]); s.iy,s.ix=(np.flatnonzero((y>a-2*q+6)&(y<e+2*q-7)) for a,e in ((y0,y1),(x0,x1))); s.w=((z>b[0]-2*q)&(z<b[1]+2*q))[:,None,None]; s.at=np.meshgrid(np.clip((z-b[0]-.5)/2+q,0,sh[0]-1),(y[s.iy]-y0-.5)/2+q,(y[s.ix]-x0-.5)/2+q,indexing='ij')
    def __call__(s,D):
        D=D[:D.shape[0]//2*2]; D=np.pad((D[::2]+D[1::2])/2,s.q); Y=sf.irfftn(sf.rfftn(D,s.s,workers=1)*s.K,s.s,workers=1)[:s.sh[0],:s.sh[1],:s.sh[2]].astype(f4); O=np.zeros((17,s.N,s.N),f4); O[np.ix_(range(17),s.iy,s.ix)]=GAIN*ndi.map_coordinates(ndi.spline_filter(Y,3,output=f4,mode='nearest'),s.at,order=3,prefilter=False,mode='nearest')*s.w; return O
def ground(V,grey=None,mid=MID):
    """what the coarse scan says of a place, for any number of strokes on it: slow face, the skin that plates take away, its two levels; in 0139's greys"""
    N=V.shape[1]; c=1.; X=V.astype(f4)
    if grey is not None: c=float(np.clip((GREY0[1]-GREY0[0])/max(grey[1]-grey[0],1.),.5,2.)); X=np.where(V>0,np.clip((X-grey[0])*c+GREY0[0],1,255),0).astype(f4)
    fs,good=slow(X,mid); p=cubic(X,fs[None]-UX[:,None,None].astype(f4)); q=np.pad(p,((0,0),(2,2),(2,2)),mode='edge'); F=np.concatenate([np.concatenate([q[:,a:a+N,b:b+N] for a in range(5) for b in range(5)]),np.ones((1,N,N),f4)]).reshape(276,-1).T; B=rule(); Y=(F@B).T.reshape(-1,N,N).astype(f4); u=fs[None]-np.arange(17,dtype=f4)[:,None,None]; w=np.clip(u-UY[0]+1,0,1)*np.clip(UY[-1]+1-u,0,1); return dict(N=N,c=c,fs=fs,good=good,skin=(cubic(Y[:NY],np.clip(u-UY[0],0,NY-1).astype(f4))*w).astype(f4),lev=np.clip(gs(Y[-1],.7),-1.5,1.5)+fs)
def change(G,J,rng,form=None):
    """-> bare (skin gone, air in its place), grain (of strength one), slope: the change is bare + tex x grain + rho x slope, in 0139's greys; how far each px lies under a plate; and the lots tex, rho"""
    q=dict(FORM,**(form or {})); N=G['N']; lot=lambda v:float(rng.uniform(*v)) if isinstance(v,tuple) else float(v); share,P,L=lot(q['share']),lot(q['patch']),lot(q['cell']); tex,rho=lot(q['tex']),lot(q['rho']); s=[int(v) for v in rng.integers(0,2**31,3)]
    o=int(np.floor(c2f(-.5)))-2; n=(int(np.ceil(c2f(N-.5)))+3-o)//2; y=f2c(2*np.arange(n)+.5+o); i=np.clip(np.round(y).astype(int),0,N-1); m=J[np.ix_(i,i)]; ys,xs=np.nonzero(m); y0,y1,x0,x1=max(ys.min()-ROOM,0),min(ys.max()+ROOM+1,n),max(xs.min()-ROOM,0),min(xs.max()+ROOM+1,n); m=m[y0:y1,x0:x1]
    lv=(ndi.map_coordinates(G['lev'].astype(f4),np.meshgrid(y[y0:y1],y[x0:x1],indexing='ij'),order=1,mode='nearest')+6-13.5)*VC/PX+54.; z0=max(int(np.percentile(lv[m],1))-DOWN,0)//2*2; z1=min((int(np.percentile(lv[m],99))+UPW)//2*2,112); z=np.arange(z1-z0,dtype=f4)[:,None,None]; bed=Bed((z0,z1,y0,y1,x0,x1),N,o); A=slab(z,(lv-z0+(TOP-THICK)/PX)[None],(lv-z0+TOP/PX)[None])
    d=cracks(m.shape,L,np.random.default_rng(s[0])); on=(patches(m.shape,P,share,np.random.default_rng(s[1]),m)/(1+np.exp(-np.clip((d-q['crack']/2)/1.5,-60,60)))*gs(m.astype(f4),12/LP)).astype(f4); T=gs(np.random.default_rng(s[2]).standard_normal(A.shape).astype(f4),(12/PX,12/LP,12/LP)); T/=T.std()
    full,slope,g=bed(A),bed(A*on[None]),bed(A*on[None]*T); k=np.s_[2:14]; cov=np.clip((slope[k]*full[k]).sum(0)/np.maximum((full[k]**2).sum(0),1e-3),0,1.1); return -AIR*slope-cov[None]*G['skin'],g,slope,cov,tex,rho
def mix(b,g,s,J,tex,rho,twin=False):
    """the change of the ink or of its twin, whose sum is nought; nothing farther than 8 px from the outline"""
    near=ndi.binary_dilation(J,iterations=8)[None]; d=(b+tex*g)*near; s=s*near; return d-d.sum()/s.sum()*s if twin else d+rho*s
def lay(V,outline,strength,rng,twin=False,grey=None,mid=MID,G=None,form=None):
    seed=int(rng.integers(2**63-1)); V=np.asarray(V); J0=np.asarray(outline,bool); no=np.zeros(J0.shape,bool); G=ground(V,grey,mid) if G is None else G; J=J0&G['good']
    if J.sum()<150 or J.sum()<.5*J0.sum() or abs(float(np.median(G['fs'][J]))-8)>4.5: return V.copy(),no
    b,g,s,cov,tex,rho=change(G,J,np.random.default_rng(seed),form); d=mix(b,g,s,J,tex,rho,twin)*float(strength)/G['c']; d=np.where(np.abs(d)<.02,0,d); V2=np.where(V>0,np.clip(np.floor(V+d+np.random.default_rng([seed,1]).random(d.shape)),1,255),0).astype(np.uint8); return V2,(ndi.distance_transform_edt(J)>=2)&(cov>.5)
