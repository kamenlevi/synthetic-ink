"""forms10.py: PHYSICAL FORMS OF INK in the 2.4 um papyrus (the test page; PHerc 0139). A FORM THE NET LIKES IS NOT YET INK: the net likes 45 of 397 bare pieces as much. Fourth version, after six fresh readers.
Each form says where ink's matter lies: a(z, y, x) from 0 to 1 = how far the papyrus' own matter is replaced there. change of matter = a (rho + T - papyrus) + what the form does to the papyrus itself; T = ink's own grain (10 grey, 12 um, no direction). rho, ink's density, is one number a form, set so that the skin gets as bright as real ink's; share = part of the stroke the form covers, one of three.
Grid: depth in layers of 2.4 um, across in px of 4.8 um (2 x 2 fine px averaged; the coarse scan shows nothing under 12 um). f = the written face, lv = f smoothed over 20 um (what a liquid follows), hollow = how deep f lies under its mean over 100 um. All sizes in um; sizes of spots are mean widths at half cover. Inside ink's layer the forms put ink in the papyrus' place (3 to 12 um); real ink only fills pores and lies on top."""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,kernel as KE,reg as G; from scipy import ndimage as ndi,fft as sf; from scipy.spatial import cKDTree
PX=2.399; LP=2*PX; AIR=37.; f4=np.float32; gs=ndi.gaussian_filter
FORMS=dict(
 filmB      =dict(k='film', share=(.27,)),                                  # my film, the reference: 7 um, 8.5 um under the levelled face, a quarter full, even
 filmB_grain=dict(k='film', share=(.27,), tex=30., tlen=20.),               # the same with three times its own grain
 cloud60    =dict(k='patch', L=60., soft=1, share=(.25,.4,.55)),            # full cover, 10 um deep, level on top, in soft clouds
 cloud120   =dict(k='patch', L=120., soft=1, share=(.25,.4,.55)),
 cloud240   =dict(k='patch', L=240., soft=1, share=(.25,.4,.55)),
 patch120   =dict(k='patch', L=120., soft=0, share=(.25,.4,.55)),           # the same with sharp borders
 plate70    =dict(k='plate', L=70., w=12., P=250., share=(.4,.65,1.)),      # a dried film cracked into plates, in patches of .25 mm
 plate120   =dict(k='plate', L=120., w=15., P=250., share=(.4,.65,1.)),
 plate200   =dict(k='plate', L=200., w=20., P=300., share=(.4,.65,1.)),
 rimplate120=dict(k='plate', L=120., w=15., P=250., curl=6., share=(.4,.65,1.)),      # plates with rims curled up by 6 um
 flake70    =dict(k='plate', L=70., w=8., P=0., share=(.3,.5,.75)),         # a cracked film whose plates have flaked off one by one
 flake120   =dict(k='plate', L=120., w=10., P=0., share=(.3,.5,.75)),
 crumb50    =dict(k='crumb', L=50., share=(.15,.3,.45)),                    # lumps up to 10 um high with a smooth top
 crumb100   =dict(k='crumb', L=100., share=(.15,.3,.45)),
 crumb180   =dict(k='crumb', L=180., share=(.15,.3,.45)),
 pool       =dict(k='pool', P=0., share=(.2,.35,.5)),                       # ink filled into the lowest part of the relief, level on top
 pool_spots =dict(k='pool', P=250., share=(.1,.2,.35)),                     # the same, but only in every second stretch of .25 mm
 pool_split =dict(k='pool', P=0., cross=80., share=(.2,.35,.5)),            # filled grooves cracked across the fibres every 40 to 120 um
 press_spots=dict(k='press', sink=.8, L=150., share=(.4,.7,1.)),            # wetted fibres sunk back towards the levelled face, a film of 4 um on them, in patches
 soak       =dict(k='soak', L=150., share=(.4,.7,1.)),                      # ink added in the pores of the top 15 um, in patches
 roof40     =dict(k='roof', L=40., P=250., share=(.4,.7,1.)),               # roofs over hollows narrower than 40 um
 roof80     =dict(k='roof', L=80., P=250., share=(.4,.7,1.)),
 cracknet120=dict(k='net', L=120., w=12., share=(.4,.7,1.)),                # a full film, 10 um deep, with a net of open cracks
 torn       =dict(k='torn', L=150., share=(.07,.15,.3)),                    # the skin torn off with the ink here and there (12 um deep), a full film beside it
 rim70      =dict(k='rim', w=70., share=(.15,.3,.45)),                      # ink heaped along the stroke's border by drying
 # the next six come from two old pictures of real ink in the 2.4 um scan (out/view8a.png, out/view9_752813.png), added 25 Dec 08:0x, before anything was run
 sheet350   =dict(k='plate', L=300., w=8., P=350., share=(.25,.4,.6)),      # large even plates with sharp borders, .35 mm, a few thin cracks
 sheet350c  =dict(k='plate', L=300., w=8., P=350., share=(.25,.4,.6), tex=25., tlen=13.6),   # the same, cloudy inside: blots of about 60 um, dark ones deeper than bright ones (no ink denser than solid)
 press350   =dict(k='press', sink=1., L=350., share=(.25,.4,.6)),           # wetted fibres sunk back wholly in large patches, a film of 4 um on them
 sunk       =dict(k='sunk', L=150., share=(.5,.75,1.)),                     # water only: fibres sink back, matter kept, nothing added; the 'density' 75 to 125 stands for 0 to 100 % of the way
 blister70  =dict(k='blister', L=70., share=(.2,.35,.5)),                   # a film of 8 um over the whole stroke, under it lens-shaped hollows up to 10 um high (gas shut in by the film when the scroll charred)
 blister120 =dict(k='blister', L=120., share=(.2,.35,.5)))
DENSE=lambda name:(75.,150.) if name.startswith('filmB') else (45.,125.) if name=='soak' else (75.,125.)          # allowed density of ink, grey of the fine scan (solid carbon ink about 120)
def noise(sh,s,rng): g=gs(rng.standard_normal(sh).astype(f4),s/LP); return (g-g.mean())/g.std()
def patches(sh,L,share,rng,soft,m):
    if share>=1: return np.ones(sh,f4)
    g=noise(sh,L/4.4,rng); t=np.quantile(g[m],1-share); return (1/(1+np.exp(-np.clip((g-t)/(.5 if soft else .02),-60,60)))).astype(f4)
def cracks(sh,L,rng):
    """a random mosaic of cells of about L um -> distance (um) of every px to its cell's rim, number of the cell"""
    h,x=sh[0]*LP,sh[1]*LP; ny,nx=int(h/L)+4,int(x/L)+4; c=np.stack(np.meshgrid(np.arange(ny)-1.5,np.arange(nx)-1.5,indexing='ij'),-1).reshape(-1,2)*L+rng.uniform(0,L,(ny*nx,2)); y_,x_=np.indices(sh); d,i=cKDTree(c).query(np.stack([y_.ravel()*LP,x_.ravel()*LP],1),k=2); return ((d[:,1]**2-d[:,0]**2)/(2*np.hypot(*(c[i[:,1]]-c[i[:,0]]).T))).reshape(sh).astype(f4),i[:,0].reshape(sh)
def crumbs(sh,L,share,rng,m):
    H=np.zeros(sh,f4); y,x=np.indices(sh); ys,xs=np.nonzero(m); n=0
    while (H[m]>.02).mean()<share and n<6000:
        i=rng.integers(len(ys)); r=L/2/LP*np.exp(rng.normal(0,.3)); a,b=ys[i],xs[i]; s=np.s_[max(int(a-r)-1,0):int(a+r)+2,max(int(b-r)-1,0):int(b+r)+2]; q=1-((y[s]-a)**2+(x[s]-b)**2)/(r*r); H[s]=np.maximum(H[s],np.sqrt(np.clip(q,0,1))); n+=1
    return H
def slab(z,lo,up): e=lambda v:np.exp(np.clip(v,-60,60)); return (1/(1+e(-(z-lo)/.35))/(1+e((z-up)/.35))).astype(f4)
def grain(sh,rng,tlen): T=gs(rng.standard_normal(sh).astype(f4),(tlen/PX,tlen/LP,tlen/LP)); return T/T.std()
def make(name,share,face,mask,RHO,seed,GR=None):
    """face [y, x] in layers, outside = high; mask bool; RHO [layers, y, x] matter -> (base, slope): change of matter = base + rho x slope (straight in rho). GR: ink's grain of unit strength by its length, made once a place"""
    p=dict(tex=10.,tlen=12.); p.update(FORMS[name]); k=p['k']; rng=np.random.default_rng([seed,sum((i+1)*ord(c) for i,c in enumerate(name))]); sh=mask.shape; S=None; ok=np.isfinite(face); f=np.where(ok,face,0).astype(f4); lv=FI.smooth_nan(f,ok,20/LP).astype(f4); f=np.where(ok,f,lv); z=np.arange(RHO.shape[0],dtype=f4)[:,None,None]; m=(gs(mask.astype(f4),12/LP)*(gs(ok*1.,1.5)>.5)).astype(f4); T=p['tex']*(GR[p['tlen']] if GR is not None else grain(RHO.shape,rng,p['tlen'])); T=np.minimum(T,15.) if p['tex']>10 and k!='film' else T; D0=0.
    if k=='film': a=slab(z,(lv-12/PX)[None],(lv-5/PX)[None])*share; T=T+30*noise(sh,90.,rng)[None]
    elif k=='patch': a=slab(z,np.minimum(lv-10/PX,f-3/PX)[None],np.maximum(f,lv)[None]+.5)*patches(sh,p['L'],share,rng,p['soft'],mask)[None]
    elif k=='plate':
        d,cell=cracks(sh,p['L'],rng); cov=patches(sh,p['P'],share,rng,0,mask) if p['P'] else (rng.random(int(cell.max())+1)<share)[cell].astype(f4); on=cov/(1+np.exp(-np.clip((d-p['w']/2)/1.5,-60,60))); up=lv+3/PX+(p['curl']/PX*np.exp(-np.clip(d-p['w']/2,0,None)/18) if 'curl' in p else 0); a=slab(z,(up-8/PX)[None],up[None])*on[None]
    elif k=='crumb': h=crumbs(sh,p['L'],share,rng,mask); a=slab(z,(f-3/PX)[None],np.maximum(f,lv+10/PX*h)[None])*np.clip(h*8,0,1)[None]
    elif k=='pool':
        h=(FI.smooth_nan(f,ok,100/LP)-f)*PX; on=patches(sh,p['P'],.5,rng,0,mask) if p['P'] else np.ones(sh,f4); lev=np.quantile(h[mask&ok],1-min(share/(.5 if p['P'] else 1.),.95)); top=f+np.clip(h-lev,0,14)/PX
        if 'cross' in p: X_=np.indices(sh)[1]*LP+15*noise(sh,60.,rng); c_=np.cumsum(rng.uniform(40,120,int(sh[1]*LP/40)+8))-200; d=np.abs(X_[...,None]-c_).min(-1); on=on/(1+np.exp(-np.clip((d-6.)/1.5,-60,60)))
        a=slab(z,(f-3/PX)[None],top[None])*(np.clip((h-lev)/1.5,0,1)*on)[None]
    elif k=='press': new=f-np.minimum(p['sink']*np.clip(f-lv,0,None),.6*25/PX); W=FI.wet(RHO,f,lv,ok,dict(FI.STD,sink=p['sink'])); on=patches(sh,p['L'],share,rng,0,mask)[None]; a=slab(z,(new-1/PX)[None],(new+3/PX)[None])*on; D0=on*(W-RHO)+a*(RHO-W)
    elif k=='soak': a=slab(z,(f-15/PX)[None],f[None])*patches(sh,p['L'],share,rng,0,mask)[None]*np.clip((125.-RHO)/(125.-AIR),0,1).astype(f4); D0=a*(RHO-AIR)
    elif k=='roof': n=int(round(p['L']/LP))|1; cl=gs(ndi.grey_closing(f,(n,n)),.75); gap=(cl-f)*PX; a=slab(z,(cl-6/PX)[None],cl[None])*(np.clip((gap-3.)/2,0,1)*patches(sh,p['P'],share,rng,0,mask))[None]
    elif k=='net': d,_=cracks(sh,p['L'],rng); c=1/(1+np.exp(np.clip((d-p['w']/2)/1.5,-60,60))); on=patches(sh,250.,share,rng,0,mask); a=slab(z,(lv-10/PX)[None],lv[None])*(on*(1-c))[None]; D0=slab(z,(f-10/PX)[None],f[None]+3)*(on*c)[None]*(AIR-RHO)
    elif k=='torn': g=patches(sh,p['L'],share,rng,0,mask); a=slab(z,(lv-12/PX)[None],lv[None])*(1-g)[None]; D0=slab(z,(f-12/PX)[None],f[None]+3)*g[None]*(AIR-RHO)
    elif k=='rim': e=ndi.distance_transform_edt(mask)*LP; a=slab(z,(lv-7/PX)[None],np.maximum(f,lv)[None]+.5)*(share+(1-share)*np.exp(-(e/p['w'])**2))[None]
    elif k=='sunk': S=patches(sh,p['L'],share,rng,0,mask)[None]*(FI.wet(RHO,f,lv,ok,dict(FI.STD,sink=1.))-RHO)/50; a=np.zeros_like(RHO); D0=-75*S
    elif k=='blister': h=crumbs(sh,p['L'],share,rng,mask); a=slab(z,(lv-8/PX)[None],lv[None]); D0=slab(z,(lv-(8+10*h)/PX)[None],(lv-8/PX)[None])*np.clip(h*8,0,1)[None]*(1-a)*(AIR-RHO)
    return ((a*(T-RHO)+D0)*m[None]).astype(f4),((a if S is None else S)*m[None]).astype(f4)
def machine(D,z0,y0,x0,at,fat,sh,N=176,layers=range(6,23)):
    """change of matter [2.4 um layers, 4.8 um px, 4.8 um px] with its corner at fine index z0, y0, x0 (even) -> what the coarse scan shows of it; the second half of fineink.stroke_fast"""
    lay=list(layers); out=np.zeros((len(lay),N,N),f4); D=D[:D.shape[0]//2*2]; z1,y1,x1=z0+D.shape[0],y0+2*D.shape[1],x0+2*D.shape[2]; D=(D[::2]+D[1::2])/2; q=14; D=np.pad(D,q); s=[sf.next_fast_len(k,real=True) for k in D.shape]; fr=[np.fft.fftfreq(s[0]),np.fft.fftfreq(s[1]),np.fft.rfftfreq(s[2])]; R=np.sqrt(fr[0][:,None,None]**2+fr[1][None,:,None]**2+fr[2][None,None,:]**2).astype(f4); k=R*(9.362/PX/2); c=[np.cos(np.pi*np.minimum(np.abs(v),.35)/2) for v in fr]; KK=np.where(k<.75,KE.Kc(k),0)/(c[0][:,None,None]*c[1][None,:,None]*c[2][None,None,:]); Y=sf.irfftn(sf.rfftn(D,s,workers=1)*KK.astype(f4),s,workers=1)[:D.shape[0],:D.shape[1],:D.shape[2]].astype(f4); z,y,x=G.coords(at,fat,'F2',sh,layers); iy=np.flatnonzero((y>y0-2*q+6)&(y<y1+2*q-7)); ix=np.flatnonzero((x>x0-2*q+6)&(x<x1+2*q-7)); out[np.ix_(range(len(lay)),iy,ix)]=FI.STD['gain']*G.read(G.spline(Y),np.clip((z-z0-.5)/2+q,0,Y.shape[0]-1),(y[iy]-y0-.5)/2+q,(x[ix]-x0-.5)/2+q)*((z>z0-2*q)&(z<z1+2*q))[:,None,None]; return out
def box(face,mask,nz,pad=30,zr=26):
    """the part of a patch a stroke needs: layers z0:z1, px y0:y1, x0:x1 (4.8 um)"""
    ys,xs=np.nonzero(mask&np.isfinite(face)); y0,y1,x0,x1=max(ys.min()-pad,0),min(ys.max()+pad+1,mask.shape[0]),max(xs.min()-pad,0),min(xs.max()+pad+1,mask.shape[1]); fm=face[y0:y1,x0:x1][mask[y0:y1,x0:x1]&np.isfinite(face[y0:y1,x0:x1])]; z0=max(int(np.percentile(fm,1))-zr,0)//2*2; z1=min((int(np.percentile(fm,99))+18)//2*2,nz//2*2); return z0,z1,y0,y1,x0,x1
WHERE=dict(film=(5,12),patch=(-4,7),plate=(-7,4),crumb=(-9,2),pool=(-8,3),press=(-3,8),soak=(2,11),roof=(-11,2),net=(0,9),torn=(1,10),rim=(-4,7),sunk=(-8,14),blister=(3,14))          # um under the face where the middle of the change must lie
def test():
    """made-up papyrus with known ridges: does every form put its matter where it says, in the share it says, and nothing outside the stroke?"""
    say=lambda t,c:print(('PASS ' if c else 'FAIL ')+t,flush=True); r=np.random.default_rng(0); n=170; y,x=np.indices((n,n)); face=60+2.5*np.sin(2*np.pi*y/11.)+gs(r.standard_normal((n,n)),2)*3; z=np.arange(90)[:,None,None]; RHO=np.where(z<face[None],100.,37.).astype(f4)+gs(r.standard_normal((90,n,n)).astype(f4),(2,1,1))*30; RHO=np.where(z<face[None]+1,RHO,37.).astype(f4); m=np.zeros((n,n),bool); m[40:130,40:130]=1; far=ndi.distance_transform_edt(~m)>12; GR={t:grain(RHO.shape,np.random.default_rng(9),t) for t in {q.get('tlen',12.) for q in FORMS.values()}}
    for nm,p in FORMS.items():
        sh=p['share'][len(p['share'])//2]; b,s=make(nm,sh,face,m,RHO,3,GR); C=b+110*s; u=np.average(((face[None]-z)*PX)[:,m],weights=np.abs(C[:,m])+1e-9); lo,hi=WHERE[p['k']]; cov=(np.abs(C[:,m]).max(0)>10).mean(); say(f'{nm:12s} share {sh:.2f}: covers {cov:.2f}, middle {u:+.1f} um under the face (asked {lo} to {hi}), mean change {C[:,m].sum(0).mean()*PX/9.362:+.1f} grey px, for +10 of density {10*s[:,m].sum(0).mean()*PX/9.362:+.1f}; outside {np.abs(C[:,far]).max():.2f}',lo<=u<=hi and np.isfinite(C).all() and np.abs(C[:,far]).max()<1.5 and cov>.03 and (s.min()>=0 or p['k']=='sunk'))
    a=make('patch120',.4,face,m,RHO,3,GR)[0]; b=make('patch120',.4,face,m,RHO,3,GR)[0]; c=make('patch120',.4,face,m,RHO,4,GR)[0]; say('the same lot gives the same ink, another lot another',(a==b).all() and np.abs(a-c).max()>5); q=patches((800,800),120.,.5,np.random.default_rng(1),0,np.ones((800,800),bool))>.5; runs=np.diff(np.flatnonzero(np.diff(q[::20].ravel().astype(int)))); say(f'spots named 120 um are {runs.mean()*LP:.0f} um wide in the mean at half cover',abs(runs.mean()*LP/120-1)<.25); d,_=cracks((400,400),120.,np.random.default_rng(1)); say(f'cracks 12 um wide in cells of 120 um take {(d<6).mean():.2f} of the ground (about .19 for such a mosaic)',.12<(d<6).mean()<.27)
if __name__=='__main__': test()
