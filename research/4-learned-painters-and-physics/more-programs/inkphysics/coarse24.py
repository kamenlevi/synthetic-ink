"""coarse24.py train [mini] | check | look J | test : INK WITH ALL SEVEN MARKS OF REAL INK, AND ITS TWINS WITHOUT INK, FROM THE COARSE SCAN ALONE, so that they can be laid on papyrus nobody has scanned finely. No net here.
the test page's plates change a stack by machine(a x (ink + grain - papyrus)); a = where the plates lie, by lot. Split it: machine(a x (ink - air + grain)) needs no fine scan; machine(a x (papyrus - air)) is the host's own outer skin as the coarse scan shows it. Where a plate lies whole it doesn't depend on the lots at all. So that skin is LEARNED, from bare papyrus that has both scans: a straight rule from the coarse stack round a px (planes at depths -4 to 6 under the slow face, 5 x 5 px) to
 S  the 8 um under the level (what plates replace)          T  everything from 8 um under the level outwards (what is torn out)
 B  25 um under the slow level to 30 um over it (what is made even)          and the two levels themselves (the face smoothed over 20 and over 100 um) against the slow coarse face.
made(V, J, seed, arms): V [17, N, N] a coarse stack, J [N, N] a stroke's outline -> {arm: stack}; arms 'ink', 'none' (the same plates, no matter added in all), 'torn' (the same plates torn out), 'even' (the whole stroke made even, no matter added in all). Everything outside the outline stays as it is.
train  bare patches of BARE92 that are no hosts of the test page (74) -> out/COARSE24.npz, likeness on windings left out
check  the 18 hosts of the test page: ink and twins by the rule against the same by the fine scan, same outlines and lots; the seven marks -> out/COARSE24_check.json"""
import sys,os,json,time,hashlib; mode=sys.argv[1] if len(sys.argv)>1 else 'none'; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,forms10 as X,form3 as F,choose10 as C0,patch as P,fineink as FI,surf as SF; from scipy import ndimage as ndi
H=F.H; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; PX,LP,AIR=X.PX,X.LP,X.AIR; UX=np.arange(-4,7); UY=np.arange(-3,7); NY=len(UY); R_=2; FR=f'{H}/out/COARSE24.npz'; LAY=9.362/PX; UP=np.arange(-24,40,1.)
FZ=json.load(open(f'{H}/out/S21_form.json')); SHEET=X.FORMS['sheet350']; sg=lambda q:1/(1+np.exp(-np.clip(q,-60,60)))
def planes(V,fs,us): return F.cubic(V.astype(f4),fs[None]-us[:,None,None].astype(f4))
def features(V,fs):
    """[px, numbers]: the stack at depths UX under the slow face, 5 x 5 px round every px, and a constant"""
    p=planes(V,fs,UX); q=np.pad(p,((0,0),(R_,R_),(R_,R_)),mode='edge'); n=2*R_+1; return np.concatenate([np.concatenate([q[:,a:a+p.shape[1],b:b+p.shape[2]] for a in range(n) for b in range(n)]),np.ones((1,)+p.shape[1:],f4)]).reshape(len(UX)*n*n+1,-1).T
def slabs(lv,lv1,nz):
    """the three slabs on the fine grid of a box: under the level (plates), all outwards of it (torn), the band that is made even"""
    z=np.arange(nz,dtype=f4)[:,None,None]; top=FZ['top']/PX; return X.slab(z,(lv+top-8/PX)[None],(lv+top)[None]),X.slab(z,(lv+top-8/PX)[None],(lv+30/PX)[None]),(sg((z-(lv1-25/PX)[None])/1.5)*sg(((lv1+30/PX)[None]-z)/1.5)).astype(f4)
class Grid:
    """a coarse square of N px with its own fine grid (2.4 um layers, 4.8 um px): the same road as a patch with both scans, shift nought"""
    def __init__(s,N): s.N=N; s.at=np.array([0,0,N,24]); s.fat=np.array([int(np.floor(P.c2f(-.5,'F2')))-2]*2); s.sh=np.zeros(3); s.n=int(np.ceil(P.c2f(N-.5,'F2')))+3-s.fat[0]
def coarse_of(o,b): return [P.f2c(2*np.arange(lo,hi)+.5+o.fat[a],'F2')-o.sh[a+1]-o.at[a] for a,(lo,hi) in enumerate(((b[2],b[3]),(b[4],b[5])))]
to_fine=lambda o,l:(np.asarray(l)+6-13.5+o.sh[0])*LAY+54.          # layer of the 17 -> fine layer
def rail(o,D,b): return X.machine(D.astype(f4),b[0],2*b[2],2*b[4],o.at,o.fat,o.sh,N=int(o.at[2]))
def pair(j,LB):
    """a patch with both scans -> features, targets [32, 160, 160], px that count, its mean matter by depth"""
    h=C0.Host(LB,j,np.ones((160,160),bool)); fs,good,_,_,_=h.f0; b=h.b; ok=np.isfinite(h.face); f=np.where(ok,h.face,0).astype(f4); lv=FI.smooth_nan(f,ok,20/LP).astype(f4); l1=FI.smooth_nan(f,ok,100/LP).astype(f4); kn=(gs(ok*1.,1.5)>.5)[None]; A=slabs(lv,l1,h.RHO.shape[0]); S=[rail(h,a*(h.RHO-AIR)*kn,b)[:,8:168,8:168] for a in A]; W=rail(h,A[0]*kn,b)[:,8:168,8:168]; y,x=coarse_of(h,b); iy,ix=(np.clip(np.searchsorted(c,np.arange(8,168)),1,len(c)-1) for c in (y,x)); lev=[(gs(np.where(ok,q,0),1.)/np.maximum(gs(ok*1.,1.),1e-3)+b[0]-54.)/LAY+13.5-6-h.sh[0] for q in (lv,l1)]; Y=np.concatenate([planes(s,fs,UY) for s in S]+[(q[np.ix_(iy,ix)]-fs)[None] for q in lev]); full=np.abs(planes(W,fs,UY)).max(0); ok_=good&(full>.6*np.median(full[good]))&(np.abs(Y[-2:]).max(0)<2); ok_[:6]=ok_[-6:]=0; ok_[:,:6]=ok_[:,-6:]=0; return h,features(h.C[:,8:168,8:168],fs),Y.astype(f4),ok_,SF.profile(h.RHO,h.face,ok,UP,-1)
def solve(XX,XY,lam=3e-3): d=np.diag(XX).copy(); d[-1]=0; return np.linalg.solve(XX+lam*np.diag(d),XY)
def train(mini=False):
    LB=json.load(open(f'{H}/out/BARE92.json')); q=json.load(open(f'{H}/out/F20_hosts.json')); old=set(q['choose']+q['test']); t=time.time(); G={}; PF=[]; left=[]
    for j in range(len(LB)):
        f=f'{H}/big/HOST/{j}.npz'
        if j in old or not os.path.exists(C0.pf(LB[j])) or not os.path.exists(f) or 'bad' in np.load(f).files: continue
        if mini and sum(len(g[3]) for g in G.values())>=3: break
        try: h,x,y,ok,pf_=pair(j,LB)
        except Exception as e: left.append(j); say(f'host {j} left out: {type(e).__name__} {str(e)[:80]}'); continue
        if ok.mean()<.4: left.append(j); say(f'host {j} left out: face known on {ok.mean():.2f}'); continue
        i=np.flatnonzero(ok.ravel())[::3]; x=x[i].astype(np.float64); y=y.reshape(len(y),-1).T[i].astype(np.float64); w=F.WD.get(LB[j][0]); g=G.setdefault(w,[0,0,0,[]]); g[0]=g[0]+x.T@x; g[1]=g[1]+x.T@y; g[2]+=len(i); g[3].append((x[::7].astype(f4),y[::7].astype(f4))); PF.append(pf_); say(f'host {j} winding {w}: {len(i)} px  {time.time()-t:.0f}s, {time.process_time():.0f}s of processor')
    ws=sorted(G,key=str); XX,XY,n=(sum(G[w][k] for w in ws) for k in range(3)); best=None
    for lam in (1e-3,3e-3,1e-2,3e-2,1e-1,3e-1):          # how strongly the rule is held back: chosen on windings left out, by the skin under the level at depths -2 to 3
        E=[];T_=[];Z=[]
        for k in range(min(6,len(ws))):          # windings left out in six lots
            o=ws[k::6]; B=solve(XX-sum(G[w][0] for w in o),XY-sum(G[w][1] for w in o),lam)
            for w in o:
                for x,y in G[w][3]: z_=x@B; E.append(y-z_); T_.append(y-y.mean(0)); Z.append(z_-z_.mean(0))
        e_,q_,z_=np.concatenate(E),np.concatenate(T_),np.concatenate(Z); v_=1-(e_**2).mean(0)/(q_**2).mean(0); s_=float(v_[1:7].mean()); say(f'  held back {lam:g}: explains {s_:.3f} of the skin on windings left out; true = {float((q_[:,1:7]*z_[:,1:7]).sum()/(z_[:,1:7]**2).sum()):.2f} x the rule')
        if best is None or s_>best[0]: best=(s_,lam,e_,q_)
    lam,e,t_=best[1:]; r2=1-(e**2).mean(0)/(t_**2).mean(0); lk=lambda v:' '.join(f'{u}:{np.sqrt(max(a,0)):.2f}' for u,a in zip(UY,v)); f=FR if not mini else FR.replace('24.npz','24_mini.npz'); np.savez(f,B=solve(XX,XY,lam).astype(f4),lam=lam,r2=r2,resid=np.cov(e.T),UX=UX,UY=UY,prof=np.mean(PF,0),patches=sum(len(G[w][3]) for w in ws)); say(f'{n} px of {len(PF)} patches, {len(ws)} windings, left out {left}. LIKENESS ON WINDINGS LEFT OUT, by depth: under the level {lk(r2[:NY])} | torn {lk(r2[NY:2*NY])} | made even {lk(r2[2*NY:3*NY])} | levels {np.sqrt(max(r2[-2],0)):.2f} {np.sqrt(max(r2[-1],0)):.2f}, error {e[:,-2].std()*9.362:.1f} and {e[:,-1].std()*9.362:.1f} um  {time.time()-t:.0f}s  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}')
_M={}
def rule():
    f=FR if os.path.exists(FR) else FR.replace('24.npz','24_mini.npz')
    if f not in _M: z=np.load(f); _M[f]=(z['B'],z['prof'])
    return _M[f]
class Lay:
    """a coarse stack V [17, N, N] made ready: slow face, what the rule says about its skin and levels, the fine grid. o: another grid (a patch with both scans), else the square's own"""
    def __init__(s,V,o=None,off=0):
        s.V=V; s.N=V.shape[1]; s.off=off; s.o=Grid(s.N+2*off) if o is None else o; s.fs,s.good,_,_,_=F.flat(V); B,s.prof=rule(); Y=(features(V,s.fs)@B).T.reshape(-1,s.N,s.N).astype(f4); l=np.arange(17,dtype=f4)[:,None,None]; u=s.fs[None]-l; w=np.clip(u-UY[0]+1,0,1)*np.clip(UY[-1]+1-u,0,1); s.S=[(F.cubic(Y[k*NY:(k+1)*NY],np.clip(u-UY[0],0,NY-1).astype(f4))*w).astype(f4) for k in range(3)]; s.lev=[np.clip(gs(Y[-2],.7),-1.5,1.5)+s.fs,np.clip(gs(Y[-1],3.),-1.5,1.5)+s.fs]
    def outline(s,J):
        """the box of the fine grid the outline J [N, N] needs"""
        o=s.o; k=s.off; n=s.o.n if hasattr(s.o,'n') else None; J=np.pad(J,k); y,x=(P.f2c(2*np.arange(n//2)+.5+o.fat[a],'F2')-o.sh[a+1]-o.at[a] for a in (0,1)) if n else s.o.yx; yy,xx=(np.clip(np.round(c).astype(int),0,J.shape[0]-1) for c in (y,x)); mf=J[np.ix_(yy,xx)]; near=lambda A:ndi.map_coordinates(np.pad(A,k,mode='edge').astype(f4),np.meshgrid(y,x,indexing='ij'),order=1,mode='nearest'); L=[to_fine(o,near(q)).astype(f4) for q in s.lev]; b=X.box(L[0],mf,112); c=np.s_[b[2]:b[3],b[4]:b[5]]; s.b=b; s.m=mf[c]; s.J=J; s.lv,s.l1=(q[c]-b[0] for q in L); s.A=slabs(s.lv,s.l1,b[1]-b[0]); s.edge=gs(s.m.astype(f4),12/LP); s.full=rail(o,s.A[0],b); return s
    def cover(s,on):
        """how far a pattern on the fine grid covers every coarse px, as the scan shows it"""
        d=rail(s.o,s.A[0]*on[None],s.b); i=np.s_[2:14]; return d,np.clip((d[i]*s.full[i]).sum(0)/np.maximum((s.full[i]**2).sum(0),1e-3),0,1.1)
    def changes(s,seed,arms=('ink','none','torn','even'),j=0,GR=None):
        """the coarse change of every arm; the same lots as sheet21.plates"""
        rng=np.random.default_rng([seed,sum((i+1)*ord(c) for i,c in enumerate('sheet350'))]); sh=s.m.shape; T=X.grain((s.b[1]-s.b[0],)+sh,np.random.default_rng([j,12,seed]),12.) if GR is None else GR; k=s.off; cut=np.s_[:,k:k+s.N,k:k+s.N]; O={}
        if set(arms)&{'ink','none','torn'}:
            d,_=X.cracks(sh,SHEET['L'],rng); on=X.patches(sh,SHEET['P'],FZ['share'],rng,0,s.m)/(1+np.exp(-np.clip((d-SHEET['w']/2)/1.5,-60,60)))*s.edge; slope,cov=s.cover(on); g=rail(s.o,s.A[0]*on[None]*10*T,s.b)[cut]; slope,cov=slope[cut],cov[k:k+s.N,k:k+s.N]; base=g-AIR*slope-cov[None]*s.S[0]; O['ink']=base+FZ['rho']*slope; O['none']=base-base.sum()/slope.sum()*slope; O['torn']=-cov[None]*s.S[1]; s.slope,s.base,s.cov=slope,base,cov
        if 'even' in arms:
            z=np.arange(s.b[1]-s.b[0],dtype=f4)[:,None,None]; _,cov=s.cover(s.edge); cov=cov[k:k+s.N,k:k+s.N]; q=lambda up:rail(s.o,s.A[2]*s.edge[None]*(np.interp(((s.l1+up)[None]-z).ravel(),UP,s.prof).reshape(s.A[2].shape).astype(f4)-AIR),s.b)[cut]; e0,e1=q(0.),q(2.); w=cov[None]*s.S[2]; t=np.clip((w.sum()-e0.sum())/(e1.sum()-e0.sum())*2,-8,8); O['even']=q(float(t))-w
        return {a:O[a] for a in arms}
def add(V,d): return np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8)
def made(V,J,seed,arms=('ink','none','torn','even'),j=0): q=Lay(V).outline(J); return {a:add(V,np.where(ndi.binary_dilation(J,iterations=8)[None],d,0)) for a,d in q.changes(seed,arms,j).items()}
def like(a,b,m): a,b=a[1:12][:,m].ravel(),b[1:12][:,m].ravel(); return float(np.corrcoef(a,b)[0,1]),float((a*b).sum()/(b*b).sum())
def onhost(h,J):
    """the rule's version on a patch with both scans: its own alignment, so that the lots are the very same"""
    q=Lay(h.C[:,8:168,8:168],o=h,off=8); ny,nx=h.R.shape[1:]; h.yx=[P.f2c(2*np.arange(n)+.5+h.fat[a],'F2')-h.sh[a+1]-h.at[a] for a,n in ((0,ny),(1,nx))]; return q.outline(J)
def look(j,sd=7):
    import sheet21 as Q; LB=json.load(open(f'{H}/out/BARE92.json')); Ms,_,big=C0.outlines(); h=C0.Host(LB,j,Ms[big[j%len(big)]]); q=onhost(h,h.J); say(f'boxes {h.b} and {q.b}'); q.b=h.b; q.m=h.m; b=h.b; near=lambda A:ndi.map_coordinates(np.pad(A,8,mode='edge').astype(f4),np.meshgrid(h.yx[0][b[2]:b[3]],h.yx[1][b[4]:b[5]],indexing='ij'),order=1,mode='nearest'); q.lv,q.l1=(to_fine(h,near(l)).astype(f4)-b[0] for l in q.lev); q.A=slabs(q.lv,q.l1,b[1]-b[0]); q.edge=gs(q.m.astype(f4),12/LP); q.full=rail(h,q.A[0],b)
    d=Q.plates(h,FZ['share'],FZ['top'],sd); dt=Q.plates(h,FZ['share'],FZ['top'],sd,True); true=dict(ink=d[0]+FZ['rho']*d[1],none=d[0]-d[0].sum()/d[1].sum()*d[1],torn=dt[0]+AIR*dt[1]); own=q.changes(sd,('ink','none','torn'),GR=h.GR[12.]); m=ndi.binary_dilation(h.J,iterations=3); R={a:like(true[a][:,8:168,8:168],own[a],m) for a in true}; say(f'host {j}: likeness to the fine scan\'s version, and true = so many times the rule\'s: '+', '.join(f'{a} {r[0]:.2f}, x{r[1]:.2f}' for a,r in R.items())+f'; grey added a px under ink {true["ink"][:,8:168,8:168][:,h.J].sum(0).mean():+.1f} true, {own["ink"][:,h.J].sum(0).mean():+.1f} by the rule  {time.process_time():.0f}s of processor'); return h,q,true,own
def marks_of(h,V,S):
    import sheet21 as Q; s,k=Q.both(h,V); S.append((s/s[0],k))
def check():
    """18 hosts x 2 outlines: the rule's ink and twins against the fine scan's with the very same lots; then the stand-alone generator (its own grid, its own lots) by its marks"""
    import sheet21 as Q; LB=json.load(open(f'{H}/out/BARE92.json')); q=json.load(open(f'{H}/out/F20_hosts.json')); Ms,_,big=C0.outlines(); r=np.random.default_rng(61); R=Q.real(); t=time.time(); L_={a:[] for a in ('ink','none','torn')}; SS={k:[] for k in ('fine ink','rule ink','stand-alone ink','fine none','rule none','stand-alone none','fine torn','rule torn','stand-alone torn','stand-alone even')}; S0=[];K0=[]
    for j in q['choose']+q['test']:
        old=None
        for g,o in enumerate(r.permutation(big)[:2]):
            h=old=C0.Host(LB,j,Ms[int(o)],old); sd=9000+10*j+g
            if h.i.sum()<400: continue
            z=onhost(h,h.J); z.b=h.b; z.m=h.m; b=h.b; near=lambda A:ndi.map_coordinates(np.pad(A,8,mode='edge').astype(f4),np.meshgrid(h.yx[0][b[2]:b[3]],h.yx[1][b[4]:b[5]],indexing='ij'),order=1,mode='nearest'); z.lv,z.l1=(to_fine(h,near(l)).astype(f4)-b[0] for l in z.lev); z.A=slabs(z.lv,z.l1,b[1]-b[0]); z.edge=gs(z.m.astype(f4),12/LP); z.full=rail(h,z.A[0],b)
            d=Q.plates(h,FZ['share'],FZ['top'],sd); dt=Q.plates(h,FZ['share'],FZ['top'],sd,True); true=dict(ink=d[0]+FZ['rho']*d[1],none=d[0]-d[0].sum()/d[1].sum()*d[1],torn=dt[0]+AIR*dt[1]); own=z.changes(sd,('ink','none','torn'),GR=h.GR[12.]); al=made(h.C[:,8:168,8:168],h.J,sd+1); m=ndi.binary_dilation(h.J,iterations=3); E=Q.under(h); S0.append(h.S0/h.S0[0]); K0.append((E&h.f0[1]).sum()/E.sum()); full=lambda c:np.pad(c,((0,0),(8,8),(8,8)))
            for a in L_: L_[a].append(like(true[a][:,8:168,8:168],own[a],m)); marks_of(h,add(h.C,true[a]),SS[f'fine {a}']); marks_of(h,add(h.C,full(own[a])),SS[f'rule {a}'])
            for a in al: V=h.C.copy(); V[:,8:168,8:168]=al[a]; marks_of(h,V,SS[f'stand-alone {a}'])
        say(f'host {j}  {time.time()-t:.0f}s, {time.process_time():.0f}s of processor')
    S0,K0=np.array(S0),np.array(K0); G={}; say(f'{len(S0)} places. LIKENESS of the rule\'s change to the fine scan\'s, same lots: '+', '.join(f'{a} {np.mean([x[0] for x in v]):.2f} (least {min(x[0] for x in v):.2f}), true = {np.mean([x[1] for x in v]):.2f} x the rule\'s' for a,v in L_.items())); say('MARKS; real ink in its own place: '+' '.join(f'{k} {R[k][0]:+.2f}' for k in Q.KEYS))
    for n,v in SS.items(): m=dict(C0.marks(sum(x[0] for x in v),S0.sum(0)),kept=float(np.mean([x[1] for x in v])/K0.mean())); G[n]=m; say(f'  {n:18s} '+' '.join(f'{k} {m[k]:+.2f}' for k in Q.KEYS)+('   KEEPS THE MARKS' if Q.gate(m,R) else '   misses '+', '.join(k for k,x in Q.off(m,R).items() if abs(x)>1)))
    json.dump(dict(like={a:np.mean(v,0).tolist() for a,v in L_.items()},marks=G,rule=hashlib.md5(open(FR,'rb').read()).hexdigest()),open(f'{H}/out/COARSE24_check.json','w'))
def cut():
    """the test page's 40 places on 20 fresh windows once more, from the coarse scan alone: the same outlines, new lots; crops for the net (untouched, ink, none, torn, even)"""
    for f in ('big/C24_PACK.npz','big/C24_ANE.npz','out/C24_WORD.json'): os.path.exists(f'{H}/{f}') and sys.exit(f'{f} stands already')
    assert os.path.exists(f'{H}/out/COARSE24_check.json'),'check first'; W={(w[5],int(w[6])):w for w in json.load(open(f'{H}/out/OPEN_WINDOWS.json'))}; LL=json.load(open(f'{H}/out/S21_FINAL.json')); k=np.load(f'{H}/big/S21_AT.npz')['k']; v0=np.load(f'{H}/big/S21_PACK.npz')['v']; Ms,_,_=C0.outlines(); V=[];K=[]; t=time.time()
    for x in np.flatnonzero(k[:,3]==-1):
        n,e,o=(int(c) for c in k[x,:3]); l=LL[e]; w=W[l[5],int(l[6])]; y,c=int(l[1])+int(l[3])-int(w[3]),int(l[2])+int(l[4])-int(w[4]); S=np.asarray(np.load(f'{P.A}/y139{l[5]}/v.npy',mmap_mode='r')[int(l[6])]); S=np.pad(S,((0,0),(16,16),(16,16)),mode='edge')[:,y:y+160,c:c+160]; assert (S[:16,16:144,16:144]==v0[x]).all(),('not the place the test page read',n); Y=made(S,Ms[o],7000+n)
        V.append(S[:16,16:144,16:144]); K.append((n,e,o,-1)); [ (V.append(Y[a][:16,16:144,16:144]),K.append((n,e,o,i))) for i,a in enumerate(('ink','none','torn','even')) ]; say(f'place {n} window {l[5]}_{l[6]}  {time.time()-t:.0f}s')
    f=f'{H}/big/C24_PACK.npz'; np.savez(f'{H}/big/C24_AT.npz',k=np.array(K)); np.savez(f,v=np.array(V,np.uint8),scroll=np.array('PHerc 0139')); say(f'{len(V)} crops  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
if __name__=='__main__':
    if mode=='check': check()
    if mode=='cut': cut()
    if mode=='train': train('mini' in sys.argv)
    if mode=='look': look(int(sys.argv[2]))
