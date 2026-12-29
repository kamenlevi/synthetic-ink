"""form3.py numbers | cut | net | word | test : CAN INK BE MADE OUT OF NUMBERS AT ALL? (the test page, second version; PHerc 0139, open windows only.) Rebuilt from form2.py after three fresh readers (25 Dec, 02:00).
lab mark: the winner's net reads the pattern of ink's fine greys (waves under 24 px); ink's averages (links between depths, coupling, mean grey) bring .07 to .10 of its answer. Not in that list: DIRECTION and LENGTH of the lines. Here ink gets its two-point numbers at once: how alike every depth is with every depth at every sideways shift (whole to 32 px, faded out at 64 px).
COORDINATES: depth u under the written face smoothed over 6 px (u = -3 outside to 10 inside), so the fine relief is part of the pattern and nothing is torn. FINE = the plane at depth u less its own Gaussian of 4.5 px, waves under 48 px.
numbers  the covariances under real strokes and on bare papyrus, both seen through the SAME outlines (moved) and freed of the outline's own overlap, every window weighing the same in both; windings the FINAL net was taught -> big/FORM3_S.npz
cut      19 places on windings it was never taught (23, 34, 47, 51, 53), every window used once. D a real stroke in its own crop; T a bare place; laid on T inside D's outline: RF the real stroke's own fine part; BF that of bare papyrus beside it, the same outline moved within the same window; RS, BS the same two with random phases: own numbers, no picture; TS, TW the bare place's own pattern with random phases, its numbers taken through the outline and from the whole square (what the outline costs); SI, SB patterns by lot with ink's and with bare papyrus' numbers, from the same lots; SX as SI with TWICE ink's difference from bare papyrus. SI, SB, SX are scaled place by place by one common number to the real stroke's strength -> big/FORM3_IN.npz
net      the winner's FINAL net on the processor, one crop a call -> big/FORM3_OUT.npz
word     shares of the road from the nought to the real pattern"""
import sys,os,json,time,zlib; sys.dont_write_bytecode=True; os.environ.setdefault('OMP_NUM_THREADS','1'); sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']; import numpy as np,face2,patch as P; from scipy import ndimage as ndi,fft as sf
H=P.H; f4=np.float32; c8=np.complex64; U=np.arange(-3,11); K=len(U); NEVER={23,34,47,51,53}; N=160; PAD=576; WD=json.load(open(f'{H}/out/WIND.json')); say=lambda s:print(s,flush=True); NP=19; KMIN=1/48; FS=f'{H}/big/FORM3_S.npz'; FI_=f'{H}/big/FORM3_IN.npz'; FO=f'{H}/big/FORM3_OUT.npz'; ARMS=('D','T','RF','BF','RS','BS','SI','SB','SX','TS','TW')
gs=ndi.gaussian_filter; SM=2.; er=lambda m,k=2:ndi.binary_erosion(m,iterations=k)
def cubic(V,z):
    """V [L, h, w] read at layers z [k, h, w], Catmull-Rom along depth"""
    L=len(V); k=np.floor(z).astype(np.int16); t=(z-k).astype(f4); g=lambda j:np.take_along_axis(V,np.clip(k+j,0,L-1).astype(np.intp),0); return g(-1)*(-.5*t+t*t-.5*t**3)+g(0)*(1-2.5*t*t+1.5*t**3)+g(1)*(.5*t+2*t*t-1.5*t**3)+g(2)*(-.5*t*t+.5*t**3)
def flat(V):
    """-> slow face, where it's known, fine part and slow part at depths U, px whose found face jumps by 1.5 layers or more (left out)"""
    V=V.astype(f4); f,_=face2.half(V); hole=V.min(0)==0; ok=np.isfinite(f)&~hole; h,w=f.shape; q=np.where(ok,f,np.median(f[ok]) if ok.any() else 10.); med=np.repeat(np.repeat(ndi.median_filter(q[::3,::3],5),3,0),3,1)[:h,:w]; odd=ok&(np.abs(q-med)>=1.5); ok&=~odd; fs=face2.smooth(np.where(ok,f,np.nan),6.); good=np.isfinite(fs)&~ndi.binary_dilation(hole,iterations=4)&(gs(ok*1.,4.)>.6); fs=np.where(np.isfinite(fs),fs,np.median(q)).astype(f4); G=cubic(V,fs[None]-U[:,None,None].astype(f4)); w_=gs(good.astype(f4),4.5)+1e-3; s=np.stack([gs(np.where(good,g,0),4.5)/w_ for g in G]); return fs,good,np.where(good,G-s,0).astype(f4),s.astype(f4),odd
def step(p,I,m):
    """the mean step at an outline's rim taken out: ink is brighter in the mean, and the fine part of such a step is a known shape, I less its own Gaussian; one number a depth, fitted inside m"""
    e=I-gs(I.astype(f4),4.5); n=max(float((e*e)[m].sum()),1e-6); return np.stack([g-float((g*e)[m].sum())/n*e for g in p]).astype(f4)
def add(A,B,p,M,g=1.):
    F=sf.rfft2((p*M).astype(f4),s=(PAD,PAD),workers=1); 
    for a in range(K): A[a]+=(g*F[a])*F.conj()
    B+=g*np.abs(sf.rfft2(M.astype(f4),s=(PAD,PAD),workers=1))**2
def numb(A,B):
    """-> covariance C [K, K, N, N] over sideways shifts (0 first), freed of the outlines' overlap, faded out from 32 to 64 px"""
    c=sf.irfft2(B,s=(PAD,PAD)); d=sf.fftfreq(PAD,1/PAD); r=np.hypot(d[:,None],d[None]); h=np.cos(.5*np.pi*np.clip((r-32)/32,0,1))**2*(c>1e-3*c[0,0])/np.maximum(c,1e-3*c[0,0]); ix=np.r_[0:N//2,PAD-N//2:PAD]; return np.stack([np.stack([(sf.irfft2(A[a,b],s=(PAD,PAD))*h)[np.ix_(ix,ix)] for b in range(K)]) for a in range(K)]).astype(f4)
RR=np.hypot(sf.fftfreq(N)[:,None],sf.rfftfreq(N)[None]); TH=np.mod(np.arctan2(sf.fftfreq(N)[:,None],sf.rfftfreq(N)[None]),np.pi)
def spec(C): return np.moveaxis(sf.rfft2(C),(0,1),(2,3)).astype(c8)
DD=np.hypot(sf.fftfreq(N,1/N)[:,None],sf.fftfreq(N,1/N)[None])
def root(C,rounds=20,tau=.01):
    """matrix square roots of the spectrum that belongs to a covariance C [K, K, N, N]. A measured covariance has noise, so its spectrum has negative parts. In rounds: the negative parts are cut off; then inside 32 px every likeness is brought back to within tau of the measured one (.003 up to 3 px); beyond 32 px it may be what it must. -> roots, worst miss of a likeness between any two depths inside 32 px, the lots' covariance, the measured one"""
    C=sf.irfft2(np.where(RR>=KMIN,sf.rfft2(C),0),s=(N,N)).astype(f4); v0=np.sqrt(np.einsum('kk->k',C[:,:,0,0])); V=(v0[:,None]*v0[None])[...,None,None]; keep,near=DD<=32,DD<=3; X=C; b=np.where(near,.003,tau)*V
    for j in range(rounds):
        S=np.moveaxis(sf.rfft2(X),(0,1),(2,3)); S=.5*(S+np.swapaxes(S,-1,-2).conj()); w,v=np.linalg.eigh(S); w=np.where((RR>=KMIN)[...,None],np.maximum(w,0),0); Y=sf.irfft2(np.moveaxis((v*w[...,None,:])@np.swapaxes(v,-1,-2).conj(),(2,3),(0,1)),s=(N,N)); X=np.where(keep,np.clip(Y,C-b,C+b),Y).astype(f4)
        if (np.abs(Y-C)/V)[:,:,keep].max()<=1.05*tau: break
    return ((v*np.sqrt(w)[...,None,:])@np.swapaxes(v,-1,-2).conj()).astype(c8),float((np.abs(Y-C)/V)[:,:,keep].max()),Y,C
def lot(R,Z): return sf.irfft2(np.einsum('yxkl,lyx->kyx',R,sf.rfft2(Z)),s=(N,N)).astype(f4)
def scramble(p,M,r):
    """the pattern inside M with random phases, one turn a wave for all depths (links between depths stay), so that the phases of the sum over depth -1 to 3 are the lot's own: the same noise in every arm of a place; filling the plane at the same strength"""
    F=sf.rfft2(p*M); F=F*np.exp(1j*(np.angle(sf.rfft2(r.standard_normal((N,N))))-np.angle(F[2:7].sum(0)))); F[:,RR<KMIN]=0; return (sf.irfft2(F,s=(N,N))*np.sqrt(N*N/(M*M).sum())).astype(f4)
def lay(V,fs,s,pat,m):
    """the stack V with its fine part inside m replaced by pat [K, h, w]"""
    l=np.arange(len(V),dtype=f4)[:,None,None]; u=fs[None]-l; w=np.clip(u-U[0]+.5,0,1)*np.clip(U[-1]+.5-u,0,1)*m[None]; q=np.clip(u-U[0],0,K-1); new=cubic(s,q)+cubic(pat,q); return np.clip(np.rint(V*(1-w)+w*new),1,255).astype(np.uint8)
def windows(): W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); return W,{p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}
def numbers():
    W,v=windows(); T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); r=np.random.default_rng(1); by={}
    for i in r.permutation(len(W)):
        w=WD.get(W[i][0])
        if w in T and w not in NEVER: by.setdefault(w,[]).append(int(i))
    A={(k,h):np.zeros((K,K,PAD,PAD//2+1),c8) for k in ('ink','bare') for h in (0,1)}; B={k:np.zeros((PAD,PAD//2+1)) for k in A}; t=time.time(); used=0; wu=[]; px=dict(ink=0,bare=0)
    for w in sorted(by):
        for i in by[w][:6]:
            q=W[i]; L=np.asarray(P.label(q[5],q[6])); I=L==1; best=max(((I[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512))); y,x=best[1:]
            if best[0]<.05: continue
            V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]); l=L[y:y+512,x:x+512]; _,good,p,_,odd=flat(V); far=ndi.distance_transform_edt(~I)[y:y+512,x:x+512]>=8; J=l==1; E=er(J); mi=E&good; Mi=gs(mi.astype(f4),SM)*good; mb=[]
            for s in ((128,0),(0,128),(256,128),(128,256)): m=np.roll(E,s,(0,1))&(l==0)&far&good; mb.append((np.roll(J,s,(0,1)),m,gs(m.astype(f4),SM)*good)) if m.sum()>2000 else None
            if mi.sum()<4000 or not mb: continue
            if w not in wu: wu.append(w)
            h=len(wu)%2; used+=1; g=float((Mi*Mi).sum()/sum((m[2]**2).sum() for m in mb)); add(A['ink',h],B['ink',h],step(p,J,mi),Mi); [add(A['bare',h],B['bare',h],step(p,j,m),M,g) for j,m,M in mb]; px['ink']+=int(mi.sum()); px['bare']+=int(sum(m[1].sum() for m in mb))
    C={k:numb(A[k,0]+A[k,1],B[k,0]+B[k,1]) for k in ('ink','bare')}; np.savez(FS,**C,used=used,windings=sorted(wu)); say(f'{used} pieces of 512 px, windings {sorted(wu)}; px under ink {px["ink"]}, on bare papyrus through the same outlines {px["bare"]}  {time.time()-t:.0f}s'); tell(C)
    for h in (0,1): D={k:numb(A[k,h],B[k,h]) for k in ('ink','bare')}; i,b_=stripes(D['ink']),stripes(D['bare']); say(f'half {h+1} of the windings, waves 5 to 15 px, depth -1 to 3: bare '+' '.join(f'{x:+.2f}' for x in b_[2:7])+'  ink '+' '.join(f'{x:+.2f}' for x in i[2:7]))
def stripes(C,lo=5,hi=15): S=np.einsum('yxkk->yxk',spec(C)).real*np.where((sf.rfftfreq(N)>0)&(sf.rfftfreq(N)<.5),2.,1.)[None,:,None]; q=(RR>=1/hi)&(RR<1/lo); a=np.abs(TH-np.pi/2)<np.pi/4; return (S[q&a].sum(0)-S[q&~a].sum(0))/S[q].sum(0)
def tell(C):
    S={k:np.einsum('yxkk->yxk',spec(C[k])).real for k in C}; two=np.where((sf.rfftfreq(N)>0)&(sf.rfftfreq(N)<.5),2.,1.)[None,:,None]; a=np.abs(TH-np.pi/2)<np.pi/4; say('STRIPES = (waves across the horizontal fibres less waves along them) / sum, and strength of ink over bare (log), by depth under the face (px); outline taken out')
    for lo,hi in ((15,48),(5,15),(2.2,5)):
        q=(RR>=1/hi)&(RR<1/lo); st={k:((S[k]*two)[q&a].sum(0)-(S[k]*two)[q&~a].sum(0))/(S[k]*two)[q].sum(0) for k in S}; say(f' waves {lo} to {hi} px   depth '+' '.join(f'{u:5d}' for u in U)); [say(f'   {n:18s}      '+' '.join(f'{x:+5.2f}' for x in y)) for n,y in (('bare',st['bare']),('ink',st['ink']),('ink - bare',st['ink']-st['bare']),('strength',.5*np.log((S['ink']*two)[q].sum(0)/(S['bare']*two)[q].sum(0))))]
def alike(X):
    """likeness of depth 0 and of depth 2 with itself 8, 16, 24 px along and across the fibres, of fields [n, K, N, N] or of a covariance [K, K, N, N] cut to waves under 48 px"""
    c=lambda F:(sf.irfft2(np.where(RR>=KMIN,F,0),s=(N,N))); o=[]
    for k in (3,5): z=c(np.mean([np.abs(sf.rfft2(x[k]))**2 for x in X],0)) if X.shape[1]==K and X.shape[0]!=K else c(sf.rfft2(X[k,k])); o+=[z[0,8]/z[0,0],z[0,16]/z[0,0],z[0,24]/z[0,0],z[8,0]/z[0,0],z[16,0]/z[0,0],z[24,0]/z[0,0]]
    return np.array(o)
def cut():
    W,v=windows(); Q=np.load(FS); CI,CB=Q['ink'],Q['bare']; (RI,a1,YI,MI),(RB,a2,YB,MB),(RX,a3,YX,MX)=root(CI),root(CB),root(2*CI-CB); line=lambda C:np.mean([C[u,u,0,d]/C[u,u,0,0]-C[u,u,d,0]/C[u,u,0,0] for u in range(2,7) for d in (8,16,24)]); want=line(MI)-line(MB); hI,hX=(line(YI)-line(YB))/want,(line(YX)-line(YB))/(line(MX)-line(MB)); say(f'worst miss of a likeness between any two depths inside 32 px: ink {a1:.3f}, bare {a2:.3f}, twice {a3:.3f}; likeness along less across, depth -1 to 3, 8 to 24 px: bare {line(MB):+.3f}, ink {line(MI):+.3f}, twice {line(MX):+.3f}; the lots carry {hI:.2f} and {hX:.2f} of that difference'); fit=0. if max(a1,a2,a3)<=.04 and .8<=hI<=1.25 and .8<=hX<=1.25 else 9.
    r=np.random.default_rng(2512); pool=[i for i,w in enumerate(W) if WD.get(w[0]) in NEVER]; say(f'{len(pool)} open windows, by winding { {w:sum(WD[W[i][0]]==w for i in pool) for w in sorted(NEVER)} }'); out=[];mk=[];at=[];lots=dict(SI=[],SB=[],SX=[]); nD={w:0 for w in NEVER}; seen=set(); t=time.time()
    def look(i,y,x):
        q=W[i]; V=np.asarray(v[q[5]][q[6]][:,y:y+N,x:x+N])
        if (V.min(0)==0).any(): return None
        z=flat(V); return (V,z) if z[1][32:128,32:128].mean()>=.97 and 7<=np.median(z[0][32:128,32:128])<=12.5 else None
    def bare(i,tries=25):
        """a square of window i without any drawn ink, by lot"""
        L=np.asarray(P.label(W[i][5],W[i][6]))!=0; c=np.pad(np.cumsum(np.cumsum(L.astype(np.int32),0),1),((1,0),(1,0))); y,x=np.nonzero((c[N:,N:]-c[:-N,N:]-c[N:,:-N]+c[:-N,:-N])==0)
        for j in r.permutation(len(y))[:tries]:
            z=look(i,int(y[j]),int(x[j]))
            if z: return (WD[W[i][0]],i,int(y[j]),int(x[j]))+z
        return None
    def moved(i,J,tries=25):
        """the outline J moved within window i to where it lies on bare papyrus only, 8 px and more off any ink: the stroke's own nought"""
        L=np.asarray(P.label(W[i][5],W[i][6])); bad=((ndi.distance_transform_edt(L!=1)<8)|(L!=0)).astype(f4); Jd=np.zeros((1024,1024),f4); Jd[:N,:N]=ndi.binary_dilation(J,iterations=3); c=sf.irfft2(sf.rfft2(bad)*np.conj(sf.rfft2(Jd)),s=(1024,1024))[:1024-N,:1024-N]; y,x=np.nonzero(c<.5)
        for j in r.permutation(len(y))[:tries]:
            z=look(i,int(y[j]),int(x[j]))
            if z: return (WD[W[i][0]],i,int(y[j]),int(x[j]))+z
        return None
    def stroke(cap):
        for i in (int(k) for k in r.permutation(pool)):
            w=WD[W[i][0]]
            if i in seen or nD[w]>=cap: continue
            L=np.asarray(P.label(W[i][5],W[i][6]))
            for _ in range(60):
                y,x=(int(a) for a in r.integers(0,1024-N,2)); l=L[y:y+N,x:x+N]; c=l[32:128,32:128]
                if .15<(c==1).mean()<.6 and (c==0).mean()>.25:
                    z=look(i,y,x); b=moved(i,l==1) if z else None
                    if b: return (w,i,y,x),l,z,b
        return None
    GG=[]
    while len(GG)<NP:          # all strokes first, then the bare places from the windows that are left
        g=None
        for cap in (4,5,6,8):
            g=stroke(cap)
            if g: break
        assert g,f'only {len(GG)} strokes, by winding {nD}'
        seen.add(g[0][1]); nD[g[0][0]]+=1; GG.append(g)
    say(f'{NP} strokes found, by winding {nD}  {time.time()-t:.0f}s')
    for aD,lD,(VD,(fD,gD,pD,sD,_)),bb in GG:
        aB=bb[:4]; gB,pB=bb[5][1],bb[5][2]; T=None
        for i in (int(k) for k in r.permutation(pool)):
            if i not in seen: T=bare(i)
            if T: break
        assert T,'no more bare squares'
        aT=T[:4]; VT,(fT,gT,pT,sT,_)=T[4],T[5]; seen.add(aT[1]); j=len(out); J=lD==1; g3=gD&gB; m=gs((J&g3&gT).astype(f4),1.5); h=er(J&g3); M=gs(h.astype(f4),1.)*g3; Z=r.standard_normal((K,N,N)).astype(f4); i=er(J)&gD; qD,qB=step(pD,J,J&gD),step(pB,J,J&gB); sc=lambda p,M_:scramble(p,M_,np.random.default_rng(9000+j)); pats=dict(RF=qD,BF=qB,RS=sc(qD,M),BS=sc(qB,M),SI=lot(RI,Z),SB=lot(RB,Z),SX=lot(RX,Z),TS=sc(step(pT,J,J&gT),M),TW=sc(pT,gT.astype(f4))); pats['TW']*=pats['TS'].std()/pats['TW'].std(); st=lambda p:float(np.sqrt((p[2:7][:,i]**2).mean())); a=st(qD)/st(pats['SI']); [lots[k].append(pats[k].copy()) for k in lots]
        for k in lots: pats[k]=pats[k]*a
        X=dict(D=VD,T=VT,**{k:lay(VT,fT,sT,p,m) for k,p in pats.items()}); out.append(np.stack([X[k] for k in ARMS])); mk.append(J); at.append(aD+aT+aB); say(f'{j}: stroke on winding {aD[0]} laid on {aT[0]}; face at layer {np.median(fD):.1f} and {np.median(fT):.1f}; lots x {a:.2f}; strength at depth -1 to 3: own {st(pT):.1f} '+' '.join(f'{k} {st(p):.1f}' for k,p in pats.items())+f' (its own part laid back changes {(lay(VT,fT,sT,pT,m)[:16][:,i].astype(f4)-VT[:16][:,i]).std():.1f})  {time.time()-t:.0f}s')
    A=dict(ink=(alike(MI),alike(np.stack(lots['SI']))),bare=(alike(MB),alike(np.stack(lots['SB']))),twice=(alike(MX),alike(np.stack(lots['SX'])))); say(f'strokes by winding {nD}\nLIKENESS 8 16 24 px along the fibres | 8 16 24 across, at depth 0 and 2: measured, and in the {NP} lots')
    for k,(q,s_) in A.items(): say(f'  {k:5s} measured '+' '.join(f'{x:+.2f}' for x in q)+'\n        lots     '+' '.join(f'{x:+.2f}' for x in s_))
    bad=max(np.abs(q-s_).max() for q,s_ in A.values()); fit=max(fit,bad if bad<=.1 else 9.); say(f'worst difference {bad:.2f} (.10 allowed)'); np.savez(FI_,v=np.stack(out),m=np.stack(mk),at=np.array(at),arms=ARMS,fit=fit); [os.remove(FO) for _ in (0,) if os.path.exists(FO)]; say('CUT, MAY BE READ' if fit<=.1 else 'THE LOTS ARE NOT WHAT THEY SHOULD BE: NOT TO BE READ')
def net():
    import torch,studio as SU; torch.set_num_threads(1); z=np.load(FI_); assert z['fit']<=.1,'the lots are off'; V=z['v']; key=zlib.crc32(V); S=SU.weights('cpu',torch.float32); A=np.full(V.shape[:2]+(96,96),np.nan,f4); t=time.time()
    if os.path.exists(FO): o=np.load(FO); A=o['a'] if int(o['key'])==key else A
    for j in range(len(V)):
        for k in range(V.shape[1]):
            if np.isfinite(A[j,k]).all(): continue
            q=torch.from_numpy(V[j,k][:16,16:144,16:144].astype(f4)[None]).clamp_(0,200).div_(255)
            with torch.inference_mode(): A[j,k]=SU.net(q,S)[0,16:112,16:112].numpy()
        np.savez(FO+'.tmp.npz',a=A,key=key); os.replace(FO+'.tmp.npz',FO); say(f'place {j} read {time.time()-t:.0f}s')
    say('READ')
def pack():
    """the crops as lab ane's door wants them (the same net on the Neural Engine, 16 bit): v uint8 [90, 16, 128, 128], raw greys, layers 0 to 15; places x arms in order"""
    z=np.load(FI_); assert z['fit']<=.1,'the lots are off'; V=z['v']; f=f'{H}/big/FORM3_PACK.npz'; np.savez(f,v=V[:,:,:16,16:144,16:144].reshape(-1,16,128,128),scroll=np.array('PHerc 0139')); import hashlib; say(f'{f}  md5 {hashlib.md5(open(f,"rb").read()).hexdigest()}  {V.shape[0]*V.shape[1]} crops')
def take():
    """lab ane's answers (chances of the inner 96 px) -> the same file net() writes; two crops read again on the processor as a check"""
    import torch,studio as SU; torch.set_num_threads(1); z=np.load(FI_); V=z['v']; p=np.load(f'{H}/big/FORM3_ANE.npz')['p'].astype(f4); assert p.shape==(V.shape[0]*V.shape[1],96,96) and np.isfinite(p).all(),(p.shape,np.isfinite(p).mean()); q=np.clip(p,1e-5,1-1e-5); A=np.log(q/(1-q)).reshape(V.shape[:2]+(96,96)); S=SU.weights('cpu',torch.float32); w=0
    for j,k in ((0,0),(5,2)):
        with torch.inference_mode(): b=SU.net(torch.from_numpy(V[j,k][:16,16:144,16:144].astype(f4)[None]).clamp_(0,200).div_(255),S)[0,16:112,16:112].numpy()
        m=er(z['m'][j])[32:128,32:128]; d=[abs(float((A[j,k]-b)[q].mean())) for q in (m,~m)]; w=max(w,*d); say(f'crop {j} {ARMS[k]}: engine {A[j,k].mean():+.3f}, processor {b.mean():+.3f}, off inside {d[0]:.3f}, outside {d[1]:.3f}, likeness {np.corrcoef(A[j,k].ravel(),b.ravel())[0,1]:.4f}')
    say('share of px at the ends (chance over .999 or under .0001): '+' '.join(f'{a_} {((p.reshape(V.shape[:2]+(96,96))[:,k]>.999)|(p.reshape(V.shape[:2]+(96,96))[:,k]<1e-4)).mean():.3f}' for k,a_ in enumerate(ARMS)))
    assert w<.05,'engine and processor differ'; np.savez(FO,a=A,key=zlib.crc32(V)); say('TAKEN')
def call(G,J):
    d=dict(zip(ARMS,G.T))
    def sh(a,b,c,e): n,m=d[a]-d[b],d[c]-d[e]; return [float(n.mean()/m.mean()),*map(float,np.percentile(n[J].mean(1)/m[J].mean(1),(2.5,97.5)))]
    room={f'RF-{b}':sh('RF',b,'D','T') for b in ('BF','SB','BS')}; si,sx,rs=sh('SI','SB','RF','SB'),sh('SX','SB','RF','SB'),sh('RS','BS','RF','BS'); hurt=sh('SB','BF','D','T'); raw={a:sh(a,'BF','RF','BF') for a in ('SI','SX','RS')}; cl=sh('TS','TW','D','T'); ab=sh('SI','SB','D','T')
    if any(x[0]<.3 or x[1]<.15 for x in room.values()): w='NOT KNOWN'
    elif si[0]>=.6 and si[1]>.2 and rs[0]>=.3 and ab[0]>=.25 and ab[1]>.1: w='INK CAN BE MADE OUT OF NUMBERS'
    elif all(x[0]<.2 and x[2]<.5 for x in (si,sx,rs)) and all(x[0]<.35 for x in raw.values()) and abs(cl[0])<.1: w="TWO-POINT NUMBERS DON'T MAKE INK"
    else: w='CANNOT TELL'
    return w,dict(room=room,SI=si,SX=sx,RS=rs,SB_BF=hurt,raw=raw,TS_TW=cl,SI_abs=ab)
def word():
    z=np.load(FI_); o=np.load(FO); A=o['a']; assert int(o['key'])==zlib.crc32(z['v']) and np.isfinite(A).all(),'answers and crops do not belong together'; judge(A,z['m'],z['at'],True)
def judge(A,masks,at,store=False):
    c=np.s_[32:128,32:128]; I=[er(q)[c] for q in masks]; X=[~ndi.binary_dilation(q,iterations=4)[c] for q in masks]; me=lambda R:np.array([[A[j,k][R[j]].mean() for k in range(len(ARMS))] for j in range(len(A))]); G,Go=me(I),me(X); J=np.random.default_rng(1).integers(0,len(G),(4000,len(G))); assert np.isfinite(G).all() and np.isfinite(Go).all(); head='place   '+'  '.join(f'{a:>6s}' for a in ARMS)
    for n,g in (('INSIDE the outline',G),('OUTSIDE, 4 px off',Go)): say(n+'\n'+head); [say(f'{j} {at[j][0]:2d} {at[j][4]:2d}  '+'  '.join(f'{x:+6.2f}' for x in y)) for j,y in enumerate(g)]; say('mean     '+'  '.join(f'{x:+6.2f}' for x in g.mean(0)))
    (w1,o1),(w2,o2)=call(G,J),call(G-Go,J)
    f=lambda x:f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'
    for n,q in (('INSIDE',o1),('INSIDE LESS OUTSIDE',o2)): say(n+'\n  of real ink, D - T: '+', '.join(f'{k} {f(x)}' for k,x in q['room'].items())+f'; SB-BF {f(q["SB_BF"])}; TS-TW {f(q["TS_TW"])}; SI-SB {f(q["SI_abs"])}\n  OF THE ROAD from their own noughts: '+', '.join(f'{k} {f(q[k])}' for k in ('SI','SX','RS'))+'\n  of RF - BF, counted from BF: '+', '.join(f'{k} {f(x)}' for k,x in q['raw'].items()))
    d=dict(zip(ARMS,G.T)); e=(d['SI']-d['SB'])/(d['D']-d['T']).mean(); say(f'SI over SB in {(e>0).sum()} of {len(e)} places, spread {e.std(ddof=1):.2f} of D - T'); w=w1 if w1==w2 else f'CANNOT TELL (inside: {w1}; inside less outside: {w2})'; first='THE NET TAKES PAPYRUS BY LOT FOR INK, AT LEAST IN PART (SB - BF is .15 or more). ' if o1['SB_BF'][0]>=.15 else ''; say('WORD: '+first+w)
    if store: json.dump(dict(inside=o1,less_outside=o2,word=first+w),open(f'{H}/out/FORM_WORD.json','w'))
    return first+w
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); r=np.random.default_rng(0); A=np.zeros((K,K,PAD,PAD//2+1),c8); B=np.zeros((PAD,PAD//2+1)); n=512; ky,kx=np.meshgrid(sf.fftfreq(n),sf.rfftfreq(n),indexing='ij'); line=np.exp(-.5*((np.abs(ky)-1/8)/.02)**2)*(np.abs(kx)<.005); dp=np.exp(-.5*((U-1)/2.)**2)[:,None,None]; y,x=np.indices((n,n)); true=0
    for q in range(12):
        L=sf.irfft2(sf.rfft2(r.standard_normal((n,n)))*line,s=(n,n)); L/=L.std(); F=(1.4*L*dp+gs(r.standard_normal((K,n,n)),(1.,1.2,1.2))*20).astype(f4); true=true+np.abs(sf.rfft2(F[3]))**2; a=(0,np.pi/4,np.pi/2)[q%3]; s=np.mod(x*np.sin(a)+y*np.cos(a),64)<25; e=er(s); add(A,B,step(F,s,e),gs(e.astype(f4),SM))
    C=numb(A,B); t=time.time(); R,neg,_,_=root(C); say(f'(roots in {time.time()-t:.0f}s)'); X=np.stack([lot(R,r.standard_normal((K,N,N))) for _ in range(12)]); c=sf.irfft2(true,s=(n,n)); tr=c[0,[8,16,24]]/c[0,0]; got=alike(X)[:3]; ok(f'lines like those of papyrus, seen through strips of 21 px, stay as long in the lots: likeness 8 16 24 px along {got.round(2)} of {tr.round(2)}, worst miss {neg:.3f}',np.abs(got-tr).max()<.05); ok(f'strength of a lot {X[:,3].std()/true_std(true,n,12):.2f}',abs(X[:,3].std()/true_std(true,n,12)-1)<.1)
    N1=np.indices((N,N)); f=10.3+.8*np.sin(N1[1]/40)+.7*np.cos(N1[0]/33); z=np.arange(17)[:,None,None]; V=gs((45+75*((z<f)&(z>f-7))).astype(f4),(.9,0,0))+gs(r.standard_normal((17,N,N)),(1.,1.5,1.5))*40; V=np.clip(np.rint(V),1,255).astype(np.uint8); fs,g,p,s,odd=flat(V); ok(f'the slow face is found within {np.abs((fs-f)[g]-np.median((fs-f)[g])).mean():.2f} layers, {odd.mean():.3f} left out',np.abs((fs-f)[g]-np.median((fs-f)[g])).mean()<.2); m=np.ones((N,N),f4); D=lay(V,fs,s,p,m).astype(f4)-V; ok(f'its own fine part laid back changes the stack by {D[2:14].std():.2f} grey (its strength {p[2:12].std():.1f}), a strange one by {(lay(V,fs,s,X[0],m).astype(f4)-V)[2:14].std():.2f}',D[2:14].std()<.3*p[2:12].std()); ok('no outline, no change',(lay(V,fs,s,X[0],m*0)==V).all()); p2=flat(lay(V,fs,s,X[0],m))[2]; u=np.s_[2:9]; pp=X[0]-np.stack([gs(a,4.5) for a in X[0]]); cc=np.corrcoef(p2[u].ravel(),pp[u].ravel())[0,1]; ok(f'a laid pattern is found again: likeness {cc:.2f}',cc>.9); M=np.zeros((N,N),f4); M[40:120,50:110]=1; q=scramble(pp,M,r); a=lambda t:np.corrcoef(t[3].ravel(),t[5].ravel())[0,1]; ok(f'scrambling keeps strength {q.std()/pp[:,40:120,50:110].std():.2f}, not the picture {np.corrcoef(q[3].ravel(),pp[3].ravel())[0,1]:+.2f}',abs(q.std()/pp[:,40:120,50:110].std()-1)<.1)
    mk=np.zeros((NP,N,N),bool); mk[:,50:110,60:90]=True; at=np.zeros((NP,12),int)          # planted answers: does the word come out right?
    def plant(**e): v=dict(D=2.,T=0.,RF=1.1,BF=0.,RS=0.,BS=0.,SI=0.,SB=0.,SX=0.,TS=0.,TW=0.); v.update(e); o_=v.pop('o',0.); f_=v.pop('f',0.); return np.stack([np.stack([np.where(mk[j][32:128,32:128],-1.+v[k]+r.normal(0,.35),-1.5+f_*v[k]+(o_ if k=='SI' else 0))+r.normal(0,.3,(96,96)) for k in ARMS]) for j in range(NP)]).astype(f4)
    for nm,e,want in (('nothing but the picture',{},"DON'T"),("the lots are as good as the real pattern",dict(SI=1.,SX=1.2,RS=1.),'CAN BE'),('only the own numbers bring it',dict(RS=.8),'CANNOT'),('any lot fires',dict(SB=1.,SI=1.05,SX=1.1,RS=1.,BS=1.),'BY LOT FOR INK'),('noughts that fire a little',dict(RF=1.3,SB=.5,BS=.5,SI=.55,SX=.6,RS=.55),'CANNOT TELL'),('the outline spoils the own numbers',dict(RF=1.6,BS=.4,RS=.4,TS=.4),'CANNOT TELL'),('a louder crop, not ink',dict(SI=1.,SX=1.2,RS=1.,o=1.),'CANNOT TELL'),('a third leaks out everywhere',dict(SI=1.,SX=1.2,RS=1.,f=.3),'CAN BE'),('the real pattern was not carried',dict(RF=.2),'NOT KNOWN')):
        import io,contextlib
        with contextlib.redirect_stdout(io.StringIO()): w=judge(plant(**e),mk,at)
        ok(f'planted: {nm}: {w}',want in w)
def true_std(P2,n,q): return float(np.sqrt(sf.irfft2(np.where(np.hypot(sf.fftfreq(n)[:,None],sf.rfftfreq(n)[None])>=KMIN,P2,0),s=(n,n))[0,0]/q/n/n))
if __name__=='__main__': dict(numbers=numbers,cut=cut,net=net,pack=pack,take=take,word=word,test=test)[sys.argv[1]]()
