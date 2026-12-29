"""form2.py numbers | cut | net | word | test : CAN INK BE MADE OUT OF NUMBERS AT ALL? (the test page; PHerc 0139, open windows only.)
lab mark: the winner's net reads the pattern of ink's fine greys (waves under 24 px); ink's averages (links between depths, coupling, mean grey) bring .07 to .10 of its answer. Not in that list: the DIRECTION of the pattern. Here ink gets ALL its two-point numbers at once: the likeness of every depth with every depth, for every wave, in every direction.
COORDINATES: depth u under the written face smoothed over 6 px (u = -3 outside to 10 inside), so the fine relief is part of the pattern and nothing is torn. FINE = the plane at depth u less its own Gaussian of 4.5 px.
numbers  matrices S(wave, direction) [14 x 14 depths] of the fine part under real strokes and on bare papyrus (8 px and more off any ink) of the same windows, windings the FINAL net was taught -> out/FORM_S.npz
cut      places on windings it was never taught (23, 34, 47, 51, 53): D a real stroke in its own crop; T a bare place of another window; laid on T inside D's outline: RF the real stroke's own fine part; BF the fine part of a third, bare place (nought); RS the same with random phases, ONE set for all depths (the stroke's own numbers, no form); SI a pattern by lot with ink's numbers; SB with bare papyrus' numbers, from the very same lots -> big/FORM_IN.npz
net      the winner's FINAL net on the processor, one crop a call, answers stored after each -> big/FORM_OUT.npz
word     shares of (D - T), places drawn again"""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ.setdefault('OMP_NUM_THREADS','1'); sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']; import numpy as np,face2,patch as P; from scipy import ndimage as ndi,fft as sf
H=P.H; f4=np.float32; U=np.arange(-3,11); K=len(U); NEVER={23,34,47,51,53}; N=160; WD=json.load(open(f'{H}/out/WIND.json')); say=lambda s:print(s,flush=True); NP=10
RE=1/np.array([48,28,20,15,11,8.5,6.5,5,4,3.2,2.6,2.2,1.9,1.41]); NR,NT=len(RE)-1,8; FI_=f'{H}/big/FORM_IN.npz'; FO=f'{H}/big/FORM_OUT.npz'; ARMS=('D','T','RF','BF','RS','SI','SB')
def cubic(V,z):
    """V [L, h, w] read at layers z [k, h, w], Catmull-Rom along depth"""
    L=len(V); k=np.floor(z).astype(np.int16); t=(z-k).astype(f4); g=lambda j:np.take_along_axis(V,np.clip(k+j,0,L-1).astype(np.intp),0); return g(-1)*(-.5*t+t*t-.5*t**3)+g(0)*(1-2.5*t*t+1.5*t**3)+g(1)*(.5*t+2*t*t-1.5*t**3)+g(2)*(-.5*t*t+.5*t**3)
def flat(V):
    """-> slow face, where it's known, fine part and slow part at depths U"""
    V=V.astype(f4); f,_=face2.half(V); ok=np.isfinite(f)&(V.min(0)>0); fs=face2.smooth(np.where(ok,f,np.nan),6.); good=np.isfinite(fs)&(ndi.gaussian_filter(ok*1.,4.)>.6); fs=np.where(np.isfinite(fs),fs,np.nanmedian(f) if ok.any() else 10.).astype(f4); G=cubic(V,fs[None]-U[:,None,None].astype(f4)); w=ndi.gaussian_filter(good.astype(f4),4.5)+1e-3; s=np.stack([ndi.gaussian_filter(np.where(good,g,0),4.5)/w for g in G]); return fs,good,np.where(good,G-s,0).astype(f4),s.astype(f4)
def bins(n):
    ky,kx=np.meshgrid(sf.fftfreq(n),sf.rfftfreq(n),indexing='ij'); r=np.hypot(ky,kx); th=np.mod(np.arctan2(ky,kx),np.pi); return r,th
def add(A,p,M):
    """adds the cross products of the masked fine part to A [NR, NT, K, K], n [NR, NT]; returns the mask's sum of squares"""
    n=p.shape[-1]; r,th=bins(n); F=sf.rfft2(p*M,workers=1); ir=np.digitize(r,RE)-1; it=np.rint(th/(np.pi/NT)).astype(int)%NT; ok=(ir>=0)&(ir<NR); ix=(ir*NT+it)[ok]; X=F[:,ok]; o=np.argsort(ix,kind='stable'); X=X[:,o]; c=np.bincount(ix,minlength=NR*NT); e=np.r_[0,np.cumsum(c)]; m2=float((M*M).sum())
    for b in range(NR*NT):
        if c[b]: x=X[:,e[b]:e[b+1]]; A[b//NT,b%NT]+=(x@x.conj().T).real/c[b]
    return m2
def root(S,n):
    """matrix square roots of S at every wave of an n x n plane, S drawn smoothly between the bins"""
    r,th=bins(n); lc=.5*(np.log(RE[1:])+np.log(RE[:-1])); a=np.clip(np.interp(np.log(np.maximum(r,1e-6)),lc,np.arange(NR)),0,NR-1); i=np.minimum(a.astype(int),NR-2); fa=a-i; b=th/(np.pi/NT); j=b.astype(int)%NT; fb=b-np.floor(b); q=lambda x:x[...,None,None]; M=q((1-fa)*(1-fb))*S[i,j]+q((1-fa)*fb)*S[i,(j+1)%NT]+q(fa*(1-fb))*S[i+1,j]+q(fa*fb)*S[i+1,(j+1)%NT]; w,v=np.linalg.eigh(M); R=(v*np.sqrt(np.maximum(w,0))[...,None,:])@np.swapaxes(v,-1,-2); return np.where((r>=RE[0])[...,None,None],R,0)
def lot(R,Z): n=Z.shape[-1]; return sf.irfft2(np.einsum('yxkl,lyx->kyx',R,sf.rfft2(Z)),s=(n,n)).astype(f4)
def scramble(p,M,r):
    """the pattern inside M with random phases, one set for all depths, filling the plane at the same strength"""
    n=p.shape[-1]; e=np.exp(1j*np.angle(sf.rfft2(r.standard_normal((n,n))))); return (sf.irfft2(sf.rfft2(p*M)*e,s=(n,n))*np.sqrt(n*n/(M*M).sum())).astype(f4)
def lay(V,fs,s,pat,m):
    """the stack V with its fine part inside m replaced by pat [K, h, w]"""
    l=np.arange(len(V),dtype=f4)[:,None,None]; u=fs[None]-l; w=np.clip(u-U[0]+.5,0,1)*np.clip(U[-1]+.5-u,0,1)*m[None]; q=np.clip(u-U[0],0,K-1); new=cubic(s,q)+cubic(pat,q); return np.clip(np.rint(V*(1-w)+w*new),1,255).astype(np.uint8)
def windows():
    W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); return W,{p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}
def numbers():
    W,v=windows(); T=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); r=np.random.default_rng(1); by={}
    for i in r.permutation(len(W)):
        w=WD.get(W[i][0])
        if w in T and w not in NEVER: by.setdefault(w,[]).append(int(i))
    A={k:np.zeros((NR,NT,K,K)) for k in ('ink','bare')}; n=dict(ink=0.,bare=0.); t=time.time(); used=0; px=dict(ink=0,bare=0)
    for w in sorted(by):
        for i in by[w][:4]:
            q=W[i]; L=np.asarray(P.label(q[5],q[6])); I=L==1; best=max(((I[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512))); y,x=best[1:]
            if best[0]<.05: continue
            V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]); l=L[y:y+512,x:x+512]; fs,good,p,s=flat(V); far=ndi.distance_transform_edt(~I)[y:y+512,x:x+512]>=8; used+=1
            for k,m in (('ink',ndi.binary_erosion(l==1,iterations=2)&good),('bare',(l==0)&far&good)): M=ndi.gaussian_filter(m.astype(f4),1.)*m; n[k]+=add(A[k],p,M); px[k]+=int(m.sum())
    S={k:A[k]/n[k] for k in A}; np.savez(f'{H}/out/FORM_S.npz',**S,used=used,windings=sorted(by)); say(f'{used} pieces of 512 px, {len(by)} windings; px under ink {px["ink"]}, bare {px["bare"]}  {time.time()-t:.0f}s'); tell(S)
def tell(S):
    wv=1/np.sqrt(RE[1:]*RE[:-1]); d=lambda s:np.einsum('rtkk->rtk',s); I,B=d(S['ink']),d(S['bare']); say('ink over bare, strength (log) by depth -1 0 1 2 3 5; and STRIPES (waves across the fibres less along, of their sum) bare -> ink at depth 0, 1, 2')
    for r in range(NR): st=lambda s,k:(s[r,4,k]-s[r,0,k])/(s[r,4,k]+s[r,0,k]); g=lambda k:.5*np.log(I[r,:,k].mean()/B[r,:,k].mean()); say(f'  waves {wv[r]:5.1f} px: '+' '.join(f'{g(k):+.2f}' for k in (2,3,4,5,6,8))+'  | '+'  '.join(f'{st(B,k):+.2f} -> {st(I,k):+.2f}' for k in (3,4,5)))
def cut():
    W,v=windows(); S=np.load(f'{H}/out/FORM_S.npz'); RI,RB=root(S['ink'],N),root(S['bare'],N); r=np.random.default_rng(2512); pool=[i for i,w in enumerate(W) if WD.get(w[0]) in NEVER]; out=[];mk=[];at=[]; seenD={};seenT=set(); t=time.time()
    def place(kind,not_w=None):
        for _ in range(20000):
            i=int(pool[r.integers(len(pool))]); q=W[i]; w=WD[q[0]]
            if kind=='ink' and (seenD.get(w,0)>=2 or any(a[1]==i for a in at)) or kind=='bare' and (i in seenT or i==not_w): continue
            y,x=(int(a) for a in r.integers(0,1024-N,2)); l=np.asarray(P.label(q[5],q[6])[y:y+N,x:x+N]); c=l[32:128,32:128]
            if kind=='ink' and not (.25<(c==1).mean()<.6 and (c==0).mean()>.25) or kind=='bare' and not (l==0).all(): continue
            V=np.asarray(v[q[5]][q[6]][:,y:y+N,x:x+N])
            if (V.min(0)==0).any(): continue
            z=flat(V)
            if z[1][32:128,32:128].mean()<.97: continue
            return (w,i,y,x),V,l,z
        raise SystemExit('no place found')
    for j in range(NP):
        aD,VD,lD,(fD,gD,pD,sD)=place('ink'); seenD[aD[0]]=seenD.get(aD[0],0)+1; aT,VT,_,(fT,gT,pT,sT)=place('bare',aD[1]); seenT.add(aT[1]); aB,_,_,(_,_,pB,_)=place('bare',aD[1]); seenT.add(aB[1]); h=(lD==1)&gD; m=ndi.gaussian_filter(((lD==1)&gD&gT).astype(f4),1.5); Z=r.standard_normal((K,N,N)).astype(f4); M=ndi.gaussian_filter(ndi.binary_erosion(h,iterations=2).astype(f4),1.); pats=dict(RF=pD,BF=pB,RS=scramble(pD,M,r),SI=lot(RI,Z),SB=lot(RB,Z)); X=dict(D=VD,T=VT,**{k:lay(VT,fT,sT,p,m) for k,p in pats.items()}); out.append(np.stack([X[a] for a in ARMS])); mk.append(lD==1); at.append(aD+aT+aB); i=ndi.binary_erosion(lD==1,iterations=2); own=pT[:,i].std(1); say(f'{j}: stroke on winding {aD[0]}, laid on {aT[0]}; strength at depth 0 1 2: papyrus itself {own[3:6].round(1).tolist()}, '+', '.join(f'{k} {p[:,i].std(1)[3:6].round(1).tolist()}' for k,p in pats.items())+f'  {time.time()-t:.0f}s')
    np.savez(FI_,v=np.stack(out),m=np.stack(mk),at=np.array(at),arms=ARMS); say('CUT')
def net():
    import torch,studio as SU; torch.set_num_threads(1); z=np.load(FI_); V=z['v']; S=SU.weights('cpu',torch.float32); A=np.full(V.shape[:2]+(96,96),np.nan,f4); t=time.time()
    if os.path.exists(FO): A=np.load(FO)['a']
    for j in range(len(V)):
        for k in range(V.shape[1]):
            if np.isfinite(A[j,k]).all(): continue
            q=torch.from_numpy(V[j,k][:16,16:144,16:144].astype(f4)[None]).clamp_(0,200).div_(255)
            with torch.inference_mode(): A[j,k]=SU.net(q,S)[0,16:112,16:112].numpy()
        np.savez(FO+'.tmp.npz',a=A); os.replace(FO+'.tmp.npz',FO); say(f'place {j} read {time.time()-t:.0f}s')
    say('READ')
def word():
    z=np.load(FI_); A=np.load(FO)['a']; m=np.stack([ndi.binary_erosion(q,iterations=2)[32:128,32:128] for q in z['m']]); G=np.array([[A[j,k][m[j]].mean() for k in range(len(ARMS))] for j in range(len(A))]); d=dict(zip(ARMS,G.T)); say('place   '+'  '.join(f'{a:>6s}' for a in ARMS)); [say(f'{j} {z["at"][j][0]:2d} {z["at"][j][4]:2d}  '+'  '.join(f'{x:+6.2f}' for x in g)) for j,g in enumerate(G)]; r=np.random.default_rng(1); J=r.integers(0,len(G),(4000,len(G))); O={}
    for nm,a,b in (('RF, the real pattern (less BF)',d['RF'],d['BF']),('BF, a bare pattern (less T)',d['BF'],d['T']),('RS, its own numbers without form (less SB)',d['RS'],d['SB']),("SI, ink's numbers by lot (less SB)",d['SI'],d['SB']),("SB, bare papyrus' numbers by lot (less T)",d['SB'],d['T'])): n,e=a-b,d['D']-d['T']; q=n[J].mean(1)/e[J].mean(1); O[nm[:2]]=[float(n.mean()/e.mean()),*map(float,np.percentile(q,(5,95)))]; say(f'{nm:46s} {O[nm[:2]][0]:+.2f} [{O[nm[:2]][1]:+.2f}, {O[nm[:2]][2]:+.2f}] of real ink\'s answer ({(d["D"]-d["T"]).mean():+.2f})')
    si,rf=O['SI'],O['RF']; w='NOT KNOWN: the real pattern itself was not carried over' if rf[0]<.3 else "INK CAN BE MADE OUT OF NUMBERS" if si[0]>=.3 and si[1]>.1 else "TWO-POINT NUMBERS DON'T MAKE INK" if si[0]<.1 or si[2]<.3 else 'CANNOT TELL'; json.dump(dict(O,word=w),open(f'{H}/out/FORM_WORD.json','w')); say('WORD: '+w)
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); r=np.random.default_rng(0); y,x=np.indices((N,N)); f=10.3+.8*np.sin(x/40)+.7*np.cos(y/33); z=np.arange(17)[:,None,None]; base=45+75*((z<f)&(z>f-7)); S=np.zeros((NR,NT,K,K)); d=np.exp(-np.abs(U[:,None]-U[None])/1.5)
    for a in range(NR):
        for b in range(NT): S[a,b]=d*30*(1+.8*np.cos(2*(b*np.pi/NT-np.pi/2)))*np.exp(-((np.log(RE[a]*8))**2))
    R=root(S,N); P1=lot(R,r.standard_normal((K,N,N))); A=np.zeros_like(S); n=0
    for _ in range(12): n+=add(A,lot(R,r.standard_normal((K,N,N))),np.ones((N,N),f4))
    E=A/n; i=np.s_[2:8]; q=np.einsum('rtkk->rt',E)[i]/np.einsum('rtkk->rt',S)[i]; ok(f'a lot has the numbers it was made of: strength {q.mean():.2f}, worst wave and direction {q.min():.2f} to {q.max():.2f}',abs(q.mean()-1)<.1 and q.min()>.6 and q.max()<1.6); c=lambda s:s[i][:,:,3,5].sum()/np.sqrt(s[i][:,:,3,3].sum()*s[i][:,:,5,5].sum()); ok(f'likeness between depths {c(E):.2f} of {c(S):.2f}',abs(c(E)-c(S))<.05)
    V=ndi.gaussian_filter(base.astype(f4),(.9,0,0))+ndi.gaussian_filter(r.standard_normal((17,N,N)),(1.,1.5,1.5))*40; V=np.clip(np.rint(V),1,255).astype(np.uint8); fs,g,p,s=flat(V); ok(f'the slow face is found within {np.abs(fs-f)[g].mean():.2f} layers',np.abs((fs-f)[g]-np.median((fs-f)[g])).mean()<.2); m=np.ones((N,N),f4); B=lay(V,fs,s,p,m).astype(f4); D=B-V; ok(f'its own fine part laid back changes the stack by {D[2:14].std():.2f} grey of {V[2:14].astype(f4).std():.1f}',D[2:14].std()<.15*p.std()*3); ok('no outline, no change',(lay(V,fs,s,P1,m*0)==V).all()); C=lay(V,fs,s,P1,m); _,_,p2,_=flat(C); u=np.s_[2:9]; cc=np.corrcoef(p2[u].ravel(),(P1-np.stack([ndi.gaussian_filter(a,4.5) for a in P1]))[u].ravel())[0,1]; ok(f'a laid pattern is found again: likeness {cc:.2f}, strength {p2[u].std()/P1[u].std():.2f}',cc>.9); M=np.zeros((N,N),f4); M[40:120,50:110]=1; q=scramble(P1,M,r); a=lambda t:np.corrcoef(t[3].ravel(),t[5].ravel())[0,1]; ok(f'scrambling keeps strength {q.std()/P1[:,40:120,50:110].std():.2f} and likeness of depths {a(q):.2f} of {np.corrcoef(P1[3,40:120,50:110].ravel(),P1[5,40:120,50:110].ravel())[0,1]:.2f}, not the picture {np.corrcoef(q[3].ravel(),P1[3].ravel())[0,1]:+.2f}',abs(q.std()/P1[:,40:120,50:110].std()-1)<.1)
if __name__=='__main__': dict(numbers=numbers,cut=cut,net=net,word=word,test=test)[sys.argv[1]]()
