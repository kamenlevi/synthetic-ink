"""form4.py cutA | wordA | test : FIRST PART OF 'WHAT IN THE PICTURE' (the test page; PHerc 0139, open windows, windings the winner's FINAL net was never taught: 23, 34, 47, 51, 53).
BENDS (for lab knife): 40 crops by lot that hold ink and bare papyrus side by side; the stack is read not at layer l but at l + a(y, x): a = A sin(2 pi (way along a direction by lot) / length + phase by lot), A = 2, 4, 6 px, length 64, 128, 512 px; and plain shifts of 4 and 6 px, up or down by lot. Direction, phase and sign are the same for every height and length of a crop. Outside the 17 layers the outermost layer stands in.
LIST_21b: is it the stroke or the place? The 19 real strokes' own fine patterns (form3.py: RF) laid on four more bare places each; and the fine patterns of 19 FALSE FRIENDS (spots on bare papyrus the net takes for ink, big/SCAN4_ANE.npz) laid on four places each, and read in their own place; the strokes a second time inside the inner 96 px only, as the friends are."""
import sys,json,os,time,hashlib; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F,patch as P; from scipy import ndimage as ndi
H=F.H; f4=np.float32; say=F.say; WD=F.WD; HOPS=(4,8,12,16); FA=f'{H}/big/PICA_PACK.npz'; FB=f'{H}/big/PICA_AT.npz'; FO=f'{H}/big/PICA_ANE.npz'; STATES=[('straight',0,0)]+[('wave',A,L) for L in (64,128,512) for A in (2,4,6)]+[('shift',4,0),('shift',6,0),('shift',.5,0)]
BOX=np.zeros((160,160),bool); BOX[32:128,32:128]=True
def cells(l):
    """label crop 96 x 96 -> 36 cells of 16 px: 1 ink, 2 bare, 0 neither"""
    q=l.reshape(6,16,6,16); i,b=(q==1).mean((1,3)),(q==0).mean((1,3)); return np.where((i>.6)&(i+b>.9),1,np.where((b>.9)&(i<.02),2,0)).ravel().astype(np.uint8)
def lo(p): q=np.clip(p.astype(f4),1e-5,1-1e-5); return np.log(q/(1-q))
def bend(V,kind,A,L,th,ph,sg):
    """V [17, h, w] uint8 -> 16 layers of the bent stack, share of px that lay outside the stack"""
    h,w=V.shape[1:]; y,x=np.indices((h,w)); a=sg*A*np.ones((h,w)) if kind=='shift' else A*np.sin(2*np.pi*(x*np.cos(th)+y*np.sin(th))/L+ph) if kind=='wave' else np.zeros((h,w)); z=np.arange(16)[:,None,None]+a[None]; out=(z<0)|(z>16)
    return np.clip(np.rint(F.cubic(V.astype(f4),np.clip(z,0,16).astype(f4))),1,255).astype(np.uint8),float(out.mean())
def windows(): W,v=F.windows(); return W,v,[i for i,w in enumerate(W) if WD.get(w[0]) in F.NEVER]
def friends(W,v):
    """19 false friends by lot, at most two a window, face and hole tests as for the strokes, 8 px off any drawn or unsure ink: [(winding, window, y, x of a 160 px crop)], outline [160, 160], the net's own answer"""
    p=np.load(f'{H}/big/SCAN4_ANE.npz')['p'].astype(f4); at=np.load(f'{H}/big/SCAN4_AT.npz')['at']; g=lo(p); C=[]
    for i in range(len(g)):
        lb,c=ndi.label(ndi.gaussian_filter(g[i],1.5)>-.2)
        if c: n=np.bincount(lb.ravel()); n[0]=0; k=int(n.argmax()); C.append((i,int(n[k]),lb==k)) if n[k]>=900 else None
    r=np.random.default_rng(77); O=[]; cnt={}; lost=0
    for j in r.permutation(len(C)):
        i,a,m=C[j]; w=int(at[i][1])
        if cnt.get(w,0)>=2 or len(O)>=19: continue
        y0,x0=int(at[i][2])-16,int(at[i][3])-16; J=np.zeros((160,160),bool); J[32:128,32:128]=m; lost+=1
        if min(y0,x0)<0 or max(y0,x0)>864 or WD[W[w][0]] not in F.NEVER: continue
        S=np.asarray(v[W[w][5]][W[w][6]][:,y0:y0+160,x0:x0+160]); l=np.asarray(P.label(W[w][5],W[w][6]))[y0:y0+160,x0:x0+160]
        if (S.min(0)==0).any() or (l[ndi.binary_dilation(J,iterations=6)]!=0).any(): continue
        fs,gd=F.flat(S)[:2]
        if gd[32:128,32:128].mean()<.97 or not 7<=np.median(fs[32:128,32:128])<=12.5: continue
        lost-=1; cnt[w]=cnt.get(w,0)+1; O.append(((int(at[i][0]),w,y0,x0),J,float(g[i][m].mean())))
    say(f'{lost} spots left out by the face, hole or label tests'); return O,len(C)
def cutA():
    W,v,pool=windows(); r=np.random.default_rng(3111); t=time.time(); V=[];K=[]; got=[]; cnt={}; far=[]; tw=[]
    for _ in range(60000):          # crops for the bends
        if len(got)>=40: break
        i=int(pool[r.integers(len(pool))]); y,x=(int(a) for a in r.integers(0,1024-128,2)); 
        if cnt.get(i,0)>=2 or any(g[0]==i and abs(g[1]-y)<128 and abs(g[2]-x)<128 for g in got): continue
        c=cells(np.asarray(P.label(W[i][5],W[i][6])[y+16:y+112,x+16:x+112]))
        if (c==1).sum()<4 or (c==2).sum()<8: continue
        S=np.asarray(v[W[i][5]][W[i][6]][:,y:y+128,x:x+128])
        if (S.min(0)==0).any(): continue
        cnt[i]=cnt.get(i,0)+1; got.append((i,y,x,c)); th,ph,sg=r.uniform(0,np.pi),r.uniform(0,2*np.pi),float(r.choice([-1,1])); tw.append((th,ph,sg))
        for s,(k,A,L) in enumerate(STATES): q,o=bend(S,k,A,L,th,ph,sg); q=S[:16].copy() if s==0 else q; V.append(q); K.append((0,len(got)-1,s,i,y,x)); far.append((s,o))
    say(f'{len(got)} crops for the bends from {len(cnt)} windows, windings {sorted({WD[W[g[0]][0]] for g in got})}, ink cells {sum((g[3]==1).sum() for g in got)}, bare {sum((g[3]==2).sum() for g in got)}  {time.time()-t:.0f}s'); far=np.array(far); say('share of px outside the 17 layers: '+', '.join(f'{k} {A} {L or ""}: {far[far[:,0]==s,1].mean():.2f}' for s,(k,A,L) in enumerate(STATES)))
    z=np.load(F.FI_); X=z['v'][:,:2]; M=z['m']; at=z['at']; n=len(X); hosts=[F.flat(X[k,1]) for k in range(n)]; I=np.s_[:16,16:144,16:144]
    def put(j,k,J,g,p,kind):
        fT,gT,_,sT,_=hosts[k]; m=F.gs((J&g&gT).astype(f4),1.5); q=F.step(p,J,J&g); V.append(F.lay(X[k,1],fT,sT,q,m)[I]); K.append((kind,j,k,int(at[k][5]),int(at[k][6]),int(at[k][7])))
    for j in range(n):
        f,g,p,s,_=F.flat(X[j,0]); [put(j,(j+h)%n,M[j],g,p,1) for h in HOPS]; [put(j,(j+h)%n,M[j]&BOX,g,p,4) for h in HOPS]
    O,all_=friends(W,v); JF=[]; own=[]
    for j,(a,J,m) in enumerate(O):
        S=np.asarray(v[W[a[1]][5]][W[a[1]][6]][:,a[2]:a[2]+160,a[3]:a[3]+160]); f,g,p,s,_=F.flat(S); V.append(S[I].copy()); K.append((2,j,-1,a[1],a[2],a[3])); JF.append(J); own.append(m); hs=[k for k in (j,*[(j+h)%n for h in HOPS]) if int(at[k][5])!=a[1]][:4]; [put(j,k,J,g,p,3) for k in hs]
    say(f'{len(O)} false friends of {all_}, windings {sorted(o[0][0] for o in O)}, their own answers {np.mean(own):+.2f} ({min(own):+.2f} to {max(own):+.2f}), px {int(np.mean([J.sum() for J in JF]))}; real outlines {int(M[:,32:128,32:128].sum((1,2)).mean())} px'); V=np.array(V,np.uint8); assert len(V)==len(K) and not (V.max((2,3))==0).any(); np.savez(FA,v=V,scroll=np.array('PHerc 0139')); np.savez(FB,k=np.array(K),cells=np.array([g[3] for g in got]),win=np.array([g[0] for g in got]),J=np.array(JF),own=np.array(own),friends=np.array([o[0] for o in O]),turn=np.array(tw),far=np.array([far[far[:,0]==s,1].mean() for s in range(len(STATES))])); [os.remove(FO) for _ in (0,) if os.path.exists(FO)]; say(f'{V.shape}  md5 {hashlib.md5(open(FA,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def boot(num,den,win,n=4000,seed=1):
    u=np.unique(win); by=[np.flatnonzero(win==w) for w in u]; r=np.random.default_rng(seed); J=[np.concatenate([by[i] for i in r.integers(0,len(u),len(u))]) for _ in range(n)]; a=[num[j].mean()/den[j].mean() for j in J]; return (float(num.mean()/den.mean()),*map(float,np.percentile(a,(2.5,97.5)))),np.array(a)
def bends(A,C,win):
    """A [crops, states, 36] mean log odds a cell, C cells -> table: pairs right inside a crop, less straight, answer left; windows drawn again"""
    ok=lambda a,c:(a[c==1][:,None]>a[c==2][None]).mean(); R=np.array([[ok(a[s],c) for s in range(A.shape[1])] for a,c in zip(A,C)]); G=np.array([[a[s][c==1].mean()-a[s][c==2].mean() for s in range(A.shape[1])] for a,c in zip(A,C)]); u=np.unique(win); by=[np.flatnonzero(win==w) for w in u]; r=np.random.default_rng(1); J=[np.concatenate([by[j] for j in r.integers(0,len(u),len(u))]) for _ in range(3000)]; O=[]
    for s,(k,A_,L) in enumerate(STATES):
        d=R[:,s]-R[:,0]; q=np.percentile([d[j].mean() for j in J],(2.5,97.5)); e=np.percentile([G[j,s].mean()/G[j,0].mean() for j in J],(2.5,97.5)); O.append(dict(kind=k,A=A_,L=L,pairs=float(R[:,s].mean()),less=float(d.mean()),lo=float(q[0]),hi=float(q[1]),left=float(G[:,s].mean()/G[:,0].mean()),llo=float(e[0]),lhi=float(e[1]))); say(f'  {k:8s} {A_ or "":>2} {L or "":>4}  pairs right {R[:,s].mean():.3f}  {d.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]   answer left {O[-1]["left"]:.2f} [{e[0]:.2f}, {e[1]:.2f}]')
    for i,h in enumerate((2,4,6)):
        for x,nm in ((1,'64'),(4,'128')): d=R[:,x+i]-R[:,7+i]; q=np.percentile([d[j].mean() for j in J],(2.5,97.5)); say(f'  {h} px high: {nm} px less 512 px waves {d.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]')
    return O
def wordA():
    z=np.load(FB); K=z['k']; p=np.load(FO)['p']; assert len(p)==len(K) and np.isfinite(p).all(); g=lo(p); q=K[:,0]==0; B=g[q].reshape(-1,len(STATES),6,16,6,16).mean((3,5)).reshape(-1,len(STATES),36); say(f'BENDS: {len(B)} crops, {len(np.unique(z["win"]))} windows'); O=dict(bends=bends(B,z['cells'],z['win']))
    for s,o in enumerate(z['far']): O['bends'][s]['outside']=float(o); say(f'  {STATES[s]} outside the 17 layers {o:.2f}'+('   OVER A QUARTER' if o>.25 else ''))
    for u in (1,-1): q_=z['turn'][:,2]==u; say(f'SHIFTS ONLY, crops read {"further out" if u>0 else "further in"} ({int(q_.sum())}):'); o=bends_quiet(B[q_],z['cells'][q_],z['win'][q_]); [say(f'  shift {x["A"]}: {x["less"]:+.3f} [{x["lo"]:+.3f}, {x["hi"]:+.3f}], answer left {x["left"]:.2f}') for x in o if x['kind']=='shift']
    y=np.load(F.FI_); f3=np.load(F.FO); assert int(f3['key'])==F.zlib.crc32(y['v']); A3=f3['a']; M=y['m']; c=np.s_[32:128,32:128]; ar=F.ARMS.index; n=len(M); E=[F.er(m)[c] for m in M]; Eb=[F.er(m&BOX)[c] for m in M]; EF=[F.er(m)[c] for m in z['J']]
    for x in np.flatnonzero(K[:,0]==2): d=float(g[x][z['J'][K[x,1]][c]].mean()-z['own'][K[x,1]]); assert abs(d)<.05,('a friend read twice differs',K[x,1],d)
    T=lambda k,e:A3[k,ar('T')][e].mean(); real=float(np.mean([A3[j,ar('D')][E[j]].mean()-T(j,E[j]) for j in range(n)])); S=np.full((n,1+len(HOPS)),np.nan); S[:,0]=[A3[j,ar('RF')][E[j]].mean()-T(j,E[j]) for j in range(n)]; gb=np.zeros((n,len(HOPS)))
    for x in np.flatnonzero(K[:,0]==1): _,j,k=K[x,:3]; S[j,1+HOPS.index((k-j)%n)]=g[x][E[j]].mean()-T(k,E[j])
    for x in np.flatnonzero(K[:,0]==4): _,j,k=K[x,:3]; gb[j,HOPS.index((k-j)%n)]=g[x][Eb[j]].mean()-T(k,Eb[j])
    S/=real; ow=np.array([A3[j,ar('D')][E[j]].mean()-T(j,E[j]) for j in range(n)])/real; nb=np.array([A3[j,ar('BF')][E[j]].mean()-T(j,E[j]) for j in range(n)])/real; say(f"LIST_21b: gain over the untouched place, in units of real ink's mean answer ({real:+.2f} log odds); first column = the place of tonight's first look"); [say(f'  stroke {j:2d} (window {y["at"][j][1]}, winding {y["at"][j][0]}): '+' '.join(f'{x:+.2f}' for x in S[j])+f'   mean {S[j].mean():+.2f}, over .5 at {(S[j]>.5).sum()} of {S.shape[1]}; own ink {ow[j]:+.2f}, bare pattern laid the same way {nb[j]:+.2f}') for j in np.argsort(-S.mean(1))]
    share=lambda Q:(lambda vs,w:vs/(vs+w))(max(Q.mean(1).var(ddof=1)-Q.var(1,ddof=1).mean()/Q.shape[1],0),Q.var(1,ddof=1).mean()); cnt=lambda Q:int(((Q>.5).sum(1)>=4).sum()); r=np.random.default_rng(1); lk=[cnt(np.stack([S[r.permutation(n),i] for i in range(S.shape[1])],1)) for _ in range(4000)]; SH=np.stack([S[(np.arange(n)-h)%n,i] for i,h in enumerate((0,)+HOPS)],1); say(f'STEADY strokes (over .5 at 4 of 5 places): {cnt(S)} of {n}; by luck {np.mean(lk):.1f}, at most {np.percentile(lk,97.5):.0f}. Share of the scatter: the stroke {share(S):.2f}, the place {share(SH):.2f}. Mean share {S[:,1:].mean():+.2f} on the four new places, {S[:,0].mean():+.2f} on the first; bare patterns {nb.mean():+.2f}')
    base=lambda e:np.mean([T(k,e) for k in range(n)]); rj=np.array([A3[j,ar('D')][Eb[j]].mean()-base(Eb[j]) for j in range(n)]); own=np.array([g[x][EF[K[x,1]]].mean()-base(EF[K[x,1]]) for x in np.flatnonzero(K[:,0]==2)]); L=[[] for _ in EF]
    for x in np.flatnonzero(K[:,0]==3): _,j,k=K[x,:3]; L[j].append(g[x][EF[j]].mean()-T(k,EF[j]))
    Q=np.array([np.mean(a) for a in L]); a,A_=boot(gb.mean(1),rj,np.arange(n)); b,B_=boot(Q,own,z['friends'][:,1]); f=lambda t:f'{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]'; d=np.percentile(A_-B_,(2.5,97.5)); say(f'FALSE FRIENDS AGAINST STROKES, both laid inside the inner 96 px only: in their own place friends give {own.mean():+.2f} over bare papyrus, strokes {rj.mean():+.2f}; on strange places the fine pattern keeps of its own answer: friends {f(b)}, strokes {f(a)}; strokes less friends {a[0]-b[0]:+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]'); O.update(strangers=S.tolist(),steady=cnt(S),luck=float(np.percentile(lk,97.5)),friends=(Q/own).tolist(),friends_gain=(Q/real).tolist(),real=real); json.dump(O,open(f'{H}/out/PICA_WORD.json','w'))
def bends_quiet(A,C,win):
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): return bends(A,C,win)
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); r=np.random.default_rng(0); y,x=np.indices((128,128)); l=np.arange(17)[:,None,None]; V=np.clip(100+8*l+0*x[None],1,255).astype(np.uint8); q,o=bend(V,'straight',0,0,0,0,1); ok('straight gives the same layers',(q==V[:16]).all()); q,o=bend(V,'shift',4,0,0,0,1); ok('a shift up of 4 reads layer l + 4',(q[:12]==V[4:16]).all() and abs(o-3/16)<.01); q,o=bend(V,'wave',2,64,0.,0.,1); d=(q[8].astype(float)-V[8])/8; ok(f'a wave of 2 px and 64 px length: {d.min():+.2f} to {d.max():+.2f}, returns after 64 px',abs(d.max()-2)<.1 and abs(d.min()+2)<.1 and np.allclose(d[:,:64],d[:,64:])); L=np.full((96,96),0); L[:32]=1; c=cells(L); ok('cells: two rows of ink, four of bare papyrus',(c[:12]==1).all() and (c[12:]==2).all())
    C=np.array([c]*40); A=np.zeros((40,len(STATES),36)); A+=r.normal(0,1,(40,1,36))+r.normal(0,.2,A.shape); A[:,:,:12]+=2.; A[:,3,:12]-=1.; import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): O=bends(A,C,np.arange(40)//2)
    ok(f'planted: one state loses half of the answer: {O[3]["left"]:.2f} left, pairs {O[3]["less"]:+.3f}; another {O[5]["left"]:.2f}, {O[5]["less"]:+.3f}',abs(O[3]['left']-.5)<.05 and O[3]['hi']<0 and abs(O[5]['less'])<.02)
if __name__=='__main__': dict(cutA=cutA,wordA=wordA,test=test)[sys.argv[1]]()
