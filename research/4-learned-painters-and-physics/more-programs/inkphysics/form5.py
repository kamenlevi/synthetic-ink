"""form5.py cutB | wordB | test : SECOND PART OF 'WHAT IN THE PICTURE' (the test page, second version; PHerc 0139). IN THEIR OWN PLACE real strokes (19), false friends (11: bare papyrus the winner's FINAL net takes for ink) and quiet bare places (8 noughts) get their fine pattern changed step by step; all else, the slow part and the mean step at the rim too, stays theirs. What is left of the work the fine pattern did?
q = the own pattern [14 depths, 160, 160] less its mean step; b = the pattern of a quiet bare place, brought to q's strength plane by plane. TOP = down to 2 px under the smooth face, BODY = from 5 px on, 3 and 4 px mixed.
OWN    q laid back (the ceiling)     R0 b instead of q (the floor)     R8 R6 R4  THE RULER: c q + root(1 - c c) b: blind damage
TOPQ   q's top over b's body         BODYQ  b's top over q's body
ALONG / ACROSS   q's top slid against q's body, 14 px along the fibres / 6 px across      WALONG / WACROSS  all of q slid as one piece
BRIGHT / DARK    spots brighter / darker than their surroundings are q's, the others b's   NEG  bright and dark exchanged
RISE / REST      every column = a smooth profile moved up or down (rise) plus a rest: q's rise with b's rest / q's rest with b's rise
WIDE / FINE      waves over 6 px of q with finer ones of b / the other way round
T24 / T12        whole columns in tiles of 24 / 12 px, mixed inside the outline            EVEN  strong and weak spots evened out"""
import sys,json,os,time,hashlib; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F,form4 as A,patch as P; from scipy import ndimage as ndi,fft as sf
H=F.H; f4=np.float32; say=F.say; gs=ndi.gaussian_filter; U=F.U; K=F.K; N=F.N; SK=int(np.flatnonzero(U==3)[0])+1; BOX=A.BOX; ARMS=('OWN','R0','R8','R6','R4','TOPQ','BODYQ','ALONG','ACROSS','WALONG','WACROSS','BRIGHT','DARK','NEG','RISE','REST','WIDE','FINE','T24','T12','EVEN'); CK=dict(ALONG='WALONG',ACROSS='WACROSS',T24='WALONG',T12='WALONG',NEG='WALONG'); PAIR=(('TOPQ','BODYQ'),('BRIGHT','DARK'),('RISE','REST'),('WIDE','FINE')); FA=f'{H}/big/PICB_PACK.npz'; FB=f'{H}/big/PICB_AT.npz'; FO=f'{H}/big/PICB_ANE.npz'
rms=lambda p,i:np.sqrt((p[:,i]**2).mean(1)); al=lambda k:ARMS.index(k)
def like(p,q,i,u=np.s_[2:9]): a,b=p[u][:,i].ravel(),q[u][:,i].ravel(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9))
def strong(p,q,i): return (p*(rms(q,i)/np.maximum(rms(p,i),1e-3))[:,None,None]).astype(f4)
def join(p,b,m): w=np.clip(gs(m.astype(f4),1.2),0,1)*np.pi/2; return (np.sin(w)*p+np.cos(w)*b).astype(f4)          # p where m, b elsewhere; soft, strength kept
_t=(np.clip((U-2)/3,0,1)*np.pi/2)[:,None,None]; sk=lambda a,c:(np.cos(_t)*a+np.sin(_t)*c).astype(f4)          # a's top over c's body
def way(q,i):
    """direction of the fibre lines at the face (unit y, x: along the lines) from the pattern 0 to 2 px deep, and how clear it is; not clear (under .2): along x, as papyrus' upper fibres mostly run"""
    g=q[3:6].mean(0); gy,gx=gs(g,1.5,order=(1,0)),gs(g,1.5,order=(0,1)); T=np.array([[(gy*gy)[i].sum(),(gy*gx)[i].sum()],[(gy*gx)[i].sum(),(gx*gx)[i].sum()]]); w,v=np.linalg.eigh(T); c=float((w[1]-w[0])/(w[1]+w[0])); return (v[:,0] if c>=.2 else np.array([0.,1.])),c
def slide(p,b,ok,d,n):
    """p read n px further along direction d (whole px); where that lies outside ok, n px the other way; where both do, b"""
    dy,dx=(int(round(n*c)) for c in d); r=lambda a,s:np.roll(a,(-s*dy,-s*dx),(-2,-1)); o1,o2=r(ok,1),r(ok,-1); return join(r(p,1),join(r(p,-1),b,o2),o1)
def rise(q,s,i):
    """column by column the shift u (px) for which the smooth profile s moved by u comes nearest to s + q over the top -> what the shift makes of the pattern, the rest, u"""
    best=np.full((N,N),1e18,f4); u=np.zeros((N,N),f4); z=np.arange(K,dtype=f4)[:,None,None]
    for a in np.arange(-2.5,2.51,.1): e=((s+q-F.cubic(s,np.clip(z-a,0,K-1)*np.ones((1,N,N),f4)))[:SK]**2).sum(0); t=e<best; best[t]=e[t]; u[t]=a
    h=F.cubic(s,np.clip(z-u[None],0,K-1))-s; h=h-h[:,i].mean(1)[:,None,None]; h=h-np.stack([gs(a,4.5) for a in h]); h[SK:]*=0; return h.astype(f4),(q-h).astype(f4),u
def waves(p,lo=5.,hi=7.): R=np.hypot(sf.fftfreq(N)[:,None],sf.rfftfreq(N)[None]); w=np.clip((1/np.maximum(R,1e-6)-lo)/(hi-lo),0,1); a=sf.irfft2(sf.rfft2(p)*w,s=(N,N)).astype(f4); return a,(p-a).astype(f4)
def tiles(p,b,ok,n,r):
    """n px tiles, each filled with whole columns from another place inside ok (the best of 60 draws; what lies outside ok is b) -> pattern, share of the tiles' px that came from inside"""
    y0,x0=r.integers(0,n,2); O=np.zeros_like(p); W=np.zeros((N,N),f4); ys,xs=np.nonzero(ok); cov=0
    for y in range(y0-n,N,n):
        for x in range(x0-n,N,n):
            t=np.zeros((N,N),bool); t[max(y,0):y+n,max(x,0):x+n]=True; m=t&ok
            if not m.any(): continue
            best=(-1.,0,0)
            for _ in range(60):
                k=r.integers(len(ys)); dy,dx=int(ys[k])-(y+n//2),int(xs[k])-(x+n//2)
                if abs(dy)+abs(dx)<n: continue
                c=float(np.roll(ok,(-dy,-dx),(0,1))[m].mean())
                if c>best[0]: best=(c,dy,dx)
                if c>=.9: break
            c,dy,dx=best; cov+=max(c,0)*m.sum(); w=np.sin(np.clip(gs(t.astype(f4),1.2),0,1)*np.pi/2); O+=w*(join(np.roll(p,(-dy,-dx),(-2,-1)),b,np.roll(ok,(-dy,-dx),(0,1))) if c>=0 else b); W+=w*w
    return (O/np.sqrt(np.maximum(W,1e-3))).astype(f4),float(cov/ok.sum())
def arms(q,s,b,sb,ok,i,r):
    d,cl=way(q,i); ac=np.array([-d[1],d[0]]); mix=lambda c:c*q+np.sqrt(1-c*c)*b; Hq,eq,_=rise(q,s,i); Hb,eb,_=rise(b,sb,i); hs=float(rms(Hq[1:SK],i).mean()/rms(q[1:SK],i).mean()); lq,hq=waves(q); lb,hb=waves(b); Hb,eb,lb,hb=strong(Hb,Hq,i),strong(eb,eq,i),strong(lb,lq,i),strong(hb,hq,i); e=np.sqrt(gs((q[2:7]**2).mean(0)*ok,6.)/(gs(ok*1.,6.)+1e-3)); ab=(np.abs(q)-np.abs(b))/2; ab=ab-np.stack([gs(v,4.5) for v in ab]); wa,wc=slide(q,b,ok,d,14),slide(q,b,ok,ac,6); t24,c24=tiles(q,b,ok,24,r); t12,c12=tiles(q,b,ok,12,r)
    O=dict(OWN=q,R0=b,R8=mix(.8),R6=mix(.6),R4=mix(.4),TOPQ=sk(q,b),BODYQ=sk(b,q),ALONG=sk(wa,q),ACROSS=sk(wc,q),WALONG=wa,WACROSS=wc,BRIGHT=(q+b)/2+ab,DARK=(q+b)/2-ab,NEG=-q,RISE=Hq+eb,REST=eq+Hb,WIDE=lq+hb,FINE=lb+hq,T24=t24,T12=t12,EVEN=q/np.maximum(e,.3*np.median(e[i]))*np.median(e[i]))
    return {k:(O[k] if k in ('OWN','NEG') else strong(O[k],q,i)).astype(f4) for k in ARMS},cl,float(abs(d[1])),hs,c24,c12
def cutB():
    z=np.load(F.FI_); X=z['v'][:,:2]; M=z['m']; at=z['at']; n=len(X); A3=np.load(F.FO)['a'][:,F.ARMS.index('T')]; c=np.s_[32:128,32:128]; Q=np.load(A.FB); W,v,_=A.windows(); hosts=[F.flat(X[k,1]) for k in range(n)]; I=np.s_[:16,16:144,16:144]; r=np.random.default_rng(5111); t=time.time(); V=[];KK=[];LK=[];info=[]
    def run(kind,j,S,J,win,w_):
        f,g,p,s,_=F.flat(S); Jx=ndi.binary_dilation(J&BOX,iterations=4); quiet=[k for k in r.permutation(n) if int(at[k][5])!=win and float(A3[k][F.er(J&BOX)[c]].mean())<-1.1 and (hosts[k][1]&Jx).sum()>.97*Jx.sum()]
        if not quiet: say(f'no quiet place for {kind} {j}'); return
        k=int(quiet[0]); _,gb,pb,sb,_=hosts[k]; ok=Jx&g&gb; i=F.er(ok); q=F.step(p,J,J&g); st=p-q; b=strong(F.step(pb,Jx,ok),q,i); O,*x=arms(q,s,b,sb,ok,i,r); m=gs(ok.astype(f4),1.5); V.append(S[I]); KK.append((kind,j,k,-1,*w_)); LK.append([1.]*3)
        for a,nm in enumerate(ARMS): V.append(F.lay(S,f,s,O[nm]+st,m)[I]); KK.append((kind,j,k,a,*w_)); LK.append([like(O[nm],q,i,u) for u in (np.s_[2:9],np.s_[2:SK],np.s_[:])])
        info.append((kind,j,k,*x))
    for j in range(n): run(0,j,X[j,0],M[j],int(at[j][1]),(int(at[j][1]),int(at[j][2]),int(at[j][3])))
    for j,(wd,w,y,x) in enumerate(Q['friends'].astype(int)): run(1,j,np.asarray(v[W[w][5]][W[w][6]][:,y:y+160,x:x+160]),Q['J'][j],int(w),(int(w),int(y),int(x)))
    for j in [j for j in range(n) if float(A3[j][F.er(M[j]&BOX)[c]].mean())<-1.1][:8]: run(2,j,X[j,1],M[j],int(at[j][5]),(int(at[j][5]),int(at[j][6]),int(at[j][7])))
    info=np.array(info); KK=np.array(KK); LK=np.array(LK); [say(f'{nm}: {int((info[:,0]==k).sum())}; fibre lines clear by {np.median(info[info[:,0]==k,3]):.2f}, not clear (under .2) {int((info[info[:,0]==k,3]<.2).sum())}, running along x {int((info[info[:,0]==k,4]>.9).sum())}; the rise holds {np.median(info[info[:,0]==k,5]):.2f} of the top; tiles filled from inside: 24 px {info[info[:,0]==k,6].mean():.2f}, 12 px {info[info[:,0]==k,7].mean():.2f}; likeness '+' '.join(f'{a} {LK[(KK[:,3]==x)&(KK[:,0]==k)].min(1).mean():+.2f}' for x,a in enumerate(ARMS))) for k,nm in ((0,'strokes'),(1,'friends'),(2,'noughts'))]
    V=np.array(V,np.uint8); assert not (V.max((2,3))==0).any(); np.savez(FA,v=V,scroll=np.array('PHerc 0139')); np.savez(FB,k=KK,like=LK,J=np.array(Q['J']),info=info); [os.remove(FO) for _ in (0,) if os.path.exists(FO)]; say(f'{V.shape}  md5 {hashlib.md5(open(FA,"rb").read()).hexdigest()}  {time.time()-t:.0f}s')
def table(G,L3,D,C,fire,nm,seed):
    """G [patterns, arms] answers; L3 likeness [patterns, arms, 3 depth ranges]; D window of every pattern; C [patterns, 2] tiles filled from inside; fire = what each arm makes of a quiet bare place beyond R0, in units of THIS group's work.
    -> s share left of the fine pattern's work (R0 = 0, OWN = 1); d = s less its measure (the ruler at the lowest of the three likenesses, negative counts as 0; for the moved arms their check, over the same patterns); h = s less the ruler for all; hp = s less the ruler at the likeness over all depths (for pairs); windows drawn again"""
    G=G.copy(); [G.__setitem__((C[:,q]<.8,al(k)),np.nan) for q,k in enumerate(('T24','T12'))]; L=L3.min(2); u=np.unique(D); by=[np.flatnonzero(D==d) for d in u]; r=np.random.default_rng(seed); J=[np.concatenate([by[i] for i in r.integers(0,len(u),len(u))]) for _ in range(4000)]; ix=[al(a) for a in ('R4','R6','R8','OWN')]; z0,z1=al('R0'),al('OWN')
    def one(j):
        g=G[j]; ok=np.isfinite(g); w=((g[:,z1]-g[:,z0])[:,None]*ok).sum(0); s=np.where(ok,g-g[:,[z0]],0).sum(0)/np.where(np.abs(w)<1e-6,np.nan,w); ru=lambda l:s-np.interp(l,np.r_[0.,l[ix]],np.r_[0.,s[ix]]); h=ru(np.maximum(L[j].mean(0),0)); hp=ru(np.maximum(L3[j][:,:,2].mean(0),0)); d=h.copy()
        for a,k in CK.items(): o=ok[:,al(a)]; t=(g[o,z1]-g[o,z0]).sum() if o.any() else 0; d[al(a)]=s[al(a)]-((g[o,al(k)]-g[o,z0]).sum()/t if abs(t)>1e-6 else np.nan)
        return s,d,h,hp
    s,d,h,hp=one(np.arange(len(G))); B=np.array([one(j) for j in J]); (bs,bd,bh)=(np.nanpercentile(B[:,q],(2.5,97.5),axis=0) for q in (0,1,2)); work=G[:,z1]-G[:,z0]; O={}; silent=len(u)<5 or np.percentile([work[j].mean() for j in J],2.5)<=0; say(f'{nm}: {len(G)} patterns, {len(u)} windows; own pattern {G[:,z1].mean():+.2f}, quiet pattern in its place {G[:,z0].mean():+.2f}: its work is {work.mean():+.2f} log odds'+('   SILENT OR TOO FEW' if silent else '')+'\n  step      like   left of that work       less blind damage (or its check)')
    for a,k in enumerate(ARMS):
        if k in ('OWN','R0'): continue
        exp=s[a]-d[a]; nw=len(np.unique(D[np.isfinite(G[:,a])])); w='open'
        if silent or nw<5: w='no word: too few or silent'
        elif s[a]>=.6 and bs[0][a]>=.4: w='LIVES' if (s[a]-h[a]<.6 or bh[0][a]>0) else 'lives, as blind damage does'
        elif s[a]<=.2 and bs[1][a]<=.4: w='DIES' if (d[a]<=-.2 and bd[1][a]<0) else 'dies, as its measure does' if exp<.4 else 'open'
        if fire[a]>.2 and 'no word' not in w: w=('open' if w.lower().startswith('lives') else w)+', FIRES BY ITSELF'
        if k in CK and 'no word' not in w and exp<.6: w+=f' (says little: {CK[k]} only {exp:.2f})'
        O[k]=dict(like=float(L[:,a].mean()),left=float(s[a]),lo=float(bs[0][a]),hi=float(bs[1][a]),less=float(d[a]),llo=float(bd[0][a]),lhi=float(bd[1][a]),windows=nw,word=w); say(f'  {k:8s} {L[:,a].mean():+.2f}   {s[a]:+.2f} [{bs[0][a]:+.2f}, {bs[1][a]:+.2f}]    {d[a]:+.2f} [{bd[0][a]:+.2f}, {bd[1][a]:+.2f}]   '+('' if k in ('R8','R6','R4') else w)+(f'   ({nw} windows)' if k in ('T24','T12') else ''))
    for a,b in PAIR:
        x,y=al(a),al(b); v=hp[x]-hp[y]; e=np.nanpercentile(B[:,3,x]-B[:,3,y],(2.5,97.5)); w='no name' if silent else a+' IS IT' if v>=.3 and e[0]>0 and s[x]>=.4 and fire[x]<=.2 else b+' IS IT' if v<=-.3 and e[1]<0 and s[y]>=.4 and fire[y]<=.2 else 'no name'; O[a+'/'+b]=dict(diff=float(v),lo=float(e[0]),hi=float(e[1]),word=w); say(f'  PAIR {a} less {b}: {v:+.2f} [{e[0]:+.2f}, {e[1]:+.2f}]   {w}')
    return O,B,s,d
def count(g,K_,LK,masks,info,wins):
    """answers [crops, 96, 96] -> the three groups' mean answers inside their own outline [patterns, arms], and the rest"""
    out={}
    for kind in (0,1,2):
        q=np.flatnonzero((K_[:,0]==kind)&(K_[:,3]>=0)).reshape(-1,len(ARMS)); G=np.zeros(q.shape); u=[]
        for m,row in enumerate(q):
            j=K_[row[0],1]; e=masks[kind][j]; G[m]=[g[x][e].mean() for x in row]; u.append(g[row[0]-1][e].mean())
        out[kind]=(G,LK[q],np.array([K_[row[0],4] for row in q]),info[info[:,0]==kind][:,6:8],np.array(u))
    return out
def wordB():
    z=np.load(FB); p=np.load(FO)['p']; assert len(p)==len(z['k']) and np.isfinite(p).all(); y=np.load(F.FI_); f3=np.load(F.FO); assert int(f3['key'])==F.zlib.crc32(y['v']); c=np.s_[32:128,32:128]; masks={0:[F.er(m&BOX)[c] for m in y['m']],1:[F.er(m)[c] for m in z['J']],2:[F.er(m&BOX)[c] for m in y['m']]}; g=A.lo(p); R=count(g,z['k'],z['like'],masks,z['info'],None); w=max(abs(float(g[x].mean()-f3['a'][z['k'][x,1],F.ARMS.index('D')].mean())) for x in np.flatnonzero((z['k'][:,0]==0)&(z['k'][:,3]==-1))); assert w<.05,('a stroke read twice differs',w); judge(R,True)
def judge(R,store=False):
    G2=R[2][0]; F0=G2-G2[:,[al('R0')]]; wk=lambda k:float((R[k][0][:,al('OWN')]-R[k][0][:,al('R0')]).mean()); unit=wk(0); se=F0.std(0,ddof=1)/len(G2)**.5/unit; say(f'QUIET BARE PLACES ({len(G2)}; untouched {R[2][4].mean():+.2f}, with another quiet pattern {G2[:,al("R0")].mean():+.2f}), what each step makes of them beyond that, in units of the strokes\' work: '+' '.join(f'{k} {F0[:,a].mean()/unit:+.2f}+-{se[a]:.2f}' for a,k in enumerate(ARMS))); [say(f'{nm}: untouched {R[k][4].mean():+.2f}, own pattern laid back {R[k][0][:,al("OWN")].mean():+.2f}') for k,nm in ((0,'strokes'),(1,'friends'))]; O={'noughts':(F0.mean(0)/unit).tolist()}; BB={}
    for k,nm in ((0,'REAL STROKES'),(1,'FALSE FRIENDS')): O[nm],BB[nm],_,_=table(*R[k][:4],F0.mean(0)/wk(k),nm,1+k)
    a,b=O['REAL STROKES'],O['FALSE FRIENDS']; E=BB['REAL STROKES']-BB['FALSE FRIENDS']; e0,e=(np.nanpercentile(E[:,q],(.5,99.5),axis=0) for q in (0,1)); say('STROKES LESS FRIENDS: what is left, and what is left less its measure, [99 %]:'); O['differ']={}
    for i,k in enumerate(ARMS):
        if k in ('OWN','R0','R8','R6','R4'): continue
        v0,v=a[k]['left']-b[k]['left'],a[k]['less']-b[k]['less']; w='DIFFERS' if min(abs(v),abs(v0))>=.3 and v*v0>0 and e[0][i]*e[1][i]>0 and e0[0][i]*e0[1][i]>0 and not any('no word' in q[k]['word'] for q in (a,b)) else ''; O['differ'][k]=(float(v0),float(v),float(e[0][i]),float(e[1][i]),w); say(f'  {k:8s} {v0:+.2f} [{e0[0][i]:+.2f}, {e0[1][i]:+.2f}]   {v:+.2f} [{e[0][i]:+.2f}, {e[1][i]:+.2f}] {w}')
    if store: json.dump(O,open(f'{H}/out/PICB_WORD.json','w'))
    return O
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); r=np.random.default_rng(0); y,x=np.indices((N,N)); J=((y-80)**2/45**2+(x-80)**2/25**2)<1; i=F.er(J); nz=lambda sd:gs(r.standard_normal((K,N,N)),(1.2,sd,sd)); q=(nz(1.5)*60+8*np.sin(2*np.pi*y/9)*np.exp(-.5*((U-1)/2.)**2)[:,None,None]).astype(f4); b=(nz(1.5)*60).astype(f4); s=(50+60*np.clip((U+1)/3.,0,1)[:,None,None]*np.ones((K,N,N))).astype(f4); b=strong(b,q,i)
    d,cl=way(q,i); ok(f'fibres along x are found: ({d[0]:+.2f}, {d[1]:+.2f}), clear {cl:.2f}',abs(d[1])>.98 and cl>.3); O,cl,dx,hs,c24,c12=arms(q,s,b,s,J,i,r); L={k:like(O[k],q,i) for k in ARMS}; ok('likeness to the own pattern: '+' '.join(f'{k} {v:+.2f}' for k,v in L.items()),abs(L['OWN']-1)<1e-3 and abs(L['NEG']+1)<1e-3 and abs(L['R0'])<.2 and .7<L['R8']<.92 and .3<L['R4']<.6); ok('every change keeps the strength plane by plane',all(np.allclose(rms(O[k],i),rms(q,i),rtol=.02) for k in ARMS)); ok(f'tiles filled from inside {c24:.2f} {c12:.2f}',c24>.6 and c12>.8)
    z=np.arange(K)[:,None,None]; u0=gs(r.standard_normal((N,N)),1.5); u0=(u0/u0.std()*.8).astype(f4); p=(F.cubic(s,np.clip(z-u0[None],0,K-1).astype(f4))-s); hh,e,u=rise(p,s,i); ok(f'a pattern that is nothing but rise is found: shifts alike {np.corrcoef(u[i],u0[i])[0,1]:.2f}, rest {rms(e[1:SK],i).mean()/rms(p[1:SK],i).mean():.2f} of it',np.corrcoef(u[i],u0[i])[0,1]>.95 and rms(e[1:SK],i).mean()/rms(p[1:SK],i).mean()<.35); g2=gs(r.standard_normal((N,N)),1.5); g2/=g2.std(); say('how much of a pure grey pattern the rise takes, by its depth: '+' '.join(f'{c0} px {rms(rise((10*g2[None]*np.exp(-.5*((U-c0)/1.05)**2)[:,None,None]).astype(f4),s,i)[0][1:SK],i).mean()/rms((10*g2[None]*np.exp(-.5*((U-c0)/1.05)**2)[:,None,None])[1:SK],i).mean():.2f}' for c0 in (0,1,2,3))); a,c=waves(q); ok(f'waves add up again: {np.abs(a+c-q).max():.4f}',np.abs(a+c-q).max()<1e-3)
    plants()
def plants():
    """planted answers with known truth: do the words come out right?"""
    import io,contextlib; ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); lk=np.array([dict(OWN=1.,R0=0.,R8=.8,R6=.6,R4=.4,TOPQ=.5,BODYQ=.2,ALONG=.3,ACROSS=.1,WALONG=.1,WACROSS=0.,BRIGHT=.6,DARK=.6,NEG=-1.,RISE=.4,REST=.5,WIDE=.7,FINE=.4,T24=0.,T12=0.,EVEN=.95)[k] for k in ARMS])          # likenesses about as real patterns have them
    def plant(share,n,seed): rr=np.random.default_rng(seed); w=rr.uniform(.6,2.2,n); G=np.array([[-1.3+wi*share.get(k,{'OWN':1.,'R0':0.,'R8':.8,'R6':.45,'R4':.2}.get(k,.45))+rr.normal(0,.15) for k in ARMS] for wi in w]); return G,np.tile(lk[:,None],(n,1,3)),np.arange(n),np.ones((n,2)),np.full(n,-1.3)
    base=dict(WALONG=.8,WACROSS=.85,NEG=0.,T12=0.,EVEN=.9,TOPQ=.75,BODYQ=.1)
    with contextlib.redirect_stdout(io.StringIO()): no=(np.random.default_rng(3).normal(-1.4,.1,(8,len(ARMS))),np.tile(lk[:,None],(8,1,3)),np.arange(8),np.ones((8,2)),np.full(8,-1.4)); W1=judge({0:plant(base,19,1),1:plant(base,11,2),2:no}); W2=judge({0:plant(base,19,1),1:plant(dict(base,TOPQ=.1,BODYQ=.75),11,2),2:no})
    W3=(lambda:(contextlib.redirect_stdout(io.StringIO()).__enter__(),judge({0:plant(base,19,1),1:plant(dict(base,WALONG=.3,WACROSS=.35),11,2),2:no}))[1])(); import sys as _s; _s.stdout=_s.__stdout__; ok(f"planted: only the check differs, NEG and T12 are dead in both: {[k for k,v in W3['differ'].items() if v[4]]}",not {'NEG','T12'}&{k for k,v in W3['differ'].items() if v[4]})
    s1=W1['REAL STROKES']; ok(f"planted: NEG {s1['NEG']['word']}, T12 {s1['T12']['word']}, WALONG {s1['WALONG']['word']}, TOPQ against BODYQ: {s1['TOPQ/BODYQ']['word']}",s1['NEG']['word']=='DIES' and s1['T12']['word']=='DIES' and s1['WALONG']['word'].startswith('LIVES') and s1['TOPQ/BODYQ']['word']=='TOPQ IS IT'); ok(f"planted: strokes and friends alike: {[k for k,v in W1['differ'].items() if v[4]]}; the top matters only in strokes: {[k for k,v in W2['differ'].items() if v[4]]}",not [k for k,v in W1['differ'].items() if v[4]] and {'TOPQ','BODYQ'}==set(k for k,v in W2['differ'].items() if v[4]))
if __name__=='__main__': dict(cutB=cutB,wordB=wordB,test=test,plants=plants)[sys.argv[1]]()
