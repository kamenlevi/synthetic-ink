"""shape.py make ROLL TAG BANKPART SEED PER | score as final.py : NEW SHAPES. The outline is one real stroke's, the ink comes from the inside of others, the papyrus from a third place.
The outline is covered with patches of real ink (sure ink, 3 px or more inside its own stroke), joined to one another by cheapest cuts; the rim follows the outline and fades as real rims do."""
import sys,os,time; A_=sys.argv; sys.argv=['x']; import same as S,numpy as np,cv2,fit as F,home as HO,seam as SE,final as FN; K,G=S.K,S.G; f4=np.float32; u8=FN.u8; ARMS=FN.ARMS; RIM=float(os.environ.get('RIM',1.2)); OUT=int(os.environ.get('OUT',5)); INN=int(os.environ.get('INN',2)); BL=float(os.environ.get('BL',1.))
def edge(T,got,P0,m,ff):
    """ink T (known where got) into the place P0: the cheapest cut between INN px inside and OUT-1 px outside the outline, then every pattern size joined over its own width"""
    inn=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); z=np.arange(17,dtype=f4)[:,None,None]; w=np.exp(-.5*((ff[None]-z-1.5)/3.)**2); A=np.where(got[None],T,P0); cost=G((np.abs(A-P0)*w).sum(0)/w.sum(0),.8)+1.; inner=(inn>INN)&got; outer=(out>=OUT)|(~got); q=SE.cutmask(np.where(got,cost,400.),inner&~outer,outer)&got; b=q.astype(f4); sg=(.8,1.6,3.2,6.4); lo=lambda V:[V,*[np.stack([G(a,x) for a in V]) for x in sg]]
    k=G(got.astype(f4),2.)[None]+1e-3; A=np.where(got[None],T,np.stack([G(a*got,2.) for a in T])/k*np.clip(k*3,0,1)+P0*(1-np.clip(k*3,0,1))); L,P=lo(A.astype(f4)),lo(P0); W=0
    for i,x in enumerate((.5,.7,1.1,1.8)): v=G(b,x*BL)[None]; W=W+v*(L[i]-L[i+1])+(1-v)*(P[i]-P[i+1])
    v=G(b,2.2*BL)[None]; return W+v*L[4]+(1-v)*P[4],q
USED=[]
def fill(m,X0,f0,b0,pool,r,most=6):
    """outline m filled with real ink. X0,f0,b0: the frame donor (its face and bare greys set the frame). pool() -> next donor (X,f,ink,bare). -> stack, filled bool"""
    T=np.zeros((17,)+m.shape,f4); got=np.zeros_like(m); z=np.arange(17,dtype=f4)[:,None,None]; u=np.rint(f0[None]-z).astype(int); L0={d:X0.astype(f4)[(u==d)&b0[None]].mean() for d in range(-8,15) if ((u==d)&b0[None]).sum()>300}; n=0
    want=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*OUT+1,2*OUT+1)))>0
    for _ in range(40):
        left=want&~got
        if left.sum()<max(40,.02*want.sum()) or n>=most: break
        X,f,ink,bare,par=pool(); c,dy,dx=K.cover(left,ink)
        if c<(.25 if n else .5): continue
        P=lambda A,fl=0:K.put(A,dy,dx,m.shape,fl); XX=P(X).astype(f4); I=P(ink); ff=P(f); ok=(XX>0).all(0)&(ff>1); g=I&ok&want
        if g.sum()<200: continue
        ff=HO.full(np.where(ok,ff,0),ok,5.); A=S.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(f0-ff).astype(f4)); v=np.rint(f[None]-z).astype(int); Lb={d:X.astype(f4)[(v==d)&bare[None]].mean() for d in range(-8,15) if ((v==d)&bare[None]).sum()>300}; ks=sorted(set(Lb)&set(L0))
        if len(ks)<6: continue
        A=A+np.interp(np.clip(f0[None]-z,ks[0],ks[-1]),ks,[L0[d]-Lb[d] for d in ks]).astype(f4)
        if not n: T[:,g]=A[:,g]; got|=g
        else:
            both=g&got; new=g&~got
            if both.sum()>60: d=cv2.distanceTransform((~new).astype(np.uint8),cv2.DIST_L2,5); w=np.exp(-.5*((f0[None]-z-1.5)/3.)**2); cost=G((np.abs(T-A)*w).sum(0)/w.sum(0),.8)+1; q=SE.cutmask(np.where(both,cost,1.),new,~g|(got&(d>8))); q=(q&g)|new
            else: q=new
            b=G(q.astype(f4),.7)*g; b=np.where(got,b,q.astype(f4)); T=np.where((got|q)[None],b[None]*A+(1-b[None])*T,T); got|=q
        n+=1; USED.append(getattr(pool,'last',-1))
    return T,got,n
def make(roll,tag,part,seed,per):
    t0=time.time(); Z=np.load(S.BANK+'/D.npz'); z={k:Z[k] for k in ('bank','roll','win','f','par')}; V=np.load(S.BANK+'/V.npy',mmap_mode='r'); R=np.load(S.BANK+'/R.npy',mmap_mode='r'); Hs=S.hosts()[roll]; r=np.random.default_rng([seed,int(roll[:4])]); c=np.flatnonzero((z['bank']==part)&(z['roll']==roll)); r.shuffle(c); W={k:[] for k in ARMS}; O={k:[] for k in ARMS}; M=[]; I=[]; N=[]
    for i in np.tile(c,3 if len(c)<per*2 else 1):
        if len(M)>=per: break
        X=np.asarray(V[i]); a=np.asarray(R[i]); m=K.whole(a==1,600); m[:22]=m[-22:]=False; m[:,:22]=m[:,-22:]=False; m=K.whole(m,600); m=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
        if m.sum()<900 or m.sum()>7000: continue
        pw='|'.join(z['win'][i].split('|')[:2])+'|'; hs=[k for k,h in enumerate(Hs) if not h[1].startswith(pw)]; h,p=(int(v) for v in r.choice(hs,2,False)); H=Hs[h][0]; P0,ff=HO.bring(H,X,z['f'][i],a==2); others=r.permutation(c[[not z['win'][j].startswith(pw) and abs(z['par'][j]-z['par'][i])<.25 for j in c]]) ; it=iter(others)
        def pool(): j=int(next(it)); Y,b=np.asarray(V[j]),np.asarray(R[j]); return Y,z['f'][j],cv2.erode((b==1).astype(np.uint8),np.ones((3,3),np.uint8))>0,b==2,z['par'][j]
        try: T,got,n=fill(m,X,ff,(a==2),pool,r)
        except StopIteration: continue
        if (got&m).sum()<.97*m.sum(): continue
        w,qq=edge(T,got,P0,m,ff); w=u8(w); P1,_=HO.bring(Hs[p][0],X,z['f'][i],a==2); pa=u8(edge(P1,cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*OUT+1,2*OUT+1)))>0,P0,m,ff)[0]); q=dict(real=X,ours=w,paste=pa,prep=u8(P0),none=H); rr={k:S.rows(v,m,(a!=2)&~m if k=='real' else None) for k,v in q.items()}
        if any(v is None for v in rr.values()): continue
        for k in ARMS: W[k].append(q[k][:16,16:144,16:144]); O[k].append(S.props(rr[k]).mean(0))
        M.append(m[16:144,16:144]); I.append((int(i),h,p)); N.append(n)
    f=f'{S.S}/run/{tag}-{roll}'; np.savez(f+'.npz',mask=np.stack(M),info=np.array(I),**{k:np.stack(v) for k,v in O.items()}); np.save(f+'_win.t.npy',np.concatenate([np.stack(W[k]) for k in ARMS])); os.replace(f+'_win.t.npy',f+'_win.npy'); print(tag,roll,len(M),'places, patches a stroke',round(float(np.mean(N)),1),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': make(A_[2],A_[3],A_[4],int(A_[5]),int(A_[6]))
