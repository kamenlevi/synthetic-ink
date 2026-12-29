"""mkteach.py KIND PART OF : food for the small lesson (the lead, 28 Dec 2026). The same 150 real strokes' crops feed every arm but 'more'. x uint8 [n,16,128,128], y 1 ink 0 bare 255 unknown
 real: the 150 at home | built: NEW strokes built from the ink of those same 150 and nobody else's (shape.py; nothing of a home window is copied whole), six a donor, on other bare papyrus of the same scroll | film: the old calculated film under the same outlines and places | more: 750 real crops | judge: real crops of the bank 'kept', other windows.
 The 184 crops of LIST_e1a.json (bank 'banned' in BANK_CLEAN) are in none of them."""
import sys,os; sys.path.append('LABS/sameink'); A_=sys.argv; kind,part,of=A_[1],int(A_[2]),int(A_[3]); sys.argv=['x']; import same as S,numpy as np,cv2,final as FN,shape as SH,fit as F,home as HO; K,G=S.K,S.G
Z=np.load(S.BANK+'/D.npz'); z={k:Z[k] for k in ('bank','roll','win','f','par')}; V=np.load(S.BANK+'/V.npy',mmap_mode='r'); R=np.load(S.BANK+'/R.npy',mmap_mode='r'); r=np.random.default_rng(2028); pick=lambda b,q,n:r.permutation(np.flatnonzero((z['bank']==b)&(z['roll']==q)))[:n]
J=np.r_[pick('kept','0139',400),pick('kept','0009B',64)]; wn=np.array(['|'.join(str(w).split('|')[:2]) for w in z['win']]); z['bank']=np.where((z['bank']=='teach')&np.isin(wn,np.unique(wn[J])),'judged',z['bank'])          # a window that judges teaches nobody
D=np.r_[pick('teach','0139',105),pick('teach','0009B',40),pick('teach','0841',5)]; more=np.r_[np.setdiff1d(pick('teach','0139',9999),D)[:480],np.setdiff1d(pick('teach','0009B',9999),D)[:250],np.setdiff1d(pick('teach','0841',99),D)[:20]]
tw=lambda I:{'|'.join(str(z['win'][i]).split('|')[:2]) for i in I}; assert not (tw(D)|tw(more))&tw(J),'a judge window teaches'; assert not (z['bank'][np.r_[D,more,J]]=='banned').any()
c=np.s_[16:144,16:144]; X=[];Y=[]; lab=lambda a:np.where(a==1,1,np.where(a==2,0,255)).astype(np.uint8); er=lambda m,n:cv2.erode(m.astype(np.uint8),np.ones((2*n+1,)*2,np.uint8))>0; di=lambda m,n:cv2.dilate(m.astype(np.uint8),np.ones((2*n+1,)*2,np.uint8))>0
JW=tw(J)          # no bare place out of a window that judges either (the checker, 28 Dec, 15:58:27)
if kind in ('real','more','judge'):
    for i in dict(real=D,more=more,judge=J)[kind][part::of]: X.append(np.asarray(V[i])[:16][(slice(None),)+c]); Y.append(lab(np.asarray(R[i]))[c])
else:
    Hs=S.hosts(); print('bare places taken out because their window judges:',{q:sum('|'.join(h[1].split('|')[:2]) in JW for h in v) for q,v in Hs.items()},'of',{q:len(v) for q,v in Hs.items()},flush=True); sys.path.insert(0,'LABS/PUBLISH_DEC/online/painted-ink'); from painted_ink import ink as PI,files as PF; film=PF.recipe('film')
    for n,i in list(enumerate(D))[part::of]:
        g=np.random.default_rng([77,n]); q=str(z['roll'][i]); H=Hs[q]; XX,a=np.asarray(V[i]),np.asarray(R[i]); pw='|'.join(z['win'][i].split('|')[:2])+'|'; m=F.allink(np.zeros((160,160),bool),a); hs=[k for k,h in enumerate(H) if not h[1].startswith(pw) and '|'.join(h[1].split('|')[:2]) not in JW]; f=z['f'][i]
        for v in range(6):
            P0,ff=HO.bring(H[int(g.choice(hs))][0],XX,f,a==2); mo=m if v<2 else F.allink(np.zeros((160,160),bool),np.asarray(R[int(g.choice([j for j in D if z['roll'][j]==q]))])); o=K.whole((mo,mo[::-1],mo[:,::-1])[v%3],300); e=np.zeros_like(o); e[14:-14,14:-14]=True; o=o&e; sd=int(g.integers(2**31))
            if o.sum()<500: continue
            if kind=='film':
                try: w,key,_,_=PI.paint(FN.u8(P0),o,film,sd)
                except Exception: continue
                X.append(w[:16][(slice(None),)+c]); Y.append(np.where(key==1,1,np.where(key==0,0,255)).astype(np.uint8)[c]); continue
            g2=np.random.default_rng(sd); it=iter([j for j in g2.permutation(D) if z['roll'][j]==q and j!=i and abs(z['par'][j]-z['par'][i])<.35]*4)
            def pool(): j=int(next(it)); b=np.asarray(R[j]); return np.asarray(V[j]),z['f'][j],er(b==1,1),b==2,z['par'][j]
            try: T,got,k=SH.fill(o,XX,ff,a==2,pool,g2)
            except StopIteration: continue
            if (got&o).sum()<.9*o.sum(): continue
            W,q2=SH.edge(T,got,P0,o,ff); X.append(FN.u8(W)[:16][(slice(None),)+c]); Y.append(np.where(er(q2,1),1,np.where(di(q2,4),255,0)).astype(np.uint8)[c])
np.savez(f'{S.S}/run/T_{kind}_{part}.npz',x=np.stack(X),y=np.stack(Y)); print(kind,part,len(X),'ink share',round(float((np.stack(Y)==1).mean()),3),flush=True)
