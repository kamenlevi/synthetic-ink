"""row11.py TAG PART OF SEED STEP [ROLLS] (env MARG BEYOND STRENGTH BANK) : a row of painted strokes on bare papyrus of PHerc 0139 (tuning bank B139T), outlines from real label maps, the papyrus fitted as in lay8.py; four windows a stroke: real ink at home, OUR PAINT, the same painter fed with BARE papyrus's statistics (the control: whatever this scores is not ink), the untouched papyrus."""
import sys,os,time; a_=sys.argv; sys.argv=['x']; sys.path[:0]=['LABS/painter11','LABS/sameink/ink211']; O=os.environ.get('BANK','DISK/Prizes/SAMEINK/B139T/'); import lay3n,lay3; lay3n.B=lay3.B=O; import lay8 as M,paint11 as PA,numpy as np,cv2; M.B=M.E0=O; L,M5,K,HO,EL,f4,dil=M.L,M.M5,M.K,M.HO,M.EL,np.float32,M.dil
tag,part,of,seed,stp=a_[1],*(int(q) for q in a_[2:6]); rolls=a_[6].split(',') if len(a_)>6 and a_[6]!='all' else None; MARG=int(os.environ.get('MARG',3)); BEY=float(os.environ.get('BEYOND',0)); STR=float(os.environ.get('STRENGTH',0)); OWN=int(os.environ.get('OWN',0)); REACH=tuple(float(q) for q in os.environ.get('REACH','2,12').split(',')); orig=np.load(O+'orig.npy') if OWN else None; NL=int(os.environ.get('NL',0)); LR=float(os.environ.get('LR',.12)); import shape11 as SHP; OD=SHP.Order() if NL else None; lo=[];
def ordered(st,m,rp,bare):
    """a pattern by lot with the statistics st, then moved until it has the ORDER of that kind of ink too"""
    T=PA.pattern(st,rp,MARG); w=st['who']; A=[OD.wanted(ST,int(w[0]),bare)]+([OD.wanted(ST,int(w[1]),bare)] if len(w)>1 else []); u=[w[2],1-w[2]] if len(w)>1 else [1.]; want=[sum(q*a[0][k] for q,a in zip(u,A)) for k in range(len(A[0][0]))]; sdv=sum(q*a[1] for q,a in zip(u,A)); b=dil(m,14); yy,xx=np.nonzero(b); y0,y1,x0,x1=max(0,yy.min()-8),min(160,yy.max()+9),max(0,xx.min()-8),min(160,xx.max()+9); c=T[:,y0:y1,x0:x1]; c2,f,l=OD.draw(c/c.std(),want,NL,LR); T=T.copy(); T[:,y0:y1,x0:x1]=c2*sdv; lo.append((f,l)); return T
if True:
    pass
t0=time.time(); z=np.load(O+'GROUND3.npz'); g={k:z[k] for k in z.files}; g['q4']=np.load(O+'GROUND4.npz')['q4']; D=L.Donors('STR'); SH=M.Shapes('STR'); r=np.random.default_rng([seed,part]); ST=PA.Styles(rolls); O_={k:[] for k in ('real','ours','twin','none')}; X_={k:[] for k in ('mask','mask0','info','piece','sources')}; used={}; pc=D.z['piece']; mm=lambda a:a[16:144,16:144]
for j in D.who[::stp][part::of]:
    j=int(j); X,R,f,lv,E,q=D.get(j)
    if L.outline(R).sum()<700: continue
    full=(X>0).all(0); ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); wn=D.z['win'][j].split('|'); q4=L.kinds_of(X,f,M5.around(R,full)); sh=None
    for k in range(5):
        sh=SH.like(dil(R==1,2)&full,(int(wn[1]),int(wn[2]),int(wn[3])),r)
        if sh is None: break
        m=K.whole(sh[0],600)&full
        if mm(m).sum()>=1200: break
        sh=None
    if sh is None: continue
    near=dil(m,16); near[:10]=near[-10:]=False; near[:,:10]=near[:,-10:]=False; P0=None
    for t in range(11):
        i=L.host(g,q,used,r,best=6 if t==0 else 20,q4=q4); P0,ffp,ok=M5.prep4(g,i,j,D)
        if P0 is not None and (ok|~near).all(): break
        P0=None
    if P0 is None: continue
    rp=np.random.default_rng([seed,7,j]); s1,s0=ST.draw(rp,False,BEY,STR),ST.draw(rp,True)          # its own dice: the same strokes, outlines and papyrus in every row
    if OWN:
        k=np.flatnonzero(ST.z['row']==orig[j])
        if not len(k): continue
        s1=ST.one(int(k[0]))
    w=PA.paint(P0,ffp,m,lv,E,s1,rp,MARG,REACH,ordered(s1,m,rp,False) if NL else None); tw=PA.paint(P0,ffp,m,lv,E,s0,rp,MARG,REACH,ordered(s0,m,rp,True) if NL else None); hole=lambda V:np.where(ok[None],np.clip(np.rint(V),1,255),0); H=L.place(g,i)[0]
    for k,V in (('real',X),('ours',hole(w)),('twin',hole(tw)),('none',H)): O_[k].append(np.asarray(V)[:16,16:144,16:144].astype(np.uint8))
    X_['mask'].append(mm(m)); X_['mask0'].append(mm(cv2.dilate((R==1).astype(np.uint8),EL(2))>0)); X_['info'].append((j,int(i),int(i))); X_['piece'].append(pc[j]); X_['sources'].append(f"paint of {s1['who']} | outline {sh[1]}")
np.savez(f'{O}{tag}_{part}.npz',**{k:np.stack(v) for k,v in O_.items()},**{k:np.array(v) for k,v in X_.items()}); print(tag,part,len(X_['info']),'strokes painted',round(time.time()-t0),'s',f'| order: off by {np.mean([a for a,_ in lo]):.2f} before, {np.mean([b for _,b in lo]):.2f} after' if lo else '',flush=True)
