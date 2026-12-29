"""setup11.py x PART OF SEED STEP : the places of the painter's rows, prepared ONCE: outline, bare papyrus fitted as in lay8.py, real ink at home, untouched papyrus (row11 before paint). A row of painted strokes on bare papyrus of PHerc 0139 (tuning bank B139T), outlines from real label maps, the papyrus fitted as in lay8.py; four windows a stroke: real ink at home, OUR PAINT, the same painter fed with BARE papyrus's statistics (the control: whatever this scores is not ink), the untouched papyrus."""
import sys,os,time; a_=sys.argv; sys.argv=['x']; sys.path[:0]=['LABS/painter11','LABS/sameink/ink211']; O=os.environ.get('BANK','DISK/Prizes/SAMEINK/B139T/'); import lay3n,lay3; lay3n.B=lay3.B=O; import lay8 as M,paint11 as PA,numpy as np,cv2; M.B=M.E0=O; L,M5,K,HO,EL,f4,dil=M.L,M.M5,M.K,M.HO,M.EL,np.float32,M.dil
tag,part,of,seed,stp=a_[1],*(int(q) for q in a_[2:6]); rolls=a_[6].split(',') if len(a_)>6 and a_[6]!='all' else None; MARG=int(os.environ.get('MARG',3)); BEY=float(os.environ.get('BEYOND',0)); STR=float(os.environ.get('STRENGTH',0)); OWN=int(os.environ.get('OWN',0)); REACH=tuple(float(q) for q in os.environ.get('REACH','2,12').split(',')); orig=np.load(O+'orig.npy') if OWN else None; NL=int(os.environ.get('NL',0)); LR=float(os.environ.get('LR',.12)); 
t0=time.time(); z=np.load(O+'GROUND3.npz'); g={k:z[k] for k in z.files}; g['q4']=np.load(O+'GROUND4.npz')['q4']; D=L.Donors('STR'); SH=M.Shapes('STR'); r=np.random.default_rng([seed,part]);  W={k:[] for k in ('j','host','m','P0','ff','lv','E','ok','real','none','mask0','piece','outline')}; used={}; pc=D.z['piece']; mm=lambda a:a[16:144,16:144]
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
    H=L.place(g,i)[0]; cc=lambda V:np.asarray(V)[:16,16:144,16:144].astype(np.uint8)
    for k,v in dict(j=j,host=int(i),m=m,P0=P0.astype(np.float16),ff=ffp.astype(f4),lv=np.asarray(lv,f4),E=np.asarray(E,f4),ok=ok,real=cc(X),none=cc(H),mask0=mm(cv2.dilate((R==1).astype(np.uint8),EL(2))>0),piece=pc[j],outline=sh[1]).items(): W[k].append(v)
np.savez(f'DISK/Prizes/PAINTER11/place_{seed}_{part}.npz',**{k:np.array(v) for k,v in W.items()}); print(part,len(W['j']),'places ready',round(time.time()-t0),'s',flush=True)
