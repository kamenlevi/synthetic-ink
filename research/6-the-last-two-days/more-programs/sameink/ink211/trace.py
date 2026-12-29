"""trace.py : which step of the making gives our ink away? PAIRED: the same ink of PLACE_A at home, then with one step done to it, everything else left. Asked: the stored readers (no judge). 0 home | R greys and grain set anew, not moved | B bent (WP, WS) in its place | P not touched itself, but joined to fitted papyrus of another place | mean answer on the ink px (label, 2 px in) and on bare px more than 26 px off"""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',GROUND='PLACE_A',TWIN='0'); sys.argv=['x']; sys.path[:0]=['LABS/sameink/ink211']; import lay11 as M,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,cv2; torch.set_num_threads(1); L,M5,K,HO,dil,f4=M.L,M.M5,M.K,M.HO,M.dil,np.float32; D_='LABS/sameink/'; Rn=D_+'run/'; s=open(D_+'ink211/reader211.py').read(); G_=M.G; exec(s[s.index('class DC'):s.index('def vary')]); r=np.random.default_rng(4); D=L.Donors('PLACE_A')
z=np.load(M.B+'GROUND_PLACE_A.npz'); g={k:z[k] for k in z.files}; g['V']=np.load(M.E0+'PLACE_A/v.npy',mmap_mode='r'); used={}; W={k:[] for k in '0RBP'}; Y=[]; c=np.s_[16:144,16:144]
for j in D.who[::2]:
    j=int(j); X,Rj,f,lv,E,q=D.get(j); full=(X>0).all(0); ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); m=dil(Rj==1,2)&full
    if m[c].sum()<800: continue
    me=dil(m,M.W0); got=dil(me,L.OUT+3)&full; T0=X.astype(f4); i=L.host(g,q,used,r,best=6); P0,_,ok=M5.prep4(g,i,j,D)
    if P0 is None or not (ok|~dil(me,6)).all(): continue
    out={}; wp=M.WP; M.WP=1e-6; out['R']=L.edge(M.bent(np.where(got[None],T0,0).astype(f4),got,ff,m&got,r),got,T0,me,ff)[0]; M.WP=wp; out['B']=L.edge(M.bent(np.where(got[None],T0,0).astype(f4),got,ff,m&got,r),got,T0,me,ff)[0]; out['P']=L.edge(np.where(got[None],T0,0).astype(f4),got,P0,me,ff)[0]; out['0']=T0
    for k in '0RBP': W[k].append(np.where(full[None],np.clip(np.rint(out[k]),1,255),0).astype(np.uint8)[(slice(0,16),)+c])
    di,do=cv2.distanceTransform((Rj==1).astype(np.uint8),cv2.DIST_L2,5),cv2.distanceTransform((Rj!=1).astype(np.uint8),cv2.DIST_L2,5); Y.append(np.where(di>=2,1,np.where((do>26)&(Rj==2),0,255))[c])
Y=np.stack(Y); print(len(Y),'pieces of ink, WP',M.WP,'WS',M.WS)
for n in ('Gsyn90','Gown'):
    A={}
    for k in '0RBP':
        x=np.stack(W[k]); a=0
        for q in (1,2,3):
            m_=N(); m_.load_state_dict(torch.load(f'{Rn}W211_{n}_{q}.pt',weights_only=True)); m_.eval()
            with torch.no_grad(): a=a+np.concatenate([m_(prep(x[b:b+4])).numpy() for b in range(0,len(x),4)])/3
        A[k]=a
    ink=lambda a:np.array([v[y==1].mean() for v,y in zip(a,Y)]); bare=lambda a:np.array([v[y==0].mean() for v,y in zip(a,Y) if (y==0).sum()>200]); e=lambda v:f'{v.mean():+.2f} ({v.std()/len(v)**.5:.2f})'
    print(n,'| home ink',e(ink(A['0'])),'bare',e(bare(A['0'])),'| ink changes by:',{k:e(ink(A[k])-ink(A['0'])) for k in 'RBP'},'| bare on fitted papyrus changes by',e(bare(A['P'])-bare(A['0'])),flush=True)
