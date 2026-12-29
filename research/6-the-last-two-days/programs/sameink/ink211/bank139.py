"""bank139.py LIST_a4d : the test rules, section 3. Strokes of PHerc 0139 the winner's net neither learned nor chose (LIST_4fb.json), as a bank in the form of B211 (place STR): 16 crops of every one of the ten windings by lot (seed 3); the outlines from the same windows' label maps; the ground from bare places of the same windows. Only cells open for teaching (TEACH.npz); nothing whose name stands in LIST_e1a.json."""
import sys,json,os; sys.path[:0]=['LABS/sameink/ink211','LABS/sameink']; import lay3n as L,numpy as np,cv2; S,K,G,f4=L.S,L.K,L.G,np.float32; A='DISK/Prizes/SAMEINK/BANK_CLEAN/'; O='DISK/Prizes/SAMEINK/B139/'; os.makedirs(O+'STR',exist_ok=True); r=np.random.default_rng(3)
J=json.load(open('LABS/checks/work/look0211/ink211/LIST_4fb.json')); row,wd,wn=(np.array(J[k]) for k in ('row','winding','win')); ban=open(sys.argv[1]).read(); z=np.load(A+'D.npz'); assert (z['roll'][row]=='0139').all() and (z['win'][row]==wn).all()
k=np.sort(np.concatenate([r.permutation(np.flatnonzero(wd==w))[:16] for w in np.unique(wd)])); row,wd,wn=row[k],wd[k],wn[k]; w2=np.array(['|'.join(a.split('|')[:2]) for a in wn]); names=sorted(set(w2)); idx={a:i for i,a in enumerate(names)}; hit=[a for a in list(wn)+names if f'"{a}"' in ban]; assert not hit,hit[:3]
T=np.load(S.B+'/TEACH.npz'); lab=[]; X_=[];F_=[];M_=[];Q=[]; bx=lambda a,n:cv2.boxFilter(np.asarray(a,np.float64),-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT)
for a in names:
    p,w=a.split('|'); w=int(w); b=np.asarray(np.load(f'DISK/Prizes/OURREADER_W/labels/{p}_b.npy',mmap_mode='r')[w]); op=np.repeat(np.repeat(T[p][w]>0,16,0),16,1); lab.append(np.where(op,b,255).astype(np.uint8)); v=np.load(f'DISK/Prizes/atra9/{p}/v.npy',mmap_mode='r'); c=80; good=(bx(op,160)>=159.9**2)&(bx(b==1,176)==0)&(bx(b==0,160)>.85*160*160); at=np.argwhere(good[c:-c+1:16,c:-c+1:16])*16; n=0
    for y,x in r.permutation(at)[:14] if len(at) else []:
        X=np.asarray(v[w][:,y:y+160,x:x+160]); ok=X.min(0)>0
        if ok.mean()<.995: continue
        f,kk=K.face(X); kk&=ok
        if kk[24:136,24:136].mean()<.7: continue
        fs=K.smooth(f,kk); P=K.sheet(X,fs); Pm=(P*kk).sum((1,2),keepdims=True)/max(1,kk.sum()); P=np.where(kk,P,Pm).astype(f4); lv,E=L.about(P,kk); X_.append(X); F_.append(fs.astype(f4)); M_.append(ok); Q.append(L.vec(lv,E,K.fibres(P,kk),L.rough(f,fs,kk))); n+=1
        if n>=4: break
N=len(X_); np.save(O+'STR/b0.npy',np.stack(lab)); np.savez(O+'GROUND3.npz',V=np.stack(X_),f=np.stack(F_),ok=np.stack(M_),tile=np.arange(N),y=np.zeros(N,int),x=np.zeros(N,int),q=np.stack(Q).astype(f4))
np.savez(O+'D.npz',**{q:z[q][row] for q in ('f','lv','sd','par')},place=np.array(['STR']*len(row)),piece=np.array([f'{a}_{idx[b]}' for a,b in zip(wd,w2)]),win=np.array([f"STR|{idx[b]}|{a.split('|')[2]}|{a.split('|')[3]}" for a,b in zip(wn,w2)])); V=np.load(A+'V.npy',mmap_mode='r'); R=np.load(A+'R.npy',mmap_mode='r'); np.save(O+'V.npy',np.stack([V[i] for i in row])); np.save(O+'R.npy',np.stack([R[i] for i in row])); L.B=O; L.ground4(); print('strangers:',len(row),'crops of',len(set(wd)),'windings in',len(names),'windows; bare places',N,flush=True)
