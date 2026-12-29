"""bank211.py : the library for ink made for PHerc 0211 alone (the test page). Ink: sure ink px of PLACE_A and PLACE_B, nothing else; bare donors: their bare px. Same form as BANK7: V [n,17,160,160], R (1 ink, 2 bare, 0 else), D.npz (face f, levels lv, grain sd, fibres par, place, piece, window)."""
import sys; sys.argv=[sys.argv[0]]; sys.path.append('LABS/sameink'); import same as S,numpy as np,cv2,json; from scipy import ndimage as nd; K=S.K; E='LABS/checks/work/runon/child/'; OUT='DISK/Prizes/SAMEINK/B211/'; N=160
o=dict(V=[],R=[],f=[],lv=[],sd=[],par=[],place=[],piece=[],win=[]); tot={}
for p in ('PLACE_A','PLACE_B'):
    v=np.load(E+p+'/v.npy',mmap_mode='r'); b=np.load(E+p+'/b0.npy',mmap_mode='r'); T=np.load(E+p+'/TAUGHT.npy',mmap_mode='r'); L=np.load(E+p+'/LABEL.npy'); nm=json.load(open(E+p+'/names.json')); lab,n=nd.label(L==1,np.ones((3,3))); sz=np.bincount(lab.ravel()); tot[p]=int((sz[1:]>=150).sum())
    pad=lambda A,y,x,fill=0:(lambda q:np.pad(q,((0,1024-q.shape[0]),(0,1024-q.shape[1])),constant_values=fill))(np.asarray(A[y:y+1024,x:x+1024]))
    for w,q in enumerate(nm):
        B=np.asarray(b[w]); 
        if (B==1).sum()<700: continue
        X0=np.asarray(v[w]); t=pad(T,q['y0'],q['x0']); Lw=pad(L,q['y0'],q['x0'],255); lw=pad(lab,q['y0'],q['x0']); may=t&(X0>0).all(0); agree=float(((B==1)==(Lw==1))[t].mean()); ok=nd.binary_erosion(may,iterations=5); ink=nd.binary_erosion(B==1,iterations=2)&ok; far=K.edt(B!=1); g=np.random.default_rng([7,w,len(p)+int(p[1])]); c=[]
        for a in g.permutation(np.argwhere(ink))[:6000]:
            if len(c)>=18: break
            if all(np.abs(a-e).max()>=44 for e in c): c.append(a)
        k0=0
        for a in c:
            y,x=(int(np.clip(e-N//2,0,1024-N)) for e in a); s=np.s_[y:y+N,x:x+N]; X=np.where(may[s],X0[:,y:y+N,x:x+N],0).astype(np.uint8); full=(X>0).all(0); I=ink[s]&full; Bb=(B[s]==0)&ok[s]&full&(far[s]>8)
            if I.sum()<500 or Bb.sum()<1500: continue
            fr,k=K.face(X,8.)
            if k[I].mean()<.8 or k[Bb].mean()<.7: continue
            f=K.smooth(fr,k); P=K.sheet(X,f); lv,sd=K.numbers(P,Bb&k); u=np.bincount(lw[s][I]); 
            for key,e in (('V',X),('R',(I+2*Bb).astype(np.uint8)),('f',f),('lv',lv),('sd',sd),('par',K.fibres(P,Bb)),('place',f"{p}_{q['line']}" if p=='PLACE_A' else p),('piece',f'{p}_{int(u.argmax())}'),('win',f'{p}|{w}|{y}|{x}')): o[key].append(e)
            k0+=1
        print(p,w,q['name'],'label agrees on',round(agree,4),'crops',k0,'of',len(c),flush=True)
np.save(OUT+'V.npy',np.stack(o['V'])); np.save(OUT+'R.npy',np.stack(o['R'])); np.savez(OUT+'D.npz',f=np.stack(o['f']).astype(np.float32),lv=np.stack(o['lv']).astype(np.float32),**{k:np.array(o[k]) for k in ('sd','par','place','piece','win')})
pl=np.array(o['place']); pc=np.array(o['piece']); R=np.stack(o['R']); print('crops',len(pl),{k:(int((pl==k).sum()),len(set(pc[pl==k]))) for k in np.unique(pl)},'pieces of 150 px or more in the packs',tot,'ink px a crop',np.percentile((R==1).sum((1,2)),[5,50,95]).astype(int).tolist(),'par',np.percentile(o['par'],[5,50,95]).round(2).tolist(),'bare greys by depth',np.mean(o['lv'],0).round(0).tolist(),'grain',np.percentile(o['sd'],[5,50,95]).round(1).tolist())
# the ground: 160 px places inside the 256 px tiles
g='DISK/Prizes/OWNINK/ground0211/'; v=np.load(g+'v.npy',mmap_mode='r'); b=np.load(g+'b0.npy',mmap_mode='r'); at=np.load(g+'at.npy'); H=[]; W=[]; F=[]; Q=[]
for j in range(len(at)):
    w,r=divmod(j,16); y,x=256*(r//4),256*(r%4); X=np.asarray(v[w][:,y:y+256,x:x+256]); bb=np.asarray(b[w][y:y+256,x:x+256])
    if (X.min(0)==0).mean()>.02 or (bb!=0).mean()>.05: continue
    f,k=K.face(X)
    if k.mean()<.6: continue
    fs=K.smooth(f,k); P=K.sheet(X,fs); lv,sd=K.numbers(P,k); H.append(X); W.append(j); F.append(fs); Q.append(np.r_[lv,sd,K.fibres(P,k),fs[k].mean(),k.mean()])
Q=np.array(Q); np.savez(OUT+'GROUND.npz',V=np.stack(H),f=np.stack(F).astype(np.float32),tile=np.array(W),q=Q.astype(np.float32)); print('ground tiles',len(H),'of',len(at),'bare greys by depth',Q[:,:13].mean(0).round(0).tolist(),'grain',np.percentile(Q[:,13],[5,50,95]).round(1).tolist(),'fibres',np.percentile(Q[:,14],[5,50,95]).round(2).tolist(),'face at layer',np.percentile(Q[:,15],[5,50,95]).round(1).tolist())
