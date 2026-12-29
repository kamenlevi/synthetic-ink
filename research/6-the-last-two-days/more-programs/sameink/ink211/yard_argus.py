"""yard_argus.py make|read : the test rules, section 4: real strokes of PLACE_A at home, their label drawn by argus3 ALONE (28 pieces), on the engine's own scale: what does the winner's net give real ink of 0211 that it did not help to choose? Beside it the packs' own label on the same windows."""
import sys,os; sys.path[:0]=["LABS/sameink/ink211"]; import numpy as np,json,cv2,time,glob; from scipy import ndimage as nd; E='LABS/checks/work/runon/child/PLACE_A/'; O='LABS/sameink/run/yar-PLACE_A'; LA='LABS/checks/work/look0211/ink211/LABEL_PLACE_A_argus3.npy'
if sys.argv[1]=='make':
    A=np.load(LA); B=np.load(E+'LABEL.npy'); T=np.load(E+'TAUGHT.npy',mmap_mode='r'); v=np.load(E+'v.npy',mmap_mode='r'); nm=json.load(open(E+'names.json')); print('argus label',np.unique(A,return_counts=True)); lab,n=nd.label(A==1,np.ones((3,3))); W=[];MA=[];MB=[];P=[]; r=np.random.default_rng(3); used=set()
    for w,q in enumerate(nm):
        y0,x0=q['y0'],q['x0']; a=A[y0:y0+1024,x0:x0+1024]; l=lab[y0:y0+1024,x0:x0+1024]; X=np.asarray(v[w])[:,:a.shape[0],:a.shape[1]]; ok=(X>0).all(0); pts=np.argwhere((a==1)&ok); c=[]
        for p in r.permutation(pts)[:3000]:
            if len(c)>=16: break
            if all(np.abs(p-e).max()>=48 for e in c): c.append(p)
        for y,x in c:
            y,x=int(np.clip(y-64,0,a.shape[0]-128)),int(np.clip(x-64,0,a.shape[1]-128)); s=np.s_[y:y+128,x:x+128]
            if (ok[s]).mean()<.97 or (a[s]==1).sum()<700: continue
            W.append(X[:16][(slice(None),)+s]); MA.append(a[s]==1); MB.append(B[y0:y0+1024,x0:x0+1024][s]==1); u=np.bincount(l[s][a[s]==1]); P.append(int(u.argmax()))
    np.save(O+'_win.t.npy',np.stack(W)); os.replace(O+'_win.t.npy',O+'_win.npy'); np.savez(O+'.npz',a=np.stack(MA),b=np.stack(MB),p=np.array(P)); print(len(W),'windows',len(set(P)),'pieces')
else:
    t=time.time()
    while not (os.path.exists(O+'_out.npy') and os.path.getmtime(O+'_out.npy')>os.path.getmtime(O+'_win.npy')) and time.time()-t<110: time.sleep(1)
    YO=O; sys.argv=['x','PLACE_A']; exec(open('LABS/sameink/ink211/score2.py').read().split("for t in sys.argv[2:]:")[0]); z=np.load(YO+'.npz'); y=np.load(YO+'_out.npy'); er=lambda m:cv2.erode(m[16:112,16:112].astype(np.uint8),np.ones((5,5),np.uint8))>0; p=z['p']; u=np.unique(p); by={q:np.flatnonzero(p==q) for q in u}; c=C.ravel()[::3]; r=np.random.default_rng(0)
    for k,n in (('a','label by argus3 alone'),('b','label by both nets')): Q=[y[i][er(z[k][i])][::5] for i in range(len(y))]; s=auc(np.concatenate(Q),c); d=[auc(np.concatenate([Q[j] for q in r.choice(u,len(u)) for j in by[q]])[::3],C[r.integers(len(C),size=200)].ravel()[::4]) for _ in range(150)]; print(f'{n:26s} {s:.3f} [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}]')
