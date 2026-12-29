"""ablate.py : what of the home does the best net miss when a stroke (own outline, own rim) stands on other papyrus? One crop a piece of PLACE_A, every change alone."""
import sys,os; sys.path[:0]=["LABS/sameink/ink211"]; os.environ.setdefault('W','10'); import lay3 as L,lay5 as M5,lay7 as M7,numpy as np,cv2,time; G,HO,f4,EL=L.G,L.HO,np.float32,L.EL; dil=M7.dil; D=L.Donors('PLACE_A'); z=np.load(L.B+'GROUND3.npz'); g={k:z[k] for k in z.files}; r=np.random.default_rng(5); O='LABS/sameink/run/abl-PLACE_A'
if sys.argv[1]=='make':
    N=['home','far host 15','far host 25','far host 35','coarse from home','fine from home','greys by layer from home','other layers from home','ALL LAYERS FITTED']; W=[];M=[];used={}
    for p in sorted(set(D.z['piece'][D.who])):
        js=[int(a) for a in D.who if D.z['piece'][a]==p]; j=js[int(r.integers(len(js)))]; X,R,f,lv,E,q=D.get(j); full=(X>0).all(0)
        if full.mean()<.93: continue
        i=L.host(g,q,used,r); P0,ff,ok=M5.prep3(g,i,j,D); n=0
        while (P0 is None or ok[16:144,16:144].mean()<.985) and n<8: i=L.host(g,q,used,r,best=20); P0,ff,ok=M5.prep3(g,i,j,D); n+=1
        if P0 is None: continue
        ink=dil(R==1,2); xf=X.astype(f4); mix=lambda A,B,k:(lambda v:v[None]*A+(1-v[None])*B)(np.clip(G(dil(ink,k).astype(f4),1.5),0,1)); far=[mix(xf,P0,k) for k in (13,23,33)]; lo=lambda V,s:np.stack([G(a,s) for a in V]); c1=mix(xf,P0-lo(P0,4.)+lo(xf,4.),13); c2=mix(xf,xf-lo(xf,4.)+lo(P0,4.),13); fr=~dil(ink,13)&full&ok; P2=P0+(xf[:,fr].mean(1)-P0[:,fr].mean(1))[:,None,None]; c3=mix(xf,P2,13); zz=np.arange(17,dtype=f4)[:,None,None]; u=ff[None]-zz; c4=mix(xf,np.where((u>7)|(u<-3),xf,P0),13)
        P4,_,_=M5.prep4(g,i,j,D); c5=mix(xf,P4,13); W.append([L.u8(v)[:16,16:144,16:144] for v in (xf,*far,c1,c2,c3,c4,c5)]); M.append((R==1)[16:144,16:144])
    W=np.array(W); np.save(O+'_win.t.npy',W.transpose(1,0,2,3,4).reshape(-1,16,128,128)); os.replace(O+'_win.t.npy',O+'_win.npy'); np.savez(O+'.npz',m=np.stack(M),names=np.array(N)); print(W.shape)
else:
    t=time.time()
    while not (os.path.exists(O+'_out.npy') and os.path.getmtime(O+'_out.npy')>os.path.getmtime(O+'_win.npy')) and time.time()-t<100: time.sleep(1)
    z=np.load(O+'.npz'); m=z['m'][:,16:112,16:112]; y=np.load(O+'_out.npy').reshape(len(z['names']),len(m),96,96); a=np.array([[y[k][i][m[i]].mean() for i in range(len(m)) if m[i].any()] for k in range(len(y))]); d=a-a[0]
    for k,n in enumerate(z['names']): print(f'{n:26s} answer on the ink {a[k].mean():.3f}  against home {d[k].mean():+.3f} +- {d[k].std()/len(d[k])**.5:.3f}')
