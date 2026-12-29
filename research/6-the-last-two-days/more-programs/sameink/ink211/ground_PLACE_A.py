"""ground_PLACE_A.py PLACE : the bare papyrus of the TEACHING place itself as ground (PLACE_A, or one line of it): every 160 px place of the packs that the packs' own label calls bare almost everywhere. Same measures as ground() and ground4(). So ink and papyrus of a made window come from one place, and nothing but the ink tells ink from bare."""
import sys,json; sys.path[:0]=['LABS/sameink/ink211']; import lay3n as L,numpy as np,cv2; K,G,B,f4=L.K,L.G,L.B,np.float32; pl=sys.argv[1]; pk,_,ln=pl.partition('_'); E='LABS/checks/work/runon/child/'+pk+'/'; v=np.load(E+'v.npy',mmap_mode='r'); b=np.load(E+'b0.npy',mmap_mode='r'); nm=json.load(open(E+'names.json')); O={k:[] for k in ('w','tile','y','x','q','q4')}; F=np.zeros((len(v),1024,1024),f4); OK=np.zeros((len(v),1024,1024),bool)
bx=lambda a,n:cv2.boxFilter(a.astype(np.float32),-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT)
for w in range(len(v)):
    if ln and str(nm[w]['line'])!=ln: continue
    X=np.asarray(v[w]); lab=np.asarray(b[w]); ok=(X.min(0)>0)
    if (lab==0).sum()<20000: continue
    f,k=K.face(X); k&=ok; fs=K.smooth(f,k); P=K.sheet(X,fs); Pm=(P*k).sum((1,2),keepdims=True)/max(1,k.sum()); P=np.where(k,P,Pm).astype(f4); bd,_=L.bands(P); nk=bx(k,112)+1e-6; lv=np.stack([bx(p*k,112)/nk for p in P]); EE=np.log(np.stack([[bx((a*a)*k,112)/nk for a in q] for q in bd])+.05); ro=np.log(np.sqrt(np.maximum(bx(np.where(k,(f-fs)**2,0),112)/nk,0))+.05); Q=G(P[4:7].mean(0),1.); gy,gx=np.gradient(Q); a_,b_=bx(gy*gy*k,112)/nk,bx(gx*gx*k,112)/nk; pr=(a_-b_)/(a_+b_+1e-6); face=bx(k,112)/112**2; bare=bx(lab==0,144)/144**2; hole=bx(~ok,128)/128**2; q4=L.kinds(np.stack([bx(a*k,112)/nk for a in L.fields(P)])); F[w]=fs; OK[w]=ok
    for yy in range(0,865,16):
        for xx in range(0,865,16):
            cy,cx=yy+80,xx+80
            if bare[cy,cx]<.86 or hole[cy,cx]>.01 or face[cy,cx]<.7: continue
            O['w'].append(w); O['tile'].append(w*100+(yy//160)*10+xx//160); O['y'].append(yy); O['x'].append(xx); O['q'].append(L.vec(lv[:,cy,cx],EE[:,:,cy,cx],pr[cy,cx],ro[cy,cx])); O['q4'].append(q4[:,cy,cx])
np.savez(f'{B}GROUND_{pl}.npz',f=F,ok=OK,**{k:np.array(a) for k,a in O.items()}); print(pl,'bare places of its own:',len(O['w']),'in',len(set(O['tile'])),'blocks of',len(set(O['w'])),'windows')
