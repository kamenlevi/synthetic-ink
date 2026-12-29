import sys; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,numpy as np,cv2; K,HO,S=L.K,L.HO,L.S; f4=np.float32; D=L.Donors('PLACE_A'); r=np.random.default_rng(0); R=[]
def en(V,f,m): P=K.sheet(V,f); b,_=L.bands(P); return np.array([[np.log((a[d][m]**2).mean()+.05) for d in (2,4,6,8,10)] for a in b[:2]])
for i in r.permutation(D.who)[:12]:
    X,Rr,f,lv,E,q=D.get(i); j=int(r.choice([a for a in D.who if D.z['piece'][a]!=D.z['piece'][i]])); Xj,Rj,fj,lj,Ej,qj=D.get(j); ink=cv2.erode((Rj==1).astype(np.uint8),L.EL(3))>0; bare=cv2.erode((Rj==2).astype(np.uint8),L.EL(1))>0; ff=HO.full(np.where(f>1,f,0),(X>0).all(0)&(f>1),9.); ok=(Xj>0).all(0)&(fj>1); fp=HO.full(np.where(ok,fj,0),ok,5.)
    A=S.slid(np.where(ok[None],Xj.astype(f4),Xj.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); W=L.refit(A,ff,lj,Ej,lv,E); R.append([en(Xj.astype(f4),fj,ink),en(Xj.astype(f4),fj,bare),en(A,ff,ink),en(A,ff,bare),en(W,ff,ink),en(W,ff,bare),Ej[:2][:,[2,4,6,8,10]],E[:2][:,[2,4,6,8,10]]])
for n,a in zip(('ink at home','bare at home','ink bent','bare bent','ink refit','bare refit','E of the donor','E of the frame'),np.mean(R,0)): print(f'{n:15s}',' | '.join(' '.join(f'{v:5.2f}' for v in b) for b in a))
