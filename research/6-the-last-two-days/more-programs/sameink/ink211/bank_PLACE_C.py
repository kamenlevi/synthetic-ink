"""bank_PLACE_C.py : the second judge of the test rules (PLACE_C of PLACE_E, the judge's pack line2judge, PLACE_A's form): crops at home by the rule of bank211.py, its limits loosened before any answer (300 px of ink, 800 bare, face found on .6 and .5), because the strict ones kept 8 of 23 pieces -> run/R211_own_PLACE_C.npz (x, y, piece). It judges small readers once; nothing else opens it. Prints counts only."""
import sys; sys.path.append('LABS/sameink'); import same as S,numpy as np,json; from scipy import ndimage as nd; K=S.K; E='LABS/checks/work/runon/child/line2judge/'; N=160
v=np.load(E+'v.npy',mmap_mode='r'); b=np.load(E+'b0.npy',mmap_mode='r'); L=np.load(E+'LABEL.npy'); nm=json.load(open(E+'names.json')); T=np.load(E+'TAUGHT.npy',mmap_mode='r') if __import__('os').path.exists(E+'TAUGHT.npy') else None; lab,n=nd.label(L==1,np.ones((3,3))); X_=[];Y_=[];P_=[]
pad=lambda A,y,x,fill=0:(lambda q:np.pad(q,((0,1024-q.shape[0]),(0,1024-q.shape[1])),constant_values=fill))(np.asarray(A[y:y+1024,x:x+1024]))
for w,q in enumerate(nm):
    B=np.asarray(b[w])
    if (B==1).sum()<700: continue
    X0=np.asarray(v[w]); lw=pad(lab,q['y0'],q['x0']); may=(X0>0).all(0)&(pad(T,q['y0'],q['x0']) if T is not None else True); ok=nd.binary_erosion(may,iterations=5); ink=nd.binary_erosion(B==1,iterations=2)&ok; far=K.edt(B!=1); g=np.random.default_rng([7,w,len('PLACE_A')+1]); c=[]
    for a in g.permutation(np.argwhere(ink))[:6000]:
        if len(c)>=18: break
        if all(np.abs(a-e).max()>=44 for e in c): c.append(a)
    for a in c:
        y,x=(int(np.clip(e-N//2,0,1024-N)) for e in a); s=np.s_[y:y+N,x:x+N]; X=np.where(may[s],X0[:,y:y+N,x:x+N],0).astype(np.uint8); full=(X>0).all(0); I=ink[s]&full; Bb=(B[s]==0)&ok[s]&full&(far[s]>8)
        if I.sum()<300 or Bb.sum()<800: continue
        fr,k=K.face(X,8.)
        if k[I].mean()<.6 or k[Bb].mean()<.5: continue
        R=(I+2*Bb)[16:144,16:144]; X_.append(X[:16,16:144,16:144]); Y_.append(np.where(R==1,1,np.where(R==2,0,255)).astype(np.uint8)); P_.append('PLACE_C_%d'%int(np.bincount(lw[s][I]).argmax()))
np.savez('LABS/sameink/run/R211_own_PLACE_C.npz',x=np.stack(X_),y=np.stack(Y_),piece=np.array(P_)); print('PLACE_C as a judge:',len(X_),'crops',len(set(P_)),'pieces')
