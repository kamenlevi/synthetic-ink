"""bank4.py : one bank of the four known places of 0211 for the last try (the test rules, A9): PLACE_A and PLACE_B as in B211 (bank211.py), PLACE_C and PLACE_D by bank_PLACE_C.py's code and limits, the very crops that are their 'own' food; frames of 160 px, 17 layers -> B211X. Control: the inner 128 px and the labels are those of run/R211_own_*.npz."""
import sys,json,os; sys.path[:0]=['LABS/sameink']; import same as S,numpy as np; from scipy import ndimage as nd; K=S.K; E='LABS/checks/work/runon/child/'; A='DISK/Prizes/SAMEINK/B211/'; O='DISK/Prizes/SAMEINK/B211X/'; RN='LABS/sameink/run/'; os.makedirs(O,exist_ok=True); N=160
z=np.load(A+'D.npz'); o={k:list(z[k]) for k in ('f','lv','sd','par','place','piece','win')}; V=list(np.load(A+'V.npy')); RR=list(np.load(A+'R.npy'))
pad=lambda A,y,x,fill=0:(lambda q:np.pad(q,((0,1024-q.shape[0]),(0,1024-q.shape[1])),constant_values=fill))(np.asarray(A[y:y+1024,x:x+1024]))
for pl,pk in (('PLACE_C','line2judge'),('PLACE_D','PLACE_Djudge')):
    G=E+pk+'/'; v=np.load(G+'v.npy',mmap_mode='r'); b=np.load(G+'b0.npy',mmap_mode='r'); L=np.load(G+'LABEL.npy'); nm=json.load(open(G+'names.json')); T=np.load(G+'TAUGHT.npy',mmap_mode='r') if os.path.exists(G+'TAUGHT.npy') else None; lab,n=nd.label(L==1,np.ones((3,3))); X_=[];Y_=[]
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
            f=K.smooth(fr,k); P=K.sheet(X,f); lv,sd=K.numbers(P,Bb&k); V.append(X); RR.append((I+2*Bb).astype(np.uint8)); [o[a_].append(e) for a_,e in (('f',f.astype(np.float32)),('lv',lv),('sd',sd),('par',K.fibres(P,Bb)),('place',pl),('piece',f'{pl}_{int(np.bincount(lw[s][I]).argmax())}'),('win',f'{pl}|{w}|{y}|{x}'))]; X_.append(X[:16,16:144,16:144]); r=RR[-1][16:144,16:144]; Y_.append(np.where(r==1,1,np.where(r==2,0,255)))
    h=np.load(f'{RN}R211_own_{pl}.npz'); print(pl,len(X_),'crops; the very crops of its own food:',len(X_)==len(h['x']) and bool((np.stack(X_)==h['x']).all()) and bool((np.stack(Y_)==h['y']).all()),flush=True)
np.save(O+'V.npy',np.stack(V)); np.save(O+'R.npy',np.stack(RR)); np.savez(O+'D.npz',f=np.stack(o['f']).astype(np.float32),lv=np.stack(o['lv']).astype(np.float32),**{k:np.array(o[k]) for k in ('sd','par','place','piece','win')}); p=np.array(o['place']); print({k:(int((p==k).sum()),len(set(np.array(o['piece'])[p==k]))) for k in np.unique(p)})
