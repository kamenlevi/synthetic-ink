"""cover9_shut.py: computes the two numbers of the test page, and nothing else, for the LIST_aaf half (once); then code/cover9.py shut counts them. Spots by the same rules as battery8.py; no window of the open half may occur."""
import sys,os,json,time; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); H='LABS/inkphysics'; assert os.path.exists(f'{H}/FILED_COVER_FILED.txt') and not os.path.exists(f'{H}/out/BATT_shut_numbers.npz')
import numpy as np,trait7 as T,form3 as F,form4 as A,patch as P; from scipy import ndimage as ndi
N=F.N; gs=ndi.gaussian_filter; t=time.time(); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); WD=F.WD; key={('y139'+w[5],int(w[6])):i for i,w in enumerate(O)}; S,op=T.spots(); known={s[1] for s in S}; rest=sorted(i for i,w in enumerate(O) if WD.get(w[0]) in F.NEVER and i not in known); rr=np.random.default_rng(99); more=set(int(x) for x in rr.permutation(rest)[:(len(rest)+1)//2]); mine=lambda w:(w not in op) if w in known else (w not in more); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; TT='DISK/Prizes/faint/'; C=[]
for a,mm in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
    z=np.load(TT+mm+'.npz'); pk='y139'+str(z['pack'])[-1]; Q=np.load(TT+a+'.npz')['p']; Q=Q[:322] if mm=='r3_y139b_m' else Q[322:] if mm=='r3_y139c_m' else Q
    for i in range(len(z['w'])):
        w=key.get((pk,int(z['w'][i])))
        if w is None or WD.get(O[w][0]) not in F.NEVER or not mine(w): continue
        g=A.lo(Q[i]); y,x=int(z['y'][i])-16,int(z['x'][i])-16
        if min(y,x)<0 or max(y,x)>1024-N: continue
        lb,c=ndi.label(gs(g,1.5)>-.2)
        if not c: continue
        n=np.bincount(lb.ravel()); n[0]=0; k=int(n.argmax())
        if n[k]<900: continue
        L=np.asarray(P.label(O[w][5],O[w][6]))[y+32:y+128,x+32:x+128]; s=lb==k; J=np.zeros((N,N),bool); J[32:128,32:128]=s
        if (L[s]==1).mean()>=.6: C.append((2,w,y,x,J))
r=np.random.default_rng(12); cnt={}; U_=[]
for j in r.permutation(len(C)):
    if cnt.get(C[j][1],0)<2: U_.append(C[j]); cnt[C[j][1]]=cnt.get(C[j][1],0)+1
K_,_=T.guess(); X=[];k_=[]
for kind,w,y,x,J in [s for s in S if s[1] not in op and s[0]<2]+U_+[(3,*s[1:]) for s in S if s[1] not in op and s[0]==2]:
    if min(y,x)<0 or max(y,x)>1024-N: continue
    fs,g,p,s,_=F.flat(np.asarray(v[O[w][5]][O[w][6]][:,y:y+N,x:x+N])); m=J&g
    if m.sum()<max(500,.5*J.sum()): continue
    i=F.er(m); si=i[::4,::4]; X.append([float(s[:,::4,::4][4][si].mean()),T.found(np.where(g,p,0).astype(np.float16),m,K_)[0]]); k_.append((kind,w,WD[O[w][0]]))
k=np.array(k_); X=np.array(X); o=set(np.load(f'{H}/out/BATT_open_numbers.npz')['k'][:,1].tolist()); assert not o&set(k[:,1].tolist()),'a window of the open half'; par=json.load(open(f'{H}/out/COVER9.json')); q=k[:,0]==0; S_=(X[:,0]-par['g'][0])/par['g'][1]-(X[:,1]-par['f'][0])/par['f'][1]; print('shut half:',{n:int((k[:,0]==c).sum()) for c,n in ((0,'quiet'),(1,'FALSE'),(2,'TRUE'),(3,"tonight's strokes"))},f'{time.time()-t:.0f}s'); print("tonight's strokes above quiet: %.2f"%T.auc(S_[q],S_[k[:,0]==3])); u=k[:,0]<3; np.savez(f'{H}/out/BATT_shut_numbers.npz',X=X[u],k=k[u],names=np.array(['grey at 1 px','FOUND AGAIN (the lead)']))
