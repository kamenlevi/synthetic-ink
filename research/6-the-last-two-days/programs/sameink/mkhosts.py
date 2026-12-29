"""mkhosts.py PER : bare places of 160 x 160 px once and for all -> hosts.npz (V, roll, where)"""
import sys,time; sys.argv=[sys.argv[0]]+sys.argv[1:]; PER=int(sys.argv[1]); import same as S,numpy as np; K=S.K; t=time.time(); T=np.load(S.B+'/TEACH.npz'); r=np.random.default_rng(5); O=[];W=[];RR=[]
C={}
for p,k in enumerate(S.POOL):
    b=np.load(f'DISK/Prizes/OURREADER_W/labels/{k}_b.npy',mmap_mode='r')
    for w in np.flatnonzero(T[k].any((1,2))):
        x=np.asarray(b[w]).reshape(64,16,64,16); ink=(x==1).any((1,3)); bare=(x==0).mean((1,3)); ok=T[k][w]&~ink; I=lambda a:np.pad(a.astype(float).cumsum(0).cumsum(1),((1,0),(1,0))); q=lambda a:(lambda s:s[10:,10:]-s[:-10,10:]-s[10:,:-10]+s[:-10,:-10])(I(a)); m=(q(ok)>99.5)&(q(bare)>85); C[p,w]=np.argwhere(m)*16
print('labels read',round(time.time()-t),'s',flush=True); V=[np.load(f'DISK/Prizes/atra9/{k}/v.npy',mmap_mode='r') for k in S.POOL]
for roll in ('0139','0841','0009B'):
    J=[a for a in C if S.ROLL[a[0]]==roll and len(C[a])]; L=[(p,w,*c) for p,w in J for c in r.permutation(C[p,w])[:max(3,3*PER//len(J))]]; r.shuffle(L); n=0; Z=[]
    for p,w,y,x in L[:420]:
        A=np.asarray(V[p][w][:,y:y+160,x:x+160])
        if (A.min(0)==0).mean()>0: continue
        f,k=K.face(A)
        Z.append((float(k.mean()),len(Z),A,f'{S.POOL[p]}|{w}|{y}|{x}'))
    Z=sorted(Z,key=lambda q:-q[0]); Z=[q for q in Z[:PER] if q[0]>=.6]; n=len(Z); print(roll,'face found on',[round(q[0],2) for q in Z[::max(1,n//8)]])
    for q in Z: O.append(q[2]); W.append(q[3]); RR.append(roll)
    print(roll,len(J),'windows',len(L),'tried places,',n,'kept',round(time.time()-t),'s',flush=True)
np.savez(S.S+'/run/hosts.npz',V=np.stack(O),roll=np.array(RR),where=np.array(W))
