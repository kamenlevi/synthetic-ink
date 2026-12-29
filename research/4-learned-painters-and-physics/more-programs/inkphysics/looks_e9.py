"""looks_e9.py [soft|e9]: the test page, question 3, for epoch 9: the mean of the plain answer and three turned ones (left-right, up-down, 180 degrees), equal weights, on the real crops of 0139. HELPS if both counts (one threshold; inside windows) have their 95 % ranges above 0. A gain here is a gain by averaging, NOT by calculated ink."""
import sys,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge2 as J2
H=J2.H; C=f'{H}/big/CARD'; tag={'soft':''}.get(sys.argv[1] if len(sys.argv)>1 else 'e9','e9'); q=lambda f:int(f.split('_')[-1][:-4]); y=np.load(f'{C}/IN2.npz'); z=np.load(f'{C}/IN.npz'); O=[np.load(f) for f in sorted(glob.glob(f'{C}/OUT2{tag}_[0-9]*.npz'),key=q)]; lo=np.concatenate([o['logit'] for o in O]).astype(float); ix=np.concatenate([o['i'] for o in O]) if tag else np.arange(len(lo)); arm,src=y['arm'][ix],y['i'][ix]; G=np.concatenate([np.load(f)['logit'] for f in sorted(glob.glob(f'{C}/OUT{tag}_[0-9]*.npz'),key=q)]).astype(float); T={}
for k,i,a in zip(range(len(ix)),src,arm):
    if a in ('lr','ud','r180'): b=lo[k].reshape(6,6); T.setdefault(int(i),{})[a]=(b[:,::-1] if a=='lr' else b[::-1] if a=='ud' else b[::-1,::-1]).ravel()
use=[i for i in T if len(T[i])==3 and z['kind'][i]=='real']; cel,grp=z['cells'],z['grp']; W=np.unique(grp[use]); r=np.random.default_rng(0); A={i:G[i] for i in use}; B={i:(G[i]+sum(T[i].values()))/4 for i in use}; chk=np.mean([np.corrcoef(G[i],T[i]['lr'])[0,1] for i in use]); ix={w:[i for i in use if grp[i]==w] for w in W}
def inside(S,J=None):
    n=d=0.
    for w in (W if J is None else W[J]): s=np.concatenate([S[i] for i in ix[w]]); c=np.concatenate([cel[i] for i in ix[w]]); a,b=s[c==1],s[c==2]; n,d=(n+J2.auc(a,b),d+len(a)) if len(a) and len(b)>=3 else (n,d)
    return n/d
def one(S,J=None): s=np.concatenate([S[i] for w in (W if J is None else W[J]) for i in ix[w]]); c=np.concatenate([cel[i] for w in (W if J is None else W[J]) for i in ix[w]]); return J2.auc(s[c==1],s[c==2])/(c==1).sum()
Js=[r.integers(0,len(W),len(W)) for _ in range(400)]; print(f'{len(use)} real crops on {len(W)} windows with all three turned looks; plain against mirrored answer, mean correlation {chk:.2f}'); ok=[]
for nm,f in (('inside windows',inside),('one threshold',one)): d=np.percentile([f(B,J)-f(A,J) for J in Js],(2.5,97.5)); ok.append(d[0]>0); print(f'{nm:16s} plain {f(A):.4f}  mean of four {f(B):.4f}  gain {f(B)-f(A):+.4f} [{d[0]:+.4f}, {d[1]:+.4f}]')
print('QUESTION 3:','HELPS (by averaging)' if all(ok) else 'NOT SHOWN')
